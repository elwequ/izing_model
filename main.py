import sys
import csv
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QWidget, QMessageBox,
    QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QComboBox, QPushButton, QSlider, QFileDialog
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class IsingGridGas:
    def __init__(self, N, T, h, init_type="50/50"):
        self.N = N
        self.T = T
        self.h = h

        if init_type == "1":
            self.grid = np.ones((N, N), dtype=int)
        elif init_type == "0":
            self.grid = np.zeros((N, N), dtype=int)
        elif init_type == "Градиент":
            self.grid = np.zeros((N, N), dtype=int)
            self.grid[:, :N // 2] = 1
        else:
            self.grid = np.random.choice([0, 1], size=(N, N))

        self.tracer_r = N // 2
        self.tracer_c = N // 2
        self.grid[self.tracer_r, self.tracer_c] = 1
        self.tracer_x_cont = 0.0
        self.tracer_y_cont = 0.0

    def calculate_total_energy(self):
        neighbors_right = np.roll(self.grid, -1, axis=1)
        neighbors_down = np.roll(self.grid, -1, axis=0)

        interaction = -np.sum(self.grid * (neighbors_right + neighbors_down))
        field = -self.h * np.sum(self.grid)
        return interaction + field

    def calculate_delta_energy(self, r, c):
        current_state = self.grid[r, c]
        delta_n = 1 - 2 * current_state

        neighbors_sum = (
                self.grid[(r - 1) % self.N, c] +
                self.grid[(r + 1) % self.N, c] +
                self.grid[r, (c - 1) % self.N] +
                self.grid[r, (c + 1) % self.N]
        )

        delta_interaction = -delta_n * neighbors_sum
        delta_field = -self.h * delta_n
        return delta_interaction + delta_field

    def move_tracer(self):
        r, c = self.tracer_r, self.tracer_c
        dr, dc = 0, 0
        if np.random.rand() < 0.5:
            dr = np.random.choice([-1, 1])
        else:
            dc = np.random.choice([-1, 1])

        nr = (r + dr) % self.N
        nc = (c + dc) % self.N

        if self.grid[nr, nc] == 0:
            dE1 = self.calculate_delta_energy(r, c)
            self.grid[r, c] = 0
            dE2 = self.calculate_delta_energy(nr, nc)
            dE = dE1 + dE2

            if dE <= 0 or np.random.rand() < np.exp(-dE / self.T):
                self.grid[nr, nc] = 1
                self.tracer_r = nr
                self.tracer_c = nc
                self.tracer_x_cont += dc
                self.tracer_y_cont += dr
            else:
                self.grid[r, c] = 1

    def monte_carlo_step(self):
        for _ in range(self.N * self.N):
            r = np.random.randint(0, self.N)
            c = np.random.randint(0, self.N)

            if r == self.tracer_r and c == self.tracer_c:
                continue

            dE = self.calculate_delta_energy(r, c)

            if dE <= 0 or np.random.rand() < np.exp(-dE / self.T):
                self.grid[r, c] = 1 - self.grid[r, c]

        self.move_tracer()


class SimulationWorker(QThread):
    stats_changed = pyqtSignal(int, np.ndarray, float, float, float, float, float, np.ndarray, int, int)

    def __init__(self, N, T, h, init_type):
        super().__init__()
        self.engine = IsingGridGas(N, T, h, init_type)
        self.is_running = True
        self.step_count = 0

    def run(self):
        grid_init = self.engine.grid.copy()
        density_init = float(np.mean(grid_init))
        energy_init = float(self.engine.calculate_total_energy())
        profile_x_init = np.mean(grid_init, axis=0)
        self.stats_changed.emit(
            0, grid_init, density_init, energy_init, self.engine.T, self.engine.h, 0.0,
            profile_x_init, self.engine.tracer_r, self.engine.tracer_c
        )

        while self.is_running:
            self.engine.monte_carlo_step()
            self.step_count += 1

            grid_copy = self.engine.grid.copy()
            density = float(np.mean(grid_copy))
            energy = float(self.engine.calculate_total_energy())
            msd = float(self.engine.tracer_x_cont ** 2 + self.engine.tracer_y_cont ** 2)
            profile_x = np.mean(grid_copy, axis=0)

            self.stats_changed.emit(
                self.step_count, grid_copy, density, energy, self.engine.T, self.engine.h, msd,
                profile_x, self.engine.tracer_r, self.engine.tracer_c
            )
            self.msleep(20)

    def update_parameters(self, T, h):
        self.engine.T = T
        self.engine.h = h

    def stop(self):
        self.is_running = False


class SimulationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Моделирование решёточного газа")
        self.resize(1100, 800)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.tab_simulation = QWidget()
        self.tab_analysis = QWidget()

        self.tabs.addTab(self.tab_simulation, "Моделирование")
        self.tabs.addTab(self.tab_analysis, "Анализ данных")
        self.tabs.setTabEnabled(1, False)

        self.history_steps = []
        self.history_density = []
        self.history_energy = []
        self.history_T = []
        self.history_h = []
        self.history_msd = []
        self.profile_snapshots = {}

        self.accumulated_T = []
        self.accumulated_rho = []
        self.accumulated_cv = []
        self.accumulated_h = []
        self.accumulated_rho_h = []

        self.trigger_autosave = False
        self.current_imported_T = None

        self.init_simulation_tab()
        self.init_analysis_tab()
        self.worker = None

    def init_simulation_tab(self):
        main_layout = QVBoxLayout(self.tab_simulation)
        main_layout.setSpacing(15)

        top_layout = QHBoxLayout()

        setup_layout = QVBoxLayout()
        setup_layout.setSpacing(8)
        setup_layout.addWidget(QLabel("Размер решётки (N):"))
        self.input_n = QLineEdit("40")
        setup_layout.addWidget(self.input_n)

        setup_layout.addWidget(QLabel("Начальное состояние решётки:"))
        self.combo_init = QComboBox()
        self.combo_init.addItems(["50/50", "1 (Жидкость)", "0 (Пар)", "Градиент"])
        setup_layout.addWidget(self.combo_init)

        self.btn_start = QPushButton("Start")
        self.btn_start.setStyleSheet("background-color: #2ecc71; font-weight: bold; color: white; padding: 6px;")
        self.btn_start.clicked.connect(self.start_simulation)
        setup_layout.addWidget(self.btn_start)
        setup_layout.addStretch()

        top_layout.addLayout(setup_layout, stretch=1)

        self.lbl_grid = QLabel()
        self.lbl_grid.setFixedSize(450, 450)
        self.lbl_grid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_grid.setStyleSheet("border: 2px dashed #bdc3c7; background-color: #ecf0f1;")
        top_layout.addWidget(self.lbl_grid, stretch=3)

        stats_layout = QVBoxLayout()
        stats_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        stats_layout.setSpacing(15)

        self.lbl_step = QLabel("Шаг (MCSS): 0")
        self.lbl_density = QLabel("Плотность (ρ): 0.000")
        self.lbl_energy = QLabel("Энергия (E): 0.0")
        self.lbl_msd = QLabel("Смещение метки ⟨Δx²⟩: 0.0")

        stats_layout.addWidget(self.lbl_step)
        stats_layout.addWidget(self.lbl_density)
        stats_layout.addWidget(self.lbl_energy)
        stats_layout.addWidget(self.lbl_msd)

        top_layout.addLayout(stats_layout, stretch=1)
        main_layout.addLayout(top_layout, stretch=4)

        bottom_layout = QVBoxLayout()
        bottom_layout.setSpacing(10)

        t_layout = QHBoxLayout()
        self.lbl_slider_t = QLabel("Температура (T): 2.26")
        self.lbl_slider_t.setMinimumWidth(150)
        self.slider_t = QSlider(Qt.Orientation.Horizontal)
        self.slider_t.setRange(10, 500)
        self.slider_t.setValue(226)
        self.slider_t.valueChanged.connect(self.on_parameter_changed)
        t_layout.addWidget(self.lbl_slider_t)
        t_layout.addWidget(self.slider_t)
        bottom_layout.addLayout(t_layout)

        h_layout = QHBoxLayout()
        self.lbl_slider_h = QLabel("Внешнее поле (h): 0.00")
        self.lbl_slider_h.setMinimumWidth(150)
        self.slider_h = QSlider(Qt.Orientation.Horizontal)
        self.slider_h.setRange(-300, 300)
        self.slider_h.setValue(0)
        h_layout.addWidget(self.lbl_slider_h)
        h_layout.addWidget(self.slider_h)
        self.slider_h.valueChanged.connect(self.on_parameter_changed)
        bottom_layout.addLayout(h_layout)

        btn_control_layout = QHBoxLayout()
        self.btn_stop = QPushButton("Stop (с автосохранением)")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #e74c3c; font-weight: bold; color: white; padding: 6px;")
        self.btn_stop.clicked.connect(self.stop_simulation)

        self.btn_reset = QPushButton("Сброс статистики")
        self.btn_reset.setEnabled(False)
        self.btn_reset.clicked.connect(self.reset_statistics)

        btn_control_layout.addWidget(self.btn_stop)
        btn_control_layout.addWidget(self.btn_reset)
        bottom_layout.addLayout(btn_control_layout)

        main_layout.addLayout(bottom_layout, stretch=1)

    def init_analysis_tab(self):
        analysis_layout = QVBoxLayout(self.tab_analysis)

        selector_layout = QHBoxLayout()
        selector_layout.addWidget(QLabel("Данные о моделировании:"))
        self.combo_plot_type = QComboBox()
        self.combo_plot_type.addItems([
            "3.1) Кинетика релаксации системы (U и ρ от времени)",
            "3.2) Фазовый переход I рода (Изотерма ⟨ρ⟩ от поля h)",
            "3.3) Критические явления (Cv и Парам. порядка от T, Индекс β)",
            "3.4) Кинетика и явления переноса (MSD и Профили плотности)"
        ])
        self.combo_plot_type.currentIndexChanged.connect(self.update_plots)
        selector_layout.addWidget(self.combo_plot_type)

        self.btn_clear_accumulated = QPushButton("Очистить массивы термодинамики")
        self.btn_clear_accumulated.clicked.connect(self.clear_accumulated_data)
        selector_layout.addWidget(self.btn_clear_accumulated)
        analysis_layout.addLayout(selector_layout)

        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        analysis_layout.addWidget(self.canvas)

        self.ax_density = self.figure.add_subplot(211)
        self.ax_energy = self.figure.add_subplot(212)
        self.figure.tight_layout()

        self.lbl_summary = QLabel("Статистический анализ: данные для расчетов не сформированы.")
        self.lbl_summary.setStyleSheet(
            "font-family: 'Courier New'; font-size: 11px; border: 1px solid #bdc3c7; "
            "padding: 8px; background-color: #f8f9fa; color: #2c3e50;"
        )
        analysis_layout.addWidget(self.lbl_summary)

        file_buttons_layout = QHBoxLayout()
        self.btn_export = QPushButton("Экспорт сессии в CSV")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_to_csv)

        self.btn_import = QPushButton("Импорт сессии из CSV")
        self.btn_import.clicked.connect(self.import_from_csv)

        file_buttons_layout.addWidget(self.btn_export)
        file_buttons_layout.addWidget(self.btn_import)
        analysis_layout.addLayout(file_buttons_layout)

    def start_simulation(self):
        try:
            N = int(self.input_n.text())
            if N <= 0: raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Ошибка", "Размер решетки N должен быть положительным целым числом!")
            return

        T = self.slider_t.value() / 100.0
        h = self.slider_h.value() / 100.0
        init_type = self.combo_init.currentText().split()[0]

        self.history_steps.clear()
        self.history_density.clear()
        self.history_energy.clear()
        self.history_T.clear()
        self.history_h.clear()
        self.history_msd.clear()
        self.profile_snapshots.clear()

        self.current_imported_T = None
        self.trigger_autosave = False

        self.input_n.setEnabled(False)
        self.combo_init.setEnabled(False)
        self.tabs.setTabEnabled(1, True)
        self.btn_export.setEnabled(False)
        self.lbl_grid.setStyleSheet("border: 1px solid #bdc3c7; background-color: #ffffff;")
        self.lbl_summary.setText("Статистический анализ: идет живой расчет параметров динамики...")

        self.worker = SimulationWorker(N, T, h, init_type)
        self.worker.stats_changed.connect(self.update_simulation_view)
        self.worker.finished.connect(self.on_simulation_finished)
        self.worker.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_reset.setEnabled(True)

    def stop_simulation(self):
        if self.worker and self.worker.isRunning():
            self.trigger_autosave = True
            self.worker.stop()

    def reset_statistics(self):
        self.history_steps.clear()
        self.history_density.clear()
        self.history_energy.clear()
        self.history_T.clear()
        self.history_h.clear()
        self.history_msd.clear()
        self.profile_snapshots.clear()

        if self.worker:
            self.worker.step_count = 0

        self.lbl_step.setText("Шаг (MCSS): 0")
        self.lbl_density.setText("Плотность (ρ): 0.000")
        self.lbl_energy.setText("Энергия (E): 0.0")
        self.lbl_msd.setText("Смещение метки ⟨Δx²⟩: 0.0")
        self.update_plots()

    def on_simulation_finished(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.input_n.setEnabled(True)
        self.combo_init.setEnabled(True)
        self.btn_export.setEnabled(True)

        if len(self.history_steps) > 0:
            self.calculate_statistics()
            self.update_plots()

            if self.trigger_autosave:
                self.trigger_autosave = False
                self.export_to_csv()

    def clear_accumulated_data(self):
        self.accumulated_T.clear()
        self.accumulated_rho.clear()
        self.accumulated_cv.clear()
        self.accumulated_h.clear()
        self.accumulated_rho_h.clear()
        self.update_plots()
        QMessageBox.information(self, "Очистка", "Все массивы термодинамических зависимостей сброшены.")

    def update_plots(self):
        self.ax_density.clear()
        self.ax_energy.clear()
        idx = self.combo_plot_type.currentIndex()

        if idx == 0:
            if self.history_steps:
                self.ax_density.plot(self.history_steps, self.history_density, color="#2980b9", linewidth=1.5)
                self.ax_energy.plot(self.history_steps, self.history_energy, color="#c0392b", linewidth=1.5)

            self.ax_density.set_title("3.1 Релаксация средней плотности ρ от времени")
            self.ax_density.set_ylabel("Плотность ρ")
            self.ax_energy.set_title("3.1 Релаксация внутренней энергии U от времени")
            self.ax_energy.set_xlabel("Шаги (MCSS)")
            self.ax_energy.set_ylabel("Полная энергия E")

        elif idx == 1:
            if self.accumulated_h:
                sort_idx = np.argsort(self.accumulated_h)
                s_h = np.array(self.accumulated_h)[sort_idx]
                s_rho_h = np.array(self.accumulated_rho_h)[sort_idx]
                self.ax_density.plot(s_h, s_rho_h, "s-", color="#d35400", linewidth=2, label="⟨ρ⟩(h)")
                self.ax_density.legend()

            self.ax_density.set_title("3.2 Изотерма решёточного газа: Средняя плотность ⟨ρ⟩ от поля h")
            self.ax_density.set_ylabel("⟨ρ⟩")
            self.ax_energy.set_title("Указание: снимайте изотерму при низкой T < Tc для демонстрации скачка первого рода")
            self.ax_energy.set_xlabel("Внешнее поле h")

        elif idx == 2:
            if self.accumulated_T:
                sort_idx = np.argsort(self.accumulated_T)
                s_T = np.array(self.accumulated_T)[sort_idx]
                s_rho = np.array(self.accumulated_rho)[sort_idx]
                s_cv = np.array(self.accumulated_cv)[sort_idx]

                s_order = 2.0 * np.abs(s_rho - 0.5)

                self.ax_density.plot(s_T, s_order, "o-", color="#27ae60", linewidth=2, label="Параметр порядка Δρ")
                self.ax_energy.plot(s_T, s_cv, "o-", color="#8e44ad", linewidth=2, label="Теплоёмкость Cv")
                self.ax_density.legend()
                self.ax_energy.legend()

            self.ax_density.set_title("3.3 Критические явления: Параметр порядка Δρ от Температуры")
            self.ax_density.set_ylabel("Δρ = 2|⟨ρ⟩ - 0.5|")
            self.ax_energy.set_title("3.3 Критические явления: Теплоёмкость Cv (Флуктуационный метод) от T")
            self.ax_energy.set_xlabel("Температура T")
            self.ax_energy.set_ylabel("Cv")

        elif idx == 3:
            if self.history_steps:
                self.ax_density.plot(self.history_steps, self.history_msd, color="#16a085", linewidth=2, label="Метрика MSD")
                self.ax_density.legend()

            if self.profile_snapshots:
                for step, profile in sorted(self.profile_snapshots.items()):
                    self.ax_energy.plot(profile, label=f"Шаг {step} MCSS")
                self.ax_energy.legend(loc="upper right")

            self.ax_density.set_title("3.4 Среднеквадратичное смещение метки ⟨Δx²⟩ от времени")
            self.ax_density.set_ylabel("MSD ⟨Δx² + Δy²⟩")
            self.ax_energy.set_title("3.4 Расплывание пространственного профиля плотности ρ(x)")
            self.ax_energy.set_xlabel("Координата решётки X")
            self.ax_energy.set_ylabel("Плотность подсистемы ρ")

        self.ax_density.grid(True)
        self.ax_energy.grid(True)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def calculate_statistics(self):
        cutoff = len(self.history_steps) // 2
        eq_density = self.history_density[cutoff:]
        eq_energy = self.history_energy[cutoff:]

        if not eq_density:
            return

        mean_rho = np.mean(eq_density)
        var_E = np.var(eq_energy)

        target_T = self.current_imported_T if self.current_imported_T else (self.slider_t.value() / 100.0)
        target_h = self.history_h[-1]

        cv_value = var_E / (target_T ** 2) if target_T > 0 else 0

        exists_T = any(np.isclose(target_T, t, atol=1e-5) for t in self.accumulated_T)
        if not exists_T and np.isclose(target_h, 0.0, atol=1e-5):
            self.accumulated_T.append(target_T)
            self.accumulated_rho.append(mean_rho)
            self.accumulated_cv.append(cv_value)

        exists_h = any(np.isclose(target_h, h, atol=1e-5) for h in self.accumulated_h)
        if not exists_h:
            self.accumulated_h.append(target_h)
            self.accumulated_rho_h.append(mean_rho)

        d_coeff = 0.0
        if len(self.history_steps) > 10:
            try:
                slope, _ = np.polyfit(self.history_steps, self.history_msd, 1)
                d_coeff = slope / 4.0
            except:
                pass

        beta_str = "Требуется больше точек при h=0, T < 2.26"
        tc = 2.269
        valid_ln_dt = []
        valid_ln_drho = []

        for t, r in zip(self.accumulated_T, self.accumulated_rho):
            if t < tc and (tc - t) > 1e-3:
                drho = 2.0 * abs(r - 0.5)
                if drho > 1e-4:
                    valid_ln_dt.append(np.log(tc - t))
                    valid_ln_drho.append(np.log(drho))

        if len(valid_ln_dt) >= 2:
            try:
                beta_fit, _ = np.polyfit(valid_ln_dt, valid_ln_drho, 1)
                beta_str = f"{beta_fit:.4f}  (Теория Онзагера = 0.125, Ван-дер-Ваальс = 0.5)"
            except:
                pass

        self.lbl_summary.setText(
            f"  ИТОГОВЫЕ МАКРОСКОПИЧЕСКИЕ ВЕЛИЧИНЫ:\n"
            f"   • [Параметры] Температура T: {target_T:.2f} | Внешнее поле h: {target_h:.2f}\n"
            f"   • [3.2] Средняя равновесная плотность ⟨ρ⟩  : {mean_rho:.4f}\n"
            f"   • [3.3] Теплоемкость Cv (Var(E)/T²)        : {cv_value:.2f}\n"
            f"   • [3.3] Рассчитанный критический индекс β  : {beta_str}\n"
            f"   • [3.4] Коэф. самодиффузии D (из наклона)  : {d_coeff:.6f} ед/шаг"
        )

    def export_to_csv(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить лог", "", "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            try:
                with open(file_path, mode="w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Step_MCSS", "Temperature", "Field", "Density", "Energy", "MSD"])
                    for step, t, h, dens, eng, msd in zip(
                            self.history_steps, self.history_T, self.history_h,
                            self.history_density, self.history_energy, self.history_msd
                    ):
                        writer.writerow([step, f"{t:.2f}", f"{h:.2f}", f"{dens:.4f}", f"{eng:.1f}", f"{msd:.2f}"])
                QMessageBox.information(self, "Успех", "Данные успешно сохранены для построения таблиц!")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Ошибка экспорта: {e}")

    def import_from_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить лог симуляции", "", "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            try:
                steps, temps, fields, densities, energies, msds = [], [], [], [], [], []
                with open(file_path, mode="r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    header = next(reader)

                    for row in reader:
                        if row:
                            steps.append(int(row[0]))
                            temps.append(float(row[1]))
                            fields.append(float(row[2]))
                            densities.append(float(row[3]))
                            energies.append(float(row[4]))
                            msds.append(float(row[5]) if len(row) > 5 else 0.0)

                self.history_steps = steps
                self.history_T = temps
                self.history_h = fields
                self.history_density = densities
                self.history_energy = energies
                self.history_msd = msds

                self.current_imported_T = np.mean(temps)
                self.tabs.setTabEnabled(1, True)
                self.tabs.setCurrentIndex(1)

                self.calculate_statistics()
                self.update_plots()

                QMessageBox.information(self, "Успех", "Данные импортированы. Точки добавлены на графики раздела 3.")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Неверный лог-файл:\n{e}")

    def on_parameter_changed(self):
        T = self.slider_t.value() / 100.0
        h = self.slider_h.value() / 100.0

        self.lbl_slider_t.setText(f"Температура (T): {T:.2f}")
        self.lbl_slider_h.setText(f"Внешнее поле (h): {h:.2f}")

        if self.worker and self.worker.isRunning():
            self.worker.update_parameters(T, h)

    def update_simulation_view(self, step, grid, density, energy, current_t, current_h, msd, profile_x, tr_r, tr_c):
        self.lbl_step.setText(f"Шаг (MCSS): {step}")
        self.lbl_density.setText(f"Плотность (ρ): {density:.3f}")
        self.lbl_energy.setText(f"Энергия (E): {energy:.1f}")
        self.lbl_msd.setText(f"Смещение метки ⟨Δx²⟩: {msd:.1f}")

        self.history_steps.append(step)
        self.history_density.append(density)
        self.history_energy.append(energy)
        self.history_T.append(current_t)
        self.history_h.append(current_h)
        self.history_msd.append(msd)

        if step in [0, 10, 50, 200, 500]:
            self.profile_snapshots[step] = profile_x.copy()

        if step % 50 == 0:
            self.update_plots()

        height, width = grid.shape
        img_data = ((1 - grid) * 255).astype(np.uint8)

        if 0 <= tr_r < height and 0 <= tr_c < width:
            img_data[tr_r, tr_c] = 128

        qimg = QImage(img_data.tobytes(), width, height, width, QImage.Format.Format_Grayscale8).copy()
        pixmap = QPixmap.fromImage(qimg)

        scaled_pixmap = pixmap.scaled(
            self.lbl_grid.width(),
            self.lbl_grid.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation
        )
        self.lbl_grid.setPixmap(scaled_pixmap)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SimulationApp()
    window.show()
    sys.exit(app.exec())
