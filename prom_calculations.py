import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('...')

isotherm = df.groupby('Field')['Density'].agg(['mean', 'std']).reset_index()
isotherm = isotherm.sort_values(by='Field')

plt.figure(figsize=(7, 5), dpi=300)
plt.errorbar(isotherm['Field'], isotherm['mean'], yerr=isotherm['std'],
             fmt='o-', color='#2c3e50', ecolor='#e74c3c', elinewidth=1, capsize=2,
             ms=4, label='Данные моделирования')

plt.axvline(x=-2.0, color='#7f8c8d', linestyle='--', alpha=0.8, label='Точка симметрии $h = -2.0$')
plt.axhline(y=0.5, color='#7f8c8d', linestyle='--', alpha=0.5)

plt.xlabel('Внешнее поле $h$', fontsize=11)
plt.ylabel('Средняя плотность $\\langle\\rho\\rangle$', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper left', fontsize=10)
plt.title('Изотерма решёточного газа при $T = 1.70$', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('isotherm_3_2.pdf')
