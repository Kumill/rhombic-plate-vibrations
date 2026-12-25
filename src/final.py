import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

pi = np.pi
pi2 = pi**2
pi4 = pi**4

def h_value(m, n):
    """Коэффициент расщепления h для пары (m,n)."""
    delta_abs = 1 if (abs(m - n) % 2 == 1) else 0
    delta_sum = 1 if ((m + n) % 2 == 1) else 0
    return 16 * pi2 * m * n * (m**2 + n**2) * (
        delta_abs / (m - n)**2 - delta_sum / (m + n)**2
    )

def degenerate_frequencies(m, n, eps):
    """Возвращает Ω₊ и Ω₋ для пары (m,n) при заданном ε."""
    omega0_sq = pi4 * (m**2 + n**2)**2
    h = h_value(m, n)
    omega_plus = np.sqrt(np.maximum(omega0_sq + h * eps, 0))
    omega_minus = np.sqrt(np.maximum(omega0_sq - h * eps, 0))
    return omega_plus, omega_minus

# Диапазон ε
eps_rad = np.linspace(0, 0.15, 200)

# Пары (m,n) с n=1,2 и m от n+1 до 5
pairs = []
for n in range(1, 3):
    for m in range(n+1, 6):
        pairs.append((m, n))

colors = plt.cm.tab10(np.linspace(0, 1, len(pairs)))

plt.figure(figsize=(12, 7))

for idx, (m, n) in enumerate(pairs):
    omega_plus, omega_minus = degenerate_frequencies(m, n, eps_rad)
    color = colors[idx]
    plt.plot(eps_rad, omega_plus, color=color, linestyle='-')
    plt.plot(eps_rad, omega_minus, color=color, linestyle='--')

# Создание легенды
legend_elements = []
for idx, (m, n) in enumerate(pairs):
    legend_elements.append(Line2D([0], [0], color=colors[idx], lw=2,
                                  label=f'({m},{n})'))
legend_elements.append(Line2D([0], [0], color='black', lw=2, linestyle='-',
                              label=r'$\Omega_+$'))
legend_elements.append(Line2D([0], [0], color='black', lw=2, linestyle='--',
                              label=r'$\Omega_-$'))

plt.legend(handles=legend_elements, fontsize=9, ncol=2, loc='upper left')
plt.xlabel(r'$\varepsilon$, рад', fontsize=14)
plt.ylabel(r'$\Omega$', fontsize=14)
plt.title(r'Расщеплённые частоты ромбовидной пластины' + '\n' +
          r'(аналитические формулы)', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.7)
plt.xlim(0, 0.15)

plt.tick_params(axis='both', which='major', labelsize=30)

plt.tight_layout()
plt.savefig('degenerate_freqs_all.pdf', dpi=150)
plt.savefig('degenerate_freqs_all.png', dpi=150)
plt.show()
