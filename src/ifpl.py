import numpy as np
import matplotlib.pyplot as plt
import os

# Диапазон значений ε
epsilon = np.linspace(-1, 1, 200)  # можно изменить, например, от 0 до 1

# Значения n из таблицы
n_values = np.arange(1, 10)

# Создание графика
plt.figure(figsize=(10, 6))

for n in n_values:
    Omega = 2 * np.pi**2 * n**2 * (1 + 1.5 * epsilon**2)
    plt.plot(epsilon, Omega, label=f'n = {n}')

plt.xlabel(r'$\varepsilon$')
plt.ylabel(r'$\Omega$')
plt.title(r'Зависимость $\Omega(\varepsilon)$ для различных $n$')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tick_params(axis='both', which='major', labelsize=30)

# Создание папки "Изображения", если её нет
save_dir = 'Изображения'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Сохранение графика
save_path = os.path.join(save_dir, 'ifpl.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f'График сохранён как {save_path}')

plt.show()
