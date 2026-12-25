import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.integrate import quad
from functools import lru_cache

# Предполагаем, что в модуле rhombic_plate есть функция, возвращающая первые num_modes FEM-частот.
# Для данного примера используется get_fem_frequencies (вместо first_six_frequencies).
# Если такой нет, можно модифицировать first_six_frequencies, добавив параметр num_modes.
try:
    from rhombic_plate import get_fem_frequencies
except ImportError:
    # Заглушка: если модуль отсутствует, создаём пустую функцию, чтобы код можно было прочитать.
    def get_fem_frequencies(eps, mesh_size=0.08, num_modes=9):
        # В реальной задаче здесь вызывается МКЭ-решатель для ромбической пластины
        return np.zeros(num_modes)

pi = np.pi
pi2 = pi**2

# ============================================================
# Асимптотические формулы
# ============================================================
def omega_nondeg(m, eps):
    omega0 = 2 * pi2 * m**2
    return omega0 * np.sqrt(1 + 3*eps**2)

def omega_degenerate(m, n, eps):
    omega0 = pi2 * (m**2 + n**2)
    delta_abs = 1 if (abs(m-n) % 2 == 1) else 0
    delta_sum = 1 if ((m+n) % 2 == 1) else 0
    h = 16 * pi2 * m * n * (m**2 + n**2) * (
        delta_abs / (m-n)**2 - delta_sum / (m+n)**2
    )
    omega2_plus = omega0**2 + h * eps
    omega2_minus = omega0**2 - h * eps
    return np.sqrt(np.maximum(omega2_plus, 0)), np.sqrt(np.maximum(omega2_minus, 0))

# ============================================================
# Сборка матриц (метод Ритца)
# ============================================================
def assemble_matrices(alpha, M, N, nu=0.3):
    a = 1.0
    sin_alpha = np.sin(alpha)
    cos_alpha = np.cos(alpha)
    jacobian = a**2 * sin_alpha
    num_basis = M * N
    K = np.zeros((num_basis, num_basis))
    M_mass = np.zeros((num_basis, num_basis))

    @lru_cache(maxsize=None)
    def int_ss(m, n):
        if m == n:
            return 0.5
        return quad(lambda x: np.sin(m*pi*x) * np.sin(n*pi*x), 0, 1,
                    epsabs=1e-12, epsrel=1e-12)[0]

    @lru_cache(maxsize=None)
    def int_cc(m, n):
        if m == n:
            return 0.5
        return quad(lambda x: np.cos(m*pi*x) * np.cos(n*pi*x), 0, 1,
                    epsabs=1e-12, epsrel=1e-12)[0]

    @lru_cache(maxsize=None)
    def int_sc(m, n):
        return quad(lambda x: np.sin(m*pi*x) * np.cos(n*pi*x), 0, 1,
                    epsabs=1e-12, epsrel=1e-12)[0]

    cot = cos_alpha / sin_alpha
    csc = 1.0 / sin_alpha
    cot2 = cot**2
    csc2 = csc**2

    basis = [(m, n) for m in range(1, M+1) for n in range(1, N+1)]

    for i, (mi, ni) in enumerate(basis):
        for j, (mj, nj) in enumerate(basis):
            I_ss_xi = int_ss(mi, mj)
            I_ss_eta = int_ss(ni, nj)
            I_cc_xi = int_cc(mi, mj)
            I_cc_eta = int_cc(ni, nj)
            I_sc_xi = int_sc(mi, mj)
            I_sc_eta = int_sc(ni, nj)
            I_cs_xi = int_sc(mj, mi)
            I_cs_eta = int_sc(nj, ni)

            pi_mi = mi * pi
            pi_ni = ni * pi
            pi_mj = mj * pi
            pi_nj = nj * pi

            Ai = cot2 * pi_mi**2 + csc2 * pi_ni**2
            Aj = cot2 * pi_mj**2 + csc2 * pi_nj**2
            Bi = 2 * cot * csc * pi_mi * pi_ni
            Bj = 2 * cot * csc * pi_mj * pi_nj
            Di = cot * pi_mi**2
            Dj = cot * pi_mj**2
            Ei = csc * pi_mi * pi_ni
            Ej = csc * pi_mj * pi_nj

            K_int = 0.0
            K_int += (pi_mi**2) * (pi_mj**2) * I_ss_xi * I_ss_eta
            K_int += Ai * Aj * I_ss_xi * I_ss_eta
            K_int += Ai * Bj * I_ss_xi * I_sc_eta
            K_int += Aj * Bi * I_cs_xi * I_cs_eta
            K_int += Bi * Bj * I_cc_xi * I_cc_eta
            K_int += nu * ((Aj * pi_mi**2 + Ai * pi_mj**2) * I_ss_xi * I_ss_eta
                           + Bj * pi_mi**2 * I_ss_xi * I_sc_eta
                           + Bi * pi_mj**2 * I_cs_xi * I_cs_eta)
            K_int += 2*(1-nu) * (Di * Dj * I_ss_xi * I_ss_eta
                                 + Di * Ej * I_ss_xi * I_sc_eta
                                 + Dj * Ei * I_cs_xi * I_cs_eta
                                 + Ei * Ej * I_cc_xi * I_cc_eta)

            K[i, j] = K_int * jacobian
            M_mass[i, j] = jacobian * I_ss_xi * I_ss_eta

    K = 0.5 * (K + K.T)
    M_mass = 0.5 * (M_mass + M_mass.T)
    return K, M_mass

def solve_ritz(K, M_mass, num_modes=15):
    eigvals, eigvecs = eigh(K, M_mass)
    eigvals = eigvals[:num_modes]
    eigvals = np.maximum(eigvals, 0)
    return np.sqrt(eigvals), eigvecs[:, :num_modes]

# ============================================================
# Основной блок
# ============================================================
if __name__ == "__main__":
    # Диапазон ε (в радианах)
    eps_rad = np.linspace(0, 0.2, 21)
    eps_deg = np.rad2deg(eps_rad)          # для оси X в градусах

    # --- FEM: первые 9 собственных частот ---
    print("=== FEM ===")
    fem_freqs_all = []
    for eps in eps_rad:
        # Получаем первые 9 частот (вместо first_six_frequencies используем get_fem_frequencies)
        freqs = get_fem_frequencies(eps, mesh_size=0.08, num_modes=9)
        fem_freqs_all.append(freqs)
        if np.rad2deg(eps) % 2 == 0:
            print(f"  ε = {np.rad2deg(eps):.1f}°: первые 9 частот: {np.round(freqs, 4)}")
    fem_freqs_all = np.array(fem_freqs_all)   # shape (len(eps), 9)

    # Предполагаем, что порядок FEM-мод совпадает с ритцевским:
    fem_f11 = fem_freqs_all[:, 0]
    fem_f12a = fem_freqs_all[:, 1]; fem_f12b = fem_freqs_all[:, 2]
    fem_f12_upper = np.maximum(fem_f12a, fem_f12b)
    fem_f12_lower = np.minimum(fem_f12a, fem_f12b)

    fem_f22 = fem_freqs_all[:, 3]
    fem_f13a = fem_freqs_all[:, 4]; fem_f13b = fem_freqs_all[:, 5]
    fem_f13_upper = np.maximum(fem_f13a, fem_f13b)
    fem_f13_lower = np.minimum(fem_f13a, fem_f13b)

    fem_f23a = fem_freqs_all[:, 6]; fem_f23b = fem_freqs_all[:, 7]
    fem_f23_upper = np.maximum(fem_f23a, fem_f23b)
    fem_f23_lower = np.minimum(fem_f23a, fem_f23b)

    fem_f33 = fem_freqs_all[:, 8]

    # --- Метод Ритца ---
    print("\n=== Метод Ритца ===")
    M = N = 10
    nu = 0.3
    num_modes = 15
    freq_ritz = {}

    for eps in eps_rad:
        alpha = np.pi/2 - eps
        K, M_mass = assemble_matrices(alpha, M, N, nu)
        freqs, _ = solve_ritz(K, M_mass, num_modes)
        freq_ritz[eps] = freqs
        print(f"  ε = {eps:.3f} рад → первые 6 частот: {freqs[:6].round(4)}")

    # Извлечение ветвей Ритца
    f11 = np.array([freq_ritz[e][0] for e in eps_rad])
    f12a = np.array([freq_ritz[e][1] for e in eps_rad])
    f12b = np.array([freq_ritz[e][2] for e in eps_rad])
    f12_upper = np.maximum(f12a, f12b)
    f12_lower = np.minimum(f12a, f12b)

    f22 = np.array([freq_ritz[e][3] for e in eps_rad])
    f13a = np.array([freq_ritz[e][4] for e in eps_rad])
    f13b = np.array([freq_ritz[e][5] for e in eps_rad])
    f13_upper = np.maximum(f13a, f13b)
    f13_lower = np.minimum(f13a, f13b)

    f23a = np.array([freq_ritz[e][6] for e in eps_rad])
    f23b = np.array([freq_ritz[e][7] for e in eps_rad])
    f23_upper = np.maximum(f23a, f23b)
    f23_lower = np.minimum(f23a, f23b)

    f33 = np.array([freq_ritz[e][8] for e in eps_rad])

    # Гладкая сетка для асимптотик
    eps_plot_deg_smooth = np.linspace(0, np.max(eps_deg), 200)
    eps_plot_rad_smooth = np.deg2rad(eps_plot_deg_smooth)

    # Словари для удобства построения
    ritz_data = {
        '11': f11,
        '12_plus': f12_upper, '12_minus': f12_lower,
        '22': f22,
        '13_plus': f13_upper, '13_minus': f13_lower,
        '23_plus': f23_upper, '23_minus': f23_lower,
        '33': f33
    }

    fem_data = {
        '11': fem_f11,
        '12_plus': fem_f12_upper, '12_minus': fem_f12_lower,
        '22': fem_f22,
        '13_plus': fem_f13_upper, '13_minus': fem_f13_lower,
        '23_plus': fem_f23_upper, '23_minus': fem_f23_lower,
        '33': fem_f33
    }

    # Параметры групп графиков: (название, ключи ритц/FEM, асимптотическая функция)
    groups = [
        {
            'title': 'Mode (1,1)',
            'asymp_func': lambda e: omega_nondeg(1, e),
            'asymp_labels': ['Asymp (1,1)'],
            'keys': [('11', 'Ritz (1,1)', 'FEM (1,1)')],
            'linestyle_asymp': ['b-'],
            'marker_ritz': 'bo',
            'marker_fem': 'rx'
        },
        {
            'title': 'Modes (1,2)±',
            'asymp_func': lambda e: omega_degenerate(1, 2, e),
            'asymp_labels': ['Asymp (1,2)₊', 'Asymp (1,2)₋'],
            'keys': [('12_plus', 'Ritz (1,2)₊', 'FEM (1,2)₊'),
                     ('12_minus', 'Ritz (1,2)₋', 'FEM (1,2)₋')],
            'linestyle_asymp': ['r--', 'g--'],
            'marker_ritz': ['ro', 'go'],
            'marker_fem': ['rx', 'gx']
        },
        {
            'title': 'Mode (2,2)',
            'asymp_func': lambda e: omega_nondeg(2, e),
            'asymp_labels': ['Asymp (2,2)'],
            'keys': [('22', 'Ritz (2,2)', 'FEM (2,2)')],
            'linestyle_asymp': ['c-'],
            'marker_ritz': 'co',
            'marker_fem': 'cx'
        },
        {
            'title': 'Modes (1,3)±',
            'asymp_func': lambda e: omega_degenerate(1, 3, e),
            'asymp_labels': ['Asymp (1,3)₊', 'Asymp (1,3)₋'],
            'keys': [('13_plus', 'Ritz (1,3)₊', 'FEM (1,3)₊'),
                     ('13_minus', 'Ritz (1,3)₋', 'FEM (1,3)₋')],
            'linestyle_asymp': ['m--', 'y--'],
            'marker_ritz': ['mo', 'yo'],
            'marker_fem': ['mx', 'yx']
        },
        {
            'title': 'Modes (2,3)±',
            'asymp_func': lambda e: omega_degenerate(2, 3, e),
            'asymp_labels': ['Asymp (2,3)₊', 'Asymp (2,3)₋'],
            'keys': [('23_plus', 'Ritz (2,3)₊', 'FEM (2,3)₊'),
                     ('23_minus', 'Ritz (2,3)₋', 'FEM (2,3)₋')],
            'linestyle_asymp': ['k--', 'brown'],
            'marker_ritz': ['ks', 's'],
            'marker_fem': ['kx', 'x']
        },
        {
            'title': 'Mode (3,3)',
            'asymp_func': lambda e: omega_nondeg(3, e),
            'asymp_labels': ['Asymp (3,3)'],
            'keys': [('33', 'Ritz (3,3)', 'FEM (3,3)')],
            'linestyle_asymp': ['purple'],
            'marker_ritz': 'p',
            'marker_fem': 'x'
        }
    ]

    # Цикл по группам – каждая на отдельной картинке
    for grp in groups:
        plt.figure(figsize=(10, 6))

        # Асимптотики
        asmp = grp['asymp_func'](eps_plot_rad_smooth)
        if isinstance(asmp, tuple):   # вырожденная пара
            for curve, label, ls in zip(asmp, grp['asymp_labels'], grp['linestyle_asymp']):
                plt.plot(eps_plot_deg_smooth, curve, ls, lw=2, label=label)
        else:                         # невырожденная мода
            plt.plot(eps_plot_deg_smooth, asmp, grp['linestyle_asymp'][0], lw=2,
                     label=grp['asymp_labels'][0])

        # Точки Ритца и FEM
        for idx, (key, ritz_label, fem_label) in enumerate(grp['keys']):
            # Ритц
            ritz_marker = grp['marker_ritz'] if isinstance(grp['marker_ritz'], str) else grp['marker_ritz'][idx]
            plt.plot(eps_deg, ritz_data[key], ritz_marker, markersize=5, label=ritz_label)
            # FEM
            fem_marker = grp['marker_fem'] if isinstance(grp['marker_fem'], str) else grp['marker_fem'][idx]
            plt.plot(eps_deg, fem_data[key], fem_marker, markersize=7, markeredgewidth=1.5,
                     label=fem_label)

        plt.xlabel(r'$\varepsilon = 90^\circ - \alpha$, градусы', fontsize=14)
        plt.ylabel(r'$\Omega$', fontsize=14)
        plt.title(grp['title'], fontsize=14)
        plt.legend(fontsize=9, loc='best')
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.xlim(0, np.max(eps_deg))
        plt.ylim(0, 350)
        plt.tight_layout()
        plt.show()
