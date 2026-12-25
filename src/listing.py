# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.integrate import quad
from functools import lru_cache

pi = np.pi
pi2 = pi**2

# ----- Асимптотические формулы (по вашему примеру) -----
def omega_nondeg(m, eps):
    """Невырожденная мода (m,m) с поправкой второго порядка"""
    omega0 = 2 * pi2 * m**2
    return omega0 * np.sqrt(1 + 3*eps**2)

def omega_degenerate(m, n, eps):
    """Возвращает две ветви для пары (m,n), m != n, первый порядок"""
    omega0 = pi2 * (m**2 + n**2)
    delta_abs = 1 if (abs(m-n) % 2 == 1) else 0
    delta_sum = 1 if ((m+n) % 2 == 1) else 0
    h = 16 * pi2 * m * n * (m**2 + n**2) * (
        delta_abs / (m-n)**2 - delta_sum / (m+n)**2
    )
    omega2_plus = omega0**2 + h * eps
    omega2_minus = omega0**2 - h * eps
    return np.sqrt(np.maximum(omega2_plus, 0)), np.sqrt(np.maximum(omega2_minus, 0))

# ----------------------------------------------------------------------
# Сборка матриц (численное интегрирование с кэшированием)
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
        def integrand(x):
            return np.sin(m*pi*x) * np.sin(n*pi*x)
        return quad(integrand, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]

    @lru_cache(maxsize=None)
    def int_cc(m, n):
        if m == n:
            return 0.5
        def integrand(x):
            return np.cos(m*pi*x) * np.cos(n*pi*x)
        return quad(integrand, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]

    @lru_cache(maxsize=None)
    def int_sc(m, n):
        def integrand(x):
            return np.sin(m*pi*x) * np.cos(n*pi*x)
        return quad(integrand, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]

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

# ----------------------------------------------------------------------
if __name__ == "__main__":
    M = N = 10                # размер базиса
    nu = 0.3
    eps_values = np.linspace(0, 0.2, 21)
    num_modes = 15

    freq_numerical = {}
    print("Выполняется серия расчётов...")
    for eps in eps_values:
        alpha = np.pi/2 - eps
        K, M_mass = assemble_matrices(alpha, M, N, nu)
        freqs, _ = solve_ritz(K, M_mass, num_modes)
        freq_numerical[eps] = freqs
        print(f"ε = {eps:.3f} → первые 6 частот: {freqs[:6].round(4)}")

    # --- Извлечение данных для нужных мод с сортировкой ветвей ---
    # Индексы при ε=0 для M=N=10 (проверено):
    # 0: (1,1)
    # 1: (1,2)
    # 2: (2,1)
    # 3: (2,2)
    # 4: (1,3)
    # 5: (3,1)
    # 6: (2,3)
    # 7: (3,2)
    # 8: (3,3)
    # ... остальные

    eps_arr = np.array(eps_values)

    # (1,1)
    f11 = np.array([freq_numerical[e][0] for e in eps_values])

    # (1,2) и (2,1)
    f12a = np.array([freq_numerical[e][1] for e in eps_values])
    f12b = np.array([freq_numerical[e][2] for e in eps_values])
    f12_upper = np.maximum(f12a, f12b)
    f12_lower = np.minimum(f12a, f12b)

    # (2,2)
    f22 = np.array([freq_numerical[e][3] for e in eps_values])

    # (1,3) и (3,1)
    f13a = np.array([freq_numerical[e][4] for e in eps_values])
    f13b = np.array([freq_numerical[e][5] for e in eps_values])
    f13_upper = np.maximum(f13a, f13b)
    f13_lower = np.minimum(f13a, f13b)

    # (2,3) и (3,2)
    f23a = np.array([freq_numerical[e][6] for e in eps_values])
    f23b = np.array([freq_numerical[e][7] for e in eps_values])
    f23_upper = np.maximum(f23a, f23b)
    f23_lower = np.minimum(f23a, f23b)

    # (3,3)
    f33 = np.array([freq_numerical[e][8] for e in eps_values])
    
    
    # --- Вычисление погрешностей ---
print("\nОтносительные погрешности (%) при различных ε:")
print("ε\t(1,1)\t(1,2)_+\t(1,2)_-\t(2,2)\t(1,3)_+\t(1,3)_-")
for eps, f11_val, f12_up, f12_low, f22_val, f13_up, f13_low in zip(
        eps_arr, f11, f12_upper, f12_lower, f22, f13_upper, f13_lower):
    a11 = omega_nondeg(1, eps)
    a12p, a12m = omega_degenerate(1, 2, eps)
    a22 = omega_nondeg(2, eps)
    a13p, a13m = omega_degenerate(1, 3, eps)
    err11 = abs(f11_val - a11)/f11_val * 100
    err12p = abs(f12_up - a12p)/f12_up * 100
    err12m = abs(f12_low - a12m)/f12_low * 100
    err22 = abs(f22_val - a22)/f22_val * 100
    err13p = abs(f13_up - a13p)/f13_up * 100
    err13m = abs(f13_low - a13m)/f13_low * 100
    print(f"{eps:.3f}\t{err11:.2f}\t{err12p:.2f}\t{err12m:.2f}\t{err22:.2f}\t{err13p:.2f}\t{err13m:.2f}")
    

    # --- Построение графика ---
    plt.figure(figsize=(12, 8))
    eps_plot = np.linspace(0, 0.2, 200)

    # (1,1)
    plt.plot(eps_plot, omega_nondeg(1, eps_plot), 'b-', lw=2, label='Asymp (1,1)')
    plt.plot(eps_arr, f11, 'bo', markersize=4, label='Ritz (1,1)')

    # (1,2) и (2,1)
    o12p, o12m = omega_degenerate(1, 2, eps_plot)
    plt.plot(eps_plot, o12p, 'r--', lw=2, label='Asymp (1,2)₊')
    plt.plot(eps_plot, o12m, 'g--', lw=2, label='Asymp (1,2)₋')
    plt.plot(eps_arr, f12_upper, 'ro', markersize=4, label='Ritz (1,2)₊')
    plt.plot(eps_arr, f12_lower, 'go', markersize=4, label='Ritz (1,2)₋')

    # (2,2)
    plt.plot(eps_plot, omega_nondeg(2, eps_plot), 'c-', lw=2, label='Asymp (2,2)')
    plt.plot(eps_arr, f22, 'co', markersize=4, label='Ritz (2,2)')

    # (1,3) и (3,1)
    o13p, o13m = omega_degenerate(1, 3, eps_plot)
    plt.plot(eps_plot, o13p, 'm--', lw=2, label='Asymp (1,3)₊')
    plt.plot(eps_plot, o13m, 'y--', lw=2, label='Asymp (1,3)₋')
    plt.plot(eps_arr, f13_upper, 'mo', markersize=4, label='Ritz (1,3)₊')
    plt.plot(eps_arr, f13_lower, 'yo', markersize=4, label='Ritz (1,3)₋')

    # (2,3) и (3,2)
    o23p, o23m = omega_degenerate(2, 3, eps_plot)
    plt.plot(eps_plot, o23p, 'k--', lw=2, label='Asymp (2,3)₊')
    plt.plot(eps_plot, o23m, 'brown', linestyle='--', lw=2, label='Asymp (2,3)₋')
    plt.plot(eps_arr, f23_upper, 'ks', markersize=4, label='Ritz (2,3)₊')
    plt.plot(eps_arr, f23_lower, 's', color='brown', markersize=4, label='Ritz (2,3)₋')

    # (3,3)
    plt.plot(eps_plot, omega_nondeg(3, eps_plot), 'purple', lw=2, label='Asymp (3,3)')
    plt.plot(eps_arr, f33, 'p', color='purple', markersize=4, label='Ritz (3,3)')

    plt.xlabel(r'$\varepsilon$', fontsize=14)
    plt.ylabel(r'$\Omega$', fontsize=14)
    plt.title('Сравнение асимптотики и численного решения Ритца', fontsize=12)
    plt.legend(ncol=2, fontsize=8, loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.xlim(0, 0.2)
    plt.ylim(0, 350)
    
    plt.tick_params(axis='both', which='major', labelsize=19)
    
    plt.tight_layout()
    plt.show()
