# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.integrate import quad
from functools import lru_cache

pi = np.pi
pi2 = pi**2

# ------------------------------------------------------------
# Метод Релея–Ритца (скопировано из листинга 2)
# ------------------------------------------------------------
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
            I_ss_xi = int_ss(mi, mj)   # здесь в оригинале опечатка: было (mi, nj), должно быть (mi, mj)
            I_ss_eta = int_ss(ni, nj)  # аналогично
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
            Bi = 2 * cot * csc * pi_ni * pi_ni  # (ориг. версия)
            Bj = 2 * cot * csc * pi_mj * pi_nj
            Di = cot * pi_ni**2
            Dj = cot * pi_mj**2
            Ei = csc * pi_ni * pi_ni
            Ej = csc * pi_mj * pi_nj

            K_int = 0.0
            K_int += (pi_ni**2) * (pi_mj**2) * I_ss_xi * I_ss_eta
            K_int += Ai * Aj * I_ss_xi * I_ss_eta
            K_int += Ai * Bj * I_ss_xi * I_sc_eta
            K_int += Aj * Bi * I_cs_xi * I_cs_eta
            K_int += Bi * Bj * I_cc_xi * I_cc_eta
            K_int += nu * ((Aj * pi_ni**2 + Ai * pi_mj**2) * I_ss_xi * I_ss_eta
                           + Bj * pi_ni**2 * I_ss_xi * I_sc_eta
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
    eigvals, _ = eigh(K, M_mass)
    eigvals = eigvals[:num_modes]
    eigvals = np.maximum(eigvals, 0)
    return np.sqrt(eigvals), None  # векторы не нужны

# ------------------------------------------------------------
# Асимптотическая формула для (1,1)
# ------------------------------------------------------------
def omega11_asymptotic(alpha):
    """Безразмерная частота Ω₁ по формуле (71) для n=1.
       alpha – острый угол ромба в радианах."""
    eps = pi/2 - alpha
    return 2 * pi2 * np.sqrt(1 + 1.5 * eps**2)

# ------------------------------------------------------------
# Построение графика
# ------------------------------------------------------------
if __name__ == "__main__":
    M = N = 10
    nu = 0.3

    # Углы от 30° до 90°
    alphas_deg = np.linspace(30, 90, 61)  # 61 точка (шаг ~1°)
    alphas_rad = np.deg2rad(alphas_deg)

    # Расчёт методом Ритца
    omega1_ritz = []
    print("Расчёт методом Релея–Ритца...")
    for idx, alpha in enumerate(alphas_rad):
        K, Mm = assemble_matrices(alpha, M, N, nu)
        freqs, _ = solve_ritz(K, Mm, num_modes=6)
        omega1_ritz.append(freqs[0])
        if (idx+1) % 10 == 0:
            print(f"  {idx+1}/{len(alphas_rad)} углов выполнено")
    omega1_ritz = np.array(omega1_ritz)

    # Асимптотика
    omega1_asymp = omega11_asymptotic(alphas_rad)

    # Построение
    plt.figure(figsize=(10, 6))
    plt.plot(alphas_deg, omega1_ritz, 'b-', linewidth=2, label='Метод Релея–Ритца')
    plt.plot(alphas_deg, omega1_asymp, 'r--', linewidth=2, label='Асимптотика (1,1)')

    # Отмечаем точку минимума (α=90°, квадрат)
    idx_min = np.argmin(omega1_ritz)
    alpha_min = alphas_deg[idx_min]
    omega_min = omega1_ritz[idx_min]
    plt.scatter(alpha_min, omega_min, color='red', s=100, zorder=5,
                label=f'Минимум: α = {alpha_min:.1f}°, Ω₁ = {omega_min:.3f}')

    plt.xlabel('Острый угол ромба α, градусы', fontsize=14)
    plt.ylabel('Безразмерная частота Ω₁', fontsize=14)
    plt.title('Зависимость первой собственной частоты от острого угла ромба', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.xlim(30, 90)
    plt.tight_layout()

    # Сохранение
    plt.savefig('omega1_vs_alpha.pdf', dpi=150)
    plt.savefig('omega1_vs_alpha.png', dpi=150)
    plt.show()
    print("График сохранён в omega1_vs_alpha.pdf / png")
