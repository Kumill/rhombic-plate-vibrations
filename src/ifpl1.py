import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.integrate import quad
from functools import lru_cache
from rhombic_plate import first_six_frequencies   # ваш модуль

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
    # Диапазон ε (в радианах), как во втором скрипте
    eps_rad = np.linspace(0, 0.2, 21)
    eps_deg = np.rad2deg(eps_rad)          # для оси X в градусах

    # --- FEM: первая собственная частота ---
    print("=== FEM (первая мода) ===")
    omega1_fem = []
    for eps in eps_rad:
        # first_six_frequencies принимает ε в радианах (отклонение от квадрата)
        omega, mesh, basis, modes = first_six_frequencies(eps, mesh_size=0.08)
        # Мода (1,1) – всегда первая (низшая) частота
        w1 = omega[0]
        omega1_fem.append(w1)
        if np.rad2deg(eps) % 2 == 0:
            print(f"  ε = {np.rad2deg(eps):.1f}°: Ω₁ = {w1:.4f}")
    omega1_fem = np.array(omega1_fem)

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

    # Извлечение ветвей (как в оригинале)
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

    # --- Построение графика ---
    eps_plot_deg_smooth = np.linspace(0, np.max(eps_deg), 200)
    eps_plot_rad_smooth = np.deg2rad(eps_plot_deg_smooth)

    plt.figure(figsize=(12, 8))

    # Асимптотики
    plt.plot(eps_plot_deg_smooth, omega_nondeg(1, eps_plot_rad_smooth), 'b-', lw=2, label='Asymp (1,1)')
    o12p, o12m = omega_degenerate(1, 2, eps_plot_rad_smooth)
    plt.plot(eps_plot_deg_smooth, o12p, 'r--', lw=2, label='Asymp (1,2)₊')
    plt.plot(eps_plot_deg_smooth, o12m, 'g--', lw=2, label='Asymp (1,2)₋')
    plt.plot(eps_plot_deg_smooth, omega_nondeg(2, eps_plot_rad_smooth), 'c-', lw=2, label='Asymp (2,2)')
    o13p, o13m = omega_degenerate(1, 3, eps_plot_rad_smooth)
    plt.plot(eps_plot_deg_smooth, o13p, 'm--', lw=2, label='Asymp (1,3)₊')
    plt.plot(eps_plot_deg_smooth, o13m, 'y--', lw=2, label='Asymp (1,3)₋')
    o23p, o23m = omega_degenerate(2, 3, eps_plot_rad_smooth)
    plt.plot(eps_plot_deg_smooth, o23p, 'k--', lw=2, label='Asymp (2,3)₊')
    plt.plot(eps_plot_deg_smooth, o23m, color='brown', linestyle='--', lw=2, label='Asymp (2,3)₋')
    plt.plot(eps_plot_deg_smooth, omega_nondeg(3, eps_plot_rad_smooth), 'purple', lw=2, label='Asymp (3,3)')

    # Точки Ритца
    plt.plot(eps_deg, f11, 'bo', markersize=4, label='Ritz (1,1)')
    plt.plot(eps_deg, f12_upper, 'ro', markersize=4, label='Ritz (1,2)₊')
    plt.plot(eps_deg, f12_lower, 'go', markersize=4, label='Ritz (1,2)₋')
    plt.plot(eps_deg, f22, 'co', markersize=4, label='Ritz (2,2)')
    plt.plot(eps_deg, f13_upper, 'mo', markersize=4, label='Ritz (1,3)₊')
    plt.plot(eps_deg, f13_lower, 'yo', markersize=4, label='Ritz (1,3)₋')
    plt.plot(eps_deg, f23_upper, 'ks', markersize=4, label='Ritz (2,3)₊')
    plt.plot(eps_deg, f23_lower, 's', color='brown', markersize=4, label='Ritz (2,3)₋')
    plt.plot(eps_deg, f33, 'p', color='purple', markersize=4, label='Ritz (3,3)')

    # FEM Ω₁ – третий график
    plt.plot(eps_deg, omega1_fem, 'r-', lw=2.5, marker='x', markersize=8,
             label='FEM Ω₁ (1,1)')

    plt.xlabel(r'$\varepsilon = 90^\circ - \alpha$, градусы', fontsize=14)
    plt.ylabel(r'$\Omega$', fontsize=14)
    plt.title('Сравнение асимптотики, метода Ритца и МКЭ (Ω₁)', fontsize=12)
    plt.legend(ncol=2, fontsize=8, loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.xlim(0, np.max(eps_deg))
    plt.ylim(0, 350)
    plt.tight_layout()
    plt.show()
