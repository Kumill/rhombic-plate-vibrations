"""
Eigenfrequencies of a simply-supported rhombic plate.

Solves the dimensionless Kirchhoff plate eigenvalue problem
    a(W, V) = ω² (W, V),     a(u, v) = ν (Δu)(Δv) + (1−ν) H(u):H(v)
on a rhombus with unit side and acute angle  α = π/2 − ε,
with W = 0 essential on ∂Ω and the moment condition M_n = 0 natural.

FEM space: conforming Argyris triangle (P5, C¹).
Mesh:      pygmsh.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh, null_space

import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from skfem import MeshTri, Basis, ElementTriArgyris, BilinearForm
from skfem.helpers import dd, ddot, trace
from skfem.io.meshio import from_meshio

import pygmsh


# ===========================================================
# 1.  Geometry  &  mesh
# ===========================================================

def rhombus_vertices(epsilon: float) -> np.ndarray:
    """Vertices of the rhombus: side 1, acute angle  α = π/2 − ε."""
    alpha = np.pi / 2.0 - epsilon
    return np.array([
        [0.0,                 0.0          ],
        [1.0,                 0.0          ],
        [1.0 + np.cos(alpha), np.sin(alpha)],
        [np.cos(alpha),       np.sin(alpha)],
    ])


def make_rhombus_mesh(epsilon: float = 0.0,
                      mesh_size: float = 0.08) -> MeshTri:
    V = rhombus_vertices(epsilon)
    with pygmsh.geo.Geometry() as geom:
        geom.add_polygon([(v[0], v[1], 0.0) for v in V],
                         mesh_size=mesh_size)
        msh = geom.generate_mesh(dim=2, verbose=False)
    return from_meshio(msh)


# ===========================================================
# 2.  Bilinear forms (Kirchhoff plate, ν = 0.3, D = 1, ρh = 1)
# ===========================================================

NU = 0.3

@BilinearForm
def kirchhoff_K(u, v, _):
    Hu, Hv = dd(u), dd(v)
    return NU * trace(Hu) * trace(Hv) + (1.0 - NU) * ddot(Hu, Hv)


@BilinearForm
def mass_M(u, v, _):
    return u * v


# ===========================================================
# 3.  W ≡ 0 on  ∂Ω   →   linear constraints on Argyris DOFs
# ===========================================================
#
# The trace of an Argyris function on a *straight* edge is a 5th-degree
# polynomial in the arc-length parameter.  It is fully determined by
# (u, u_t, u_tt) at the two endpoints.  Hence W ≡ 0 on a polygon edge
# of unit tangent t = (t_x, t_y) is enforced by, at each end vertex,
#
#       u                                        = 0,
#       t_x u_x  +  t_y u_y                      = 0,
#       t_x² u_xx + 2 t_x t_y u_xy + t_y² u_yy   = 0.
#
# At a corner two such constraint blocks are imposed (one per incident
# polygon edge).  The mid-edge normal-derivative DOF u_n stays free —
# that gives the natural condition M_n = 0 of a simple support.
#
# Implementation:   build a sparse change-of-basis  Z  whose columns
# span the constraint manifold.  At each vertex the local 6×k null
# space of the local 6-DOF constraint block is computed; identity
# columns are used at interior vertices and at all u_n DOFs.

def build_ss_basis(mesh: MeshTri,
                   basis: Basis,
                   epsilon: float,
                   tol: float = 1e-7) -> sp.csr_matrix:
    V = rhombus_vertices(epsilon)
    poly_edges = []
    for i in range(4):
        a = V[i]
        b = V[(i + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        poly_edges.append((a, d / L, L))

    # boundary mesh-vertices
    bf = mesh.boundary_facets()
    bvtx = set(np.unique(mesh.facets[:, bf].ravel()).tolist())

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    free_col = 0

    P = mesh.p

    # ---- nodal DOFs -----------------------------------------------------
    for v_idx in range(P.shape[1]):
        loc6 = basis.nodal_dofs[:, v_idx]                  # 6 indices

        if v_idx in bvtx:
            p = P[:, v_idx]
            tangents = []
            for a, t, L in poly_edges:
                d = p - a
                s = float(d @ t)
                if -tol <= s <= L + tol:
                    perp = abs(d[0] * t[1] - d[1] * t[0])
                    if perp < tol * max(1.0, L):
                        tangents.append(t)

            # local constraint matrix
            C_loc = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]       # u = 0
            for tx, ty in tangents:
                C_loc.append([0.0, tx,  ty,  0.0,        0.0,         0.0])
                C_loc.append([0.0, 0.0, 0.0, tx*tx, 2.0*tx*ty, ty*ty])
            C_loc = np.asarray(C_loc, dtype=float)

            Z_loc = null_space(C_loc)                      # 6 × k_v

            for j in range(Z_loc.shape[1]):
                col = Z_loc[:, j]
                for i in range(6):
                    if abs(col[i]) > 1e-14:
                        rows.append(int(loc6[i]))
                        cols.append(free_col)
                        vals.append(float(col[i]))
                free_col += 1
        else:
            # interior vertex – identity
            for i in range(6):
                rows.append(int(loc6[i]))
                cols.append(free_col)
                vals.append(1.0)
                free_col += 1

    # ---- mid-edge u_n DOFs (always free) --------------------------------
    n_fdof = basis.facet_dofs.shape[0]                     # = 1 for Argyris
    for f_idx in range(mesh.facets.shape[1]):
        loc = basis.facet_dofs[:, f_idx]
        for i in range(n_fdof):
            rows.append(int(loc[i]))
            cols.append(free_col)
            vals.append(1.0)
            free_col += 1

    return sp.csr_matrix((vals, (rows, cols)),
                         shape=(basis.N, free_col))


# ===========================================================
# 4.  Assemble + solve constrained generalised eigenproblem
# ===========================================================

def first_six_frequencies(epsilon: float,
                          mesh_size: float = 0.08
                          ) -> tuple[np.ndarray, MeshTri, Basis, np.ndarray]:
    """Return (ω[6], mesh, basis, modes[N×6])."""
    mesh  = make_rhombus_mesh(epsilon, mesh_size)
    basis = Basis(mesh, ElementTriArgyris())
    K = kirchhoff_K.assemble(basis)
    M = mass_M.assemble(basis)
    Z = build_ss_basis(mesh, basis, epsilon)

    Kr = (Z.T @ K @ Z).toarray()
    Mr = (Z.T @ M @ Z).toarray()
    Kr = 0.5 * (Kr + Kr.T)
    Mr = 0.5 * (Mr + Mr.T)

    lam, y = eigh(Kr, Mr)
    omega = np.sqrt(np.maximum(lam[:6], 0.0))
    modes = Z @ y[:, :6]
    return omega, mesh, basis, modes


# ===========================================================
# 4½. Identify modes by overlap with sin(mπx̃) sin(nπỹ)
# ===========================================================
# The rhombus is the affine image of the unit square [0,1]² under
#     (x, y)  ↦  (x + y cos α,  y sin α).
# So vertex (X, Y) of the rhombus corresponds to reference square
# coordinates  (x̃, ỹ) = (X − Y cot α,  Y / sin α).
# We label a FEM mode by the (m, n) that maximises
#     |⟨ W_FEM ,  sin(mπ x̃) sin(nπ ỹ) ⟩|
# evaluated at mesh vertices.  For ε = 0 this gives the exact (m, n);
# for ε > 0 it tracks the mode by continuity, with the caveat that
# inside an eigen-space that was degenerate at ε = 0 the FEM basis is
# (up to numerical noise) a mixture — labels there are nominal.

def label_modes_mn(modes: np.ndarray,
                   basis,
                   mesh,
                   epsilon: float,
                   max_mn: int = 5,
                   mix_threshold: float = 0.5
                   ) -> list[str]:
    """Return string label for every column of `modes`.

    For a clean mode the label is `(m,n)`.  For a 50/50 mixture of
    `(m,n)` and `(n,m)` (which is what degenerate perturbation theory
    produces for the rhombus) the label becomes `(m,n)±(n,m)`, with
    `+` for the symmetric and `−` for the antisymmetric combination
    under reflection across the long diagonal.
    """
    alpha = np.pi / 2.0 - epsilon
    X, Y  = mesh.p[0], mesh.p[1]
    x_ref = X - Y / np.tan(alpha)
    y_ref = Y / np.sin(alpha)

    u_idx = basis.nodal_dofs[0, :]
    Wv    = modes[u_idx, :]

    cand = []
    for m in range(1, max_mn + 1):
        for n in range(1, max_mn + 1):
            phi = np.sin(m * np.pi * x_ref) * np.sin(n * np.pi * y_ref)
            nrm = np.linalg.norm(phi)
            if nrm > 0:
                cand.append(((m, n), phi / nrm))

    labels: list[str] = []
    for k in range(Wv.shape[1]):
        w = Wv[:, k]
        nw = np.linalg.norm(w)
        if nw == 0:
            labels.append("?"); continue
        w = w / nw

        scored = [(mn, float(phi @ w)) for mn, phi in cand]
        scored.sort(key=lambda c: abs(c[1]), reverse=True)
        (m1, n1), c1 = scored[0]
        (m2, n2), c2 = scored[1]

        if (abs(c2) / abs(c1) > mix_threshold
                and (m2, n2) == (n1, m1) and m1 != n1):
            a, b = sorted((m1, n1))            # canonical (small,large)
            sign = "+" if (c1 * c2) > 0 else "−"
            labels.append(f"({a},{b}){sign}({b},{a})")
        else:
            labels.append(f"({m1},{n1})")
    return labels



def verify_on_square(mesh_size: float = 0.08,
                     tol_required: float = 1e-4) -> None:
    omega, *_ = first_six_frequencies(0.0, mesh_size)
    pairs    = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1)]
    expected = sorted(np.pi**2 * (m * m + n * n) for m, n in pairs)

    print(f"\n  Square (ε = 0), mesh_size = {mesh_size}")
    print("  mode |    FEM        |   analytic    |  rel.err")
    print("  -----|---------------|---------------|----------")
    rel = []
    for i, (f, a) in enumerate(zip(omega, expected)):
        e = abs(f - a) / a
        rel.append(e)
        print(f"  {i+1:^4d} | {f:13.6f} | {a:13.6f} |  {e:.2e}")

    ok = max(rel) < tol_required
    print(f"  max rel.err = {max(rel):.2e}",
          "  ✓  better than 1e-4" if ok
          else f"  ✗  exceeds {tol_required:g}")


# ===========================================================
# 6.  Asymptotic comparison
# ===========================================================
# Leading-order ε-asymptotics: as ε → 0 the rhombus becomes the unit
# square, so the zeroth-order frequencies are simply π²(m² + n²).
# By the symmetry  ε → −ε  (mirror image) the linear-in-ε correction
# vanishes, so the next non-trivial term is O(ε²) and depends on the
# specific mode — replace `asymptotic_omega` with the explicit
# ε² coefficients from your perturbation calculation when ready.

DEFAULT_PAIRS = ((1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1))

def asymptotic_omega(epsilon, pairs=DEFAULT_PAIRS):
    """Return sorted list of first 6 dimensionless frequencies Ω.
    
    Uses the formulas from the attached LaTeX:
      - non‑degenerate (m==n):  Ω = 2π²n² * sqrt(1 + 3 ε²)
      - degenerate (m!=n):      Ω = sqrt( π⁴(m²+n²)² ± ε·h )
        with h = 16π² m n (m²+n²) [δ(|m-n|)/(m-n)² − δ(m+n)/(m+n)²]
    """
    res = []
    for m, n in pairs:
        if m == n:
            omega0 = 2 * np.pi**2 * m**2
            # LaTeX: Ω = 2π²n² √(1+3ε²)   (expands to 1 + 1.5 ε² + …)
            res.append(omega0 * np.sqrt(1 + 3 * epsilon**2))
        else:
            # Only process when m < n to avoid double counting
            if m > n:
                continue
            omega0_sq = np.pi**4 * (m**2 + n**2)**2
            delta_abs = 1 if (abs(m - n) % 2 == 1) else 0
            delta_sum = 1 if ((m + n) % 2 == 1) else 0
            h = (16 * np.pi**2 * m * n * (m**2 + n**2) *
                 (delta_abs / (m - n)**2 - delta_sum / (m + n)**2))
            # The two split frequencies
            omega_minus = np.sqrt(max(omega0_sq - abs(h) * epsilon, 0))
            omega_plus  = np.sqrt(max(omega0_sq + abs(h) * epsilon, 0))
            # Always put the smaller first (minus sign corresponds to lower Ω)
            res.extend([omega_minus, omega_plus])
    # The LaTeX formulas respect the ordering: small to large
    return sorted(res)[:6]


def asymptotic_table(epsilons, mesh_size: float = 0.08) -> None:
    print("\n     ε       mode     ω (FEM)         ω (asympt.)     rel.diff")
    print("  --------  ----  ---------------  ---------------  ----------")
    for eps in epsilons:
        omega, *_ = first_six_frequencies(eps, mesh_size)
        approx = asymptotic_omega(eps)
        for i, (f, a) in enumerate(zip(omega, approx)):
            print(f"  {eps:7.4f}   {i+1:^4d}  {f:14.6f}   {a:14.6f}   "
                  f"{abs(f - a)/a:.3e}")


# ===========================================================
# 7.  Visualisation
# ===========================================================

def _plot_mode_on_ax(ax, mesh, W, title: str):
    """Heat-map of a scalar W on the rhombus mesh (single Axes)."""
    # fix sign so the largest-magnitude vertex is positive
    if W[np.argmax(np.abs(W))] < 0:
        W = -W
    tri = mtri.Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    Wmax = float(np.max(np.abs(W))) or 1.0
    cf = ax.tricontourf(tri, W, levels=24, cmap="RdBu_r",
                        vmin=-Wmax, vmax=Wmax)
    ax.tricontour(tri, W, levels=12, colors="k", linewidths=0.3)
    ax.triplot(tri, color="0.75", linewidth=0.15)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    return cf


def plot_first_modes(epsilons, mesh_size: float = 0.08,
                     save_to: str | None = None,
                     ncols: int = 4):
    """One heat-map per ε showing the first mode shape."""
    n = len(epsilons)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.2 * ncols, 4.0 * nrows))
    axes = np.atleast_2d(axes).ravel()

    for ax, eps in zip(axes, epsilons):
        omega, mesh, basis, modes = first_six_frequencies(eps, mesh_size)
        labels = label_modes_mn(modes, basis, mesh, eps)
        W = modes[basis.nodal_dofs[0], 0]
        title = (rf"$\varepsilon = {eps:.4f}$" + "\n"
                 + rf"$\omega_1 = {omega[0]:.3f}$  " + labels[0])
        cf = _plot_mode_on_ax(ax, mesh, W, title)
        plt.colorbar(cf, ax=ax, shrink=0.75)
    # hide any unused axes
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


def plot_all_modes_for_epsilon(epsilon: float,
                               mesh_size: float = 0.08,
                               save_to: str | None = None):
    """For a single ε plot all six first modes as a 2 × 3 grid."""
    omega, mesh, basis, modes = first_six_frequencies(epsilon, mesh_size)
    labels = label_modes_mn(modes, basis, mesh, epsilon)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5))
    axes = axes.ravel()
    for k, ax in enumerate(axes):
        W = modes[basis.nodal_dofs[0], k]
        title = (rf"$k={k+1}$:  $\omega = {omega[k]:.3f}$" + "\n"
                 + labels[k])
        cf = _plot_mode_on_ax(ax, mesh, W, title)
        plt.colorbar(cf, ax=ax, shrink=0.75)
    fig.suptitle(rf"$\varepsilon = {epsilon:.4f}$ rad",
                 fontsize=13, y=1.00)
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


# ===========================================================
# 8.  Main
# ===========================================================

def sweep_epsilon(epsilons, mesh_size: float = 0.08) -> None:
    """Print ω₁..ω₆ for each ε with dominant (m,n) labels."""
    print("\n      ε      k    label              ω")
    print("    " + "-" * 50)
    for eps in epsilons:
        omega, mesh, basis, modes = first_six_frequencies(eps, mesh_size)
        labels = label_modes_mn(modes, basis, mesh, eps)
        for k, (w, lab) in enumerate(zip(omega, labels), 1):
            head = f"  {eps:8.4f} " if k == 1 else " " * 11
            print(f"  {head}  {k}    {lab:<17s}  {w:11.6f}")
        print()

# ===========================================================
# 9.  Asymptotic mode shapes (visualisation)
# ===========================================================

def asymptotic_mode_11(mesh: MeshTri, epsilon: float) -> np.ndarray:
    """Асимптотическая форма моды (1,1) в узлах сетки.

    Использует разложение из раздела 3.4.1:
        W ≈ W₀ + ε·W₁,
    где W₀ = sin(πξ)sin(πη),
    а W₁ — ряд по нечётным (k,l) ≥ 3.
    """
    alpha = np.pi / 2.0 - epsilon
    X, Y = mesh.p[0], mesh.p[1]
    # параметрические координаты
    x_ref = X - Y / np.tan(alpha)
    y_ref = Y / np.sin(alpha)

    W0 = np.sin(np.pi * x_ref) * np.sin(np.pi * y_ref)
    if epsilon == 0.0:
        return W0

    W1 = np.zeros_like(W0)
    # суммируем первые несколько нечётных членов (k,l ≥ 3)
    for k in range(3, 12, 2):
        for l in range(3, 12, 2):
            denom = (k**2 - 1) * (l**2 - 1) * ((k**2 + l**2)**2 - 4)
            c = -128.0 * k * l / (np.pi**2 * denom)
            W1 += c * np.sin(k * np.pi * x_ref) * np.sin(l * np.pi * y_ref)

    return W0 + epsilon * W1


def asymptotic_mode_12(mesh: MeshTri, epsilon: float,
                       branch: str = "+") -> np.ndarray:
    """Асимптотическая форма для расщеплённой пары (1,2)/(2,1).

    branch = '+'  →  W₀ = (1/√2)(φ₁ + φ₂)  (симметричная)
    branch = '-'  →  W₀ = (1/√2)(φ₁ − φ₂)  (антисимметричная)

    Вклад W₁ не учитывается, так как он O(ε) и мал по сравнению с W₀.
    """
    alpha = np.pi / 2.0 - epsilon
    X, Y = mesh.p[0], mesh.p[1]
    x_ref = X - Y / np.tan(alpha)
    y_ref = Y / np.sin(alpha)

    phi1 = np.sin(np.pi * x_ref) * np.sin(2 * np.pi * y_ref)   # (1,2)
    phi2 = np.sin(2 * np.pi * x_ref) * np.sin(np.pi * y_ref)   # (2,1)

    if branch == "+":
        return (phi1 + phi2) / np.sqrt(2)
    else:
        return (phi1 - phi2) / np.sqrt(2)


def plot_asymptotic_modes(epsilon: float,
                          mesh_size: float = 0.08,
                          save_to: str | None = None):
    """Строит и сохраняет сетку из 3 графиков: асимптотические формы
    (1,1), (1,2)+ и (1,2)− при заданном ε.
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    mesh = make_rhombus_mesh(epsilon, mesh_size)

    W11 = asymptotic_mode_11(mesh, epsilon)
    W12p = asymptotic_mode_12(mesh, epsilon, "+")
    W12m = asymptotic_mode_12(mesh, epsilon, "-")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    titles = [r"Asymptotic (1,1)", r"Asymptotic (1,2)$_+$", r"Asymptotic (1,2)$_-$"]
    modes = [W11, W12p, W12m]

    for ax, W, title in zip(axes, modes, titles):
        cf = _plot_mode_on_ax(ax, mesh, W, title)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(cf, cax=cax)

    fig.suptitle(rf"$\varepsilon = {epsilon:.4f}$ rad (asymptotic shapes)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=150, bbox_inches="tight")
    return fig

if __name__ == "__main__":
    # 1. Verification on the square
    verify_on_square(mesh_size=0.08)

    # 2. Sweep ε ∈ [0, 0.30] with step 0.05
    eps_list = [round(0.05 * k, 2) for k in range(7)]   # 0.00 … 0.30
    print("\n  >>> sweep  ε = 0 … 0.30  rad,  step = 0.05  rad")
    sweep_epsilon(eps_list, mesh_size=0.08)

    # 3. Single point ε = π/6
    eps_pi6 = float(np.pi / 6.0)
    print(f"\n  >>> single point  ε = π/6 ≈ {eps_pi6:.6f}  rad   "
          f"(α = π/2 − π/6 = π/3 = 60°)")
    omega_pi6, mesh6, basis6, modes6 = first_six_frequencies(
        eps_pi6, mesh_size=0.08)
    labels6 = label_modes_mn(modes6, basis6, mesh6, eps_pi6)
    print("    k    label              ω")
    print("   " + "-" * 40)
    for k, (w, lab) in enumerate(zip(omega_pi6, labels6), 1):
        print(f"    {k}    {lab:<17s}  {w:12.6f}")

    # 4. Asymptotic comparison
    asymptotic_table([0.0, 0.05, 0.10, 0.20, 0.30], mesh_size=0.08)

    # 5. Heat-maps:
    #    (a) first mode for every ε in the sweep + ε = π/6
    eps_for_plot = eps_list + [eps_pi6]
    plot_first_modes(eps_for_plot, mesh_size=0.08,
                     save_to="rhombus_first_mode.png", ncols=4)
    print("\n  saved: rhombus_first_mode.png")

    #    (b) all 6 modes for ε = π/6
    plot_all_modes_for_epsilon(eps_pi6, mesh_size=0.08,
                               save_to="rhombus_pi6_all_modes.png")
    print("  saved: rhombus_pi6_all_modes.png")
        # 6. Single point α = 88°  (ε = π/2 − 88° = 2° ≈ 0.0349066)
    eps_88deg = np.pi / 90.0                     # 2° в радианах
    print(f"\n  >>> single point  α = 88°  →  ε = π/90 ≈ {eps_88deg:.6f}  rad   "
          f"(α = 88°)")
    omega_88, mesh88, basis88, modes88 = first_six_frequencies(
        eps_88deg, mesh_size=0.08)
    labels88 = label_modes_mn(modes88, basis88, mesh88, eps_88deg)
    print("    k    label              ω")
    print("   " + "-" * 40)
    for k, (w, lab) in enumerate(zip(omega_88, labels88), 1):
        print(f"    {k}    {lab:<17s}  {w:12.6f}")

    # сравнение с асимптотикой
    asymptotic_table([eps_88deg], mesh_size=0.08)

    # визуализация только первой моды
    plot_first_modes([eps_88deg], mesh_size=0.08,
                     save_to="rhombus_88deg_first_mode.png", ncols=1)
    print("  saved: rhombus_88deg_first_mode.png")

    # визуализация всех шести мод
    plot_all_modes_for_epsilon(eps_88deg, mesh_size=0.08,
                               save_to="rhombus_88deg_all_modes.png")
    print("  saved: rhombus_88deg_all_modes.png")
    
        # Дополнительно: асимптотические формы при нескольких ε
    for eps_val in [0.05, 0.15, eps_pi6]:          # ε = 0.05, 0.15, π/6
        plot_asymptotic_modes(
            eps_val, mesh_size=0.08,
            save_to=f"asymptotic_shapes_eps{eps_val:.4f}.png"
        )
        print(f"  saved: asymptotic_shapes_eps{eps_val:.4f}.png")
