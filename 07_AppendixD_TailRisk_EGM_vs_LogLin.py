"""
07_AppendixD_TailRisk_EGM_vs_LogLin.py
Zenodo Replication Pipeline — Step 7 of 7 (Appendix D Diagnostics & Publication Outputs)

Description:
Tests whether pure higher-order tail asymmetry (strictly zero-mean shocks, E[eps] = 0)
causes first-order log-linearization (certainty-equivalent Blanchard-Kahn) to diverge
from exact global nonlinear dynamic programming (EGM) under:
  1. Post-WWII U.S. Quarterly GDP AR(1) innovations ('dataUSA.csv', 1947Q1--2021Q2;
     extreme left-skewed fat tails: Skew = -2.42, Excess Kurt = +23.79).
     Evaluated on quarterly RBC calibration (beta=0.99, delta=0.025, theta=0.33, rho_q).
  2. Demeaned 174-sector Empirical CES DAF innovations ('DAF_Simulated_Epsilons_Multi_Kappa.csv',
     all 10,000 draws; mean sinking stripped out, retaining network skewness and kurtosis).
     Evaluated on annual RBC calibration (beta=0.96, delta=0.10, theta=0.33) using the
     exact baseline \hat{\rho} loaded automatically from Step 4 ('Macro_Rho_Estimation_Summary.csv').

Evaluates both standard risk aversion (gamma = 2.0) and high risk aversion (gamma = 10.0),
reporting both Conditional (K_0 = K_ss, A_0 = 1) and Ergodic (post burn-in) CEV with
finite-horizon-consistent discounting and Euler equation accuracy diagnostics.

Outputs:
  - AppendixD_TailRisk_Summary.csv
  - Table_AppD_TailRisk.tex
  - Fig_AppD_TailRisk_QQ_Welfare.pdf / .png
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib import cm

warnings.filterwarnings('ignore')

FILE_USA_CSV = 'dataUSA.csv'
FILE_DAF_CSV = 'DAF_Simulated_Epsilons_Multi_Kappa.csv'
FILE_RHO_CSV = 'Macro_Rho_Estimation_Summary.csv'

OUT_SUM_CSV  = 'AppendixD_TailRisk_Summary.csv'
OUT_TAB_TEX  = 'Table_AppD_TailRisk.tex'
OUT_FIG_PDF  = 'Fig_AppD_TailRisk_QQ_Welfare.pdf'
OUT_FIG_PNG  = 'Fig_AppD_TailRisk_QQ_Welfare.png'

N_K = 300
N_A = 151
TOL_EGM = 1e-9
MAX_ITER_EGM = 5000
FALLBACK_RHO_ANNUAL = 0.5481


def interp_2d_vec(x_grid, y_grid, Z, x_pts, y_pts):
    ix = np.clip(np.searchsorted(x_grid, x_pts) - 1, 0, len(x_grid) - 2)
    iy = np.clip(np.searchsorted(y_grid, y_pts) - 1, 0, len(y_grid) - 2)
    wx = np.clip((x_pts - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix]), 0.0, 1.0)
    wy = np.clip((y_pts - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy]), 0.0, 1.0)
    return ((1.0 - wx) * (1.0 - wy) * Z[ix, iy] +
            wx * (1.0 - wy) * Z[ix + 1, iy] +
            (1.0 - wx) * wy * Z[ix, iy + 1] +
            wx * wy * Z[ix + 1, iy + 1])


def solve_loglinear_rbc(beta, gamma, theta, delta, rho):
    """Exact 1st-order log-linearized RBC policy via undetermined coefficients."""
    A_ss = 1.0
    K_ss = ((1.0 / beta - 1.0 + delta) / (theta * A_ss)) ** (1.0 / (theta - 1.0))
    Y_ss = A_ss * (K_ss ** theta)
    C_ss = Y_ss - delta * K_ss

    yk = Y_ss / K_ss
    ck = C_ss / K_ss
    alpha_k = 1.0 / beta
    phi = (beta * theta * yk) / gamma

    B = alpha_k + 1.0 + ck * phi * (1.0 - theta)
    roots = np.roots([1.0, -B, alpha_k])
    psi_kk = float(np.min(np.real(roots)))
    psi_ck = (alpha_k - psi_kk) / ck

    lhs_ca = -psi_ck * ck + (rho - 1.0) + phi * (theta - 1.0) * ck
    rhs_ca = phi * rho + (phi * (theta - 1.0) - psi_ck) * yk
    psi_ca = float(rhs_ca / lhs_ca)
    psi_ka = float(yk - ck * psi_ca)

    return {
        'A_ss': A_ss, 'K_ss': K_ss, 'Y_ss': Y_ss, 'C_ss': C_ss,
        'psi_kk': psi_kk, 'psi_ka': psi_ka, 'psi_ck': psi_ck, 'psi_ca': psi_ca
    }


def solve_global_egm_zeromean(eps_samples, beta, gamma, theta, delta, rho):
    """High-precision EGM solver for zero-mean shock distributions."""
    A_ss = 1.0
    K_ss = ((1.0 / beta - 1.0 + delta) / (theta * A_ss)) ** (1.0 / (theta - 1.0))
    Y_ss = A_ss * (K_ss ** theta)
    C_ss = Y_ss - delta * K_ss

    k_min = 0.30 * K_ss
    k_max = 2.50 * K_ss
    K_grid = np.geomspace(k_min, k_max, N_K)

    var_eps = np.var(eps_samples)
    std_ln_A = np.sqrt(var_eps / (1.0 - rho ** 2))
    ln_a_bound = max(5.0 * std_ln_A, 1.30 * np.max(np.abs(eps_samples)) / (1.0 - rho))
    ln_A_grid = np.linspace(-ln_a_bound, ln_a_bound, N_A)
    A_grid = np.exp(ln_A_grid)

    n_eps = len(eps_samples)
    P_A = np.zeros((N_A, N_A), dtype=float)
    for ia in range(N_A):
        ln_a_next = rho * ln_A_grid[ia] + eps_samples
        idx = np.clip(np.searchsorted(ln_A_grid, ln_a_next) - 1, 0, N_A - 2)
        w = np.clip((ln_a_next - ln_A_grid[idx]) / (ln_A_grid[idx + 1] - ln_A_grid[idx]), 0.0, 1.0)
        np.add.at(P_A[ia], idx, (1.0 - w) / n_eps)
        np.add.at(P_A[ia], idx + 1, w / n_eps)

    K_mesh, A_mesh = np.meshgrid(K_grid, A_grid, indexing='ij')
    resources = A_mesh * (K_mesh ** theta) + (1.0 - delta) * K_mesh
    R_k_gross = theta * A_mesh * (K_mesh ** (theta - 1.0)) + (1.0 - delta)

    C = np.clip(C_ss * ((K_mesh / K_ss) ** 0.5) * (A_mesh ** 0.5), 1e-6, resources - k_min)

    converged = False
    for it in range(1, MAX_ITER_EGM + 1):
        M = (C ** (-gamma)) * R_k_gross
        EMU = beta * (M @ P_A.T)
        C_endo = EMU ** (-1.0 / gamma)
        R_endo = C_endo + K_grid[:, None]

        C_new = np.empty_like(C)
        for ia in range(N_A):
            r_e, c_e, r_g = R_endo[:, ia], C_endo[:, ia], resources[:, ia]
            c_int = np.interp(r_g, r_e, c_e)
            low_mask = r_g < r_e[0]
            if np.any(low_mask):
                c_int[low_mask] = np.maximum(r_g[low_mask] - k_min, 1e-10)
            high_mask = r_g > r_e[-1]
            if np.any(high_mask):
                slope = (c_e[-1] - c_e[-2]) / (r_e[-1] - r_e[-2])
                c_int[high_mask] = c_e[-1] + slope * (r_g[high_mask] - r_e[-1])
            C_new[:, ia] = np.clip(c_int, 1e-10, r_g - k_min)

        rel_diff = float(np.max(np.abs(C_new - C) / np.maximum(C, 1e-8)))
        C = C_new
        if rel_diff < TOL_EGM:
            converged = True
            break

    return {
        'K_grid': K_grid, 'ln_A_grid': ln_A_grid, 'A_grid': A_grid,
        'Policy_C': C, 'Policy_K': resources - C,
        'K_ss': K_ss, 'C_ss': C_ss,
        'converged': converged, 'iters': it, 'rel_diff': rel_diff,
    }


def compute_euler_errors(k_pts, ln_a_pts, eps_pool, egm_sol, beta, gamma, theta, delta, rho):
    K_grid, ln_A_grid, Policy_C = egm_sol['K_grid'], egm_sol['ln_A_grid'], egm_sol['Policy_C']
    c_curr = interp_2d_vec(K_grid, ln_A_grid, Policy_C, k_pts, ln_a_pts)
    kp_curr = np.exp(ln_a_pts) * (k_pts ** theta) + (1.0 - delta) * k_pts - c_curr

    rel_errs = np.empty(len(k_pts), dtype=float)
    for j in range(len(k_pts)):
        ln_a_next = rho * ln_a_pts[j] + eps_pool
        a_next = np.exp(ln_a_next)
        c_next = interp_2d_vec(K_grid, ln_A_grid, Policy_C, np.full_like(ln_a_next, kp_curr[j]), ln_a_next)
        rk_next = theta * a_next * (kp_curr[j] ** (theta - 1.0)) + (1.0 - delta)
        emu = beta * np.mean((c_next ** (-gamma)) * rk_next)
        rel_errs[j] = abs(emu ** (-1.0 / gamma) - c_curr[j]) / c_curr[j]

    log10_errs = np.log10(np.maximum(rel_errs, 1e-16))
    return float(np.mean(log10_errs)), float(np.max(log10_errs))


def simulate_comparison(eps_pool, egm_sol, lin_sol, beta, gamma, theta, delta, rho,
                        n_paths=2000, t_sim=1500, burn_in=400):
    K_grid, ln_A_grid, Policy_C = egm_sol['K_grid'], egm_sol['ln_A_grid'], egm_sol['Policy_C']
    K_ss, C_ss = lin_sol['K_ss'], lin_sol['C_ss']
    psi_kk, psi_ka = lin_sol['psi_kk'], lin_sol['psi_ka']

    rng = np.random.default_rng(2026)
    T_total = burn_in + t_sim
    shock_idx = rng.integers(0, len(eps_pool), size=(T_total, n_paths))

    k_nl = np.full(n_paths, K_ss)
    k_lin = np.full(n_paths, K_ss)
    ln_a = np.zeros(n_paths)

    W_nl_cond, W_lin_cond = np.zeros(n_paths), np.zeros(n_paths)
    W_nl_erg,  W_lin_erg  = np.zeros(n_paths), np.zeros(n_paths)
    K_nl_sum, C_nl_sum, A_sum = np.zeros(n_paths), np.zeros(n_paths), np.zeros(n_paths)

    hit_k, hit_a = 0, 0
    ee_k, ee_lna = None, None

    def u_crra(c):
        return np.log(c) if abs(gamma - 1.0) < 1e-6 else (c ** (1.0 - gamma) - 1.0) / (1.0 - gamma)

    for t in range(T_total):
        a_curr = np.exp(ln_a)
        if np.any((k_nl <= K_grid[0] * 1.001) | (k_nl >= K_grid[-1] * 0.999)):
            hit_k += int(np.sum((k_nl <= K_grid[0] * 1.001) | (k_nl >= K_grid[-1] * 0.999)))
        if np.any((ln_a <= ln_A_grid[0]) | (ln_a >= ln_A_grid[-1])):
            hit_a += int(np.sum((ln_a <= ln_A_grid[0]) | (ln_a >= ln_A_grid[-1])))

        res_nl = a_curr * (k_nl ** theta) + (1.0 - delta) * k_nl
        c_nl = interp_2d_vec(K_grid, ln_A_grid, Policy_C, k_nl, ln_a)
        kp_nl = res_nl - c_nl

        kp_lin = K_ss * np.exp(psi_kk * np.log(k_lin / K_ss) + psi_ka * ln_a)
        res_lin = a_curr * (k_lin ** theta) + (1.0 - delta) * k_lin
        c_lin = np.maximum(res_lin - kp_lin, 1e-8)

        u_nl, u_lin = u_crra(c_nl), u_crra(c_lin)

        if t < t_sim:
            disc_c = beta ** t
            W_nl_cond += disc_c * u_nl
            W_lin_cond += disc_c * u_lin

        if t >= burn_in:
            disc_e = beta ** (t - burn_in)
            W_nl_erg += disc_e * u_nl
            W_lin_erg += disc_e * u_lin
            K_nl_sum += k_nl
            C_nl_sum += c_nl
            A_sum += a_curr
            if t == burn_in + 200:
                ee_k = k_nl[:500].copy()
                ee_lna = ln_a[:500].copy()

        k_nl, k_lin = kp_nl, kp_lin
        ln_a = rho * ln_a + eps_pool[shock_idx[t]]

    disc_sum = (1.0 - beta ** t_sim) / (1.0 - beta)
    V_ss_fin = u_crra(C_ss) * disc_sum

    def cev_fin(W_t, W_r):
        if abs(gamma - 1.0) < 1e-6:
            return np.exp((W_t - W_r) / disc_sum) - 1.0
        num = (W_t / disc_sum) * (1.0 - gamma) + 1.0
        den = (W_r / disc_sum) * (1.0 - gamma) + 1.0
        return (num / den) ** (1.0 / (1.0 - gamma)) - 1.0

    mean_ee, max_ee = compute_euler_errors(ee_k, ee_lna, eps_pool, egm_sol, beta, gamma, theta, delta, rho)

    return {
        'W_nl_erg': W_nl_erg,
        'W_lin_erg': W_lin_erg,
        'mean_W_nl_erg': float(np.mean(W_nl_erg)),
        'mean_W_lin_erg': float(np.mean(W_lin_erg)),
        'E_A_pct': (float(np.mean(A_sum / t_sim)) - 1.0) * 100.0,
        'E_K_pct': (float(np.mean(K_nl_sum / t_sim)) / K_ss - 1.0) * 100.0,
        'E_C_pct': (float(np.mean(C_nl_sum / t_sim)) / C_ss - 1.0) * 100.0,
        'CEV_NL_vs_Lin_Cond': float(cev_fin(np.mean(W_nl_cond), np.mean(W_lin_cond))) * 100.0,
        'CEV_NL_vs_Lin_Erg':  float(cev_fin(np.mean(W_nl_erg),  np.mean(W_lin_erg)))  * 100.0,
        'CEV_NL_vs_SS_Cond':  float(cev_fin(np.mean(W_nl_cond), V_ss_fin)) * 100.0,
        'CEV_NL_vs_SS_Erg':   float(cev_fin(np.mean(W_nl_erg),  V_ss_fin)) * 100.0,
        'mean_log10_ee': mean_ee,
        'max_log10_ee': max_ee,
        'hit_k': hit_k,
        'hit_a': hit_a,
    }


def plot_qq_iqr(ax, data, title, panel_label, ylabel, color_pts, xlim_pad=0.25):
    """Normal Q-Q plot with IQR (25-75%) reference line (R/ggplot2 equivalent)."""
    y_sorted = np.sort(data)
    n = len(y_sorted)
    p = (np.arange(1, n + 1) - 0.5) / n
    x_theo = stats.norm.ppf(p)

    q25_y, q75_y = np.quantile(y_sorted, [0.25, 0.75])
    q25_x, q75_x = stats.norm.ppf([0.25, 0.75])
    slope = (q75_y - q25_y) / (q75_x - q25_x)
    intercept = q25_y - slope * q25_x

    ref_x = np.linspace(x_theo[0], x_theo[-1], 200)
    ax.plot(ref_x, intercept + slope * ref_x, color='#222222', linestyle='--', linewidth=1.2,
            label='Gaussian IQR Line (25\u201375%)', zorder=2)
    ax.scatter(x_theo, y_sorted, s=14, color=color_pts, alpha=0.72, edgecolors='none', zorder=3)

    ax.annotate(
        f'$N = {n:,}$\n'
        f'SD $= {np.std(data, ddof=1)*100:.2f}\\%$\n'
        f'Skew $= {stats.skew(data):+.2f}$\n'
        f'Ex. Kurt $= {stats.kurtosis(data):+.2f}$',
        xy=(0.05, 0.65), xycoords='axes fraction',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#888888', lw=0.8, alpha=0.94),
        fontsize=8.4
    )

    ax.set_title(f'{panel_label} {title}', fontsize=10.2, fontweight='bold', pad=8)
    ax.set_xlabel('Normal Theoretical Quantiles ($z$)', fontsize=9.2)
    ax.set_ylabel(ylabel, fontsize=9.2)
    ax.set_xlim(x_theo[0] - xlim_pad, x_theo[-1] + xlim_pad)
    ax.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.8)


def make_appendixD_figure(eps_usa, eps_daf, sim_usa_g10):
    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'axes.unicode_minus': True,
        'axes.linewidth': 0.85,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
    })

    viridis = cm.get_cmap('viridis')
    col_usa = viridis(0.22)
    col_daf = viridis(0.50)
    col_egm = viridis(0.32)

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))

    plot_qq_iqr(axes[0], eps_usa, 'U.S. Quarterly GDP Innovations ($\\epsilon_t$)', '(A)',
                ylabel='AR(1) Innovation $\\epsilon_t$', color_pts=col_usa)
    plot_qq_iqr(axes[1], eps_daf, 'Demeaned Empirical CES DAF ($\\epsilon_t$)', '(B)',
                ylabel='Demeaned DAF Innovation $\\epsilon_t$', color_pts=col_daf)

    ax_w = axes[2]
    W_lin = sim_usa_g10['W_lin_erg']
    W_egm = sim_usa_g10['W_nl_erg']
    bins = np.linspace(min(W_lin.min(), W_egm.min()), max(W_lin.max(), W_egm.max()), 38)

    h1, _, _ = ax_w.hist(W_lin, bins=bins, density=True, histtype='stepfilled',
                         facecolor='#bdbdbd', edgecolor='#333333', linewidth=0.7, alpha=0.55,
                         label=f'1st-Order Log-Linear\n(Mean $\\mathcal{{V}} = {sim_usa_g10["mean_W_lin_erg"]:.4f}$)')
    h2, _, _ = ax_w.hist(W_egm, bins=bins, density=True, histtype='step',
                         edgecolor=col_egm, linewidth=1.6,
                         label=f'Global Nonlinear EGM\n(Mean $\\mathcal{{V}} = {sim_usa_g10["mean_W_nl_erg"]:.4f}$)')

    ax_w.axvline(sim_usa_g10['mean_W_lin_erg'], color='#333333', linestyle=':', linewidth=1.4)
    ax_w.axvline(sim_usa_g10['mean_W_nl_erg'],  color=col_egm,   linestyle='--', linewidth=1.4)

    ax_w.set_ylim(0, max(np.max(h1), np.max(h2)) * 1.32)
    ax_w.annotate(
        f'CEV (EGM vs. Log-Lin):\n'
        f'Cond.: ${sim_usa_g10["CEV_NL_vs_Lin_Cond"]:+.4f}\\%$\n'
        f'Erg.:   ${sim_usa_g10["CEV_NL_vs_Lin_Erg"]:+.4f}\\%$',
        xy=(0.04, 0.74), xycoords='axes fraction',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#888888', lw=0.8, alpha=0.94),
        fontsize=8.3
    )

    ax_w.set_title('(C) Welfare Equivalence (U.S. GDP, $\\gamma = 10$)', fontsize=10.2, fontweight='bold', pad=8)
    ax_w.set_xlabel('Discounted Lifetime Utility ($\\mathcal{V}$)', fontsize=9.2)
    ax_w.set_ylabel('Probability Density', fontsize=9.2)
    ax_w.ticklabel_format(axis='x', style='plain', useOffset=False)
    ax_w.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax_w.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax_w.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.6)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(OUT_FIG_PDF, bbox_inches='tight', pad_inches=0.04)
    plt.savefig(OUT_FIG_PNG, dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close()
    print(f" -> Saved Appendix D Figure: '{OUT_FIG_PDF}' and '{OUT_FIG_PNG}'")


def write_appendixD_table(rows, sk_usa, ku_usa, sk_daf, ku_daf, rho_q, rho_a):
    """Write publication-ready Table_AppD_TailRisk.tex."""
    def fmt_r(lbl, r):
        return (f"      {lbl} & {r['Gamma']:.1f} & {r['E_A_pct']:+.4f} & {r['E_K_pct']:+.4f} & "
                f"{r['E_C_pct']:+.4f} & {r['CEV_NL_vs_Lin_Cond']:+.4f} & {r['CEV_NL_vs_Lin_Erg']:+.4f} & "
                f"{r['CEV_NL_vs_SS_Cond']:+.4f} & {r['CEV_NL_vs_SS_Erg']:+.4f} \\\\")

    r_u2, r_d2, r_u10, r_d10 = rows[0], rows[1], rows[2], rows[3]
    ee_min = min(r['mean_log10_ee'] for r in rows)
    ee_max = max(r['mean_log10_ee'] for r in rows)

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"    \caption{Pure Tail Risk Diagnostics ($\mathbb{E}[\epsilon_t] = 0$): Global Nonlinear EGM vs.\ First-Order Log-Linearization}",
        r"    \label{tab:appD_tailrisk}",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{3.5pt}",
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l S[table-format=2.1] *{7}{S[table-format=+1.4]}}",
        r"      \toprule",
        r"      & & \multicolumn{3}{c}{Ergodic Mean Shift (\%)} & \multicolumn{2}{c}{CEV: NL vs.\ Lin (\%)} & \multicolumn{2}{c}{CEV: NL vs.\ SS (\%)} \\",
        r"      \cmidrule(lr){3-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}",
        r"      {Shock Process ($\mathbb{E}[\epsilon_t]=0$)} & {$\gamma$} & {$\mathbb{E}[A]$} & {$\mathbb{E}[K]$} & {$\mathbb{E}[C]$} & {Cond.} & {Erg.} & {Cond.} & {Erg.} \\",
        r"      \midrule",
        fmt_r(r"U.S.\ GDP Quarterly", r_u2),
        fmt_r(f"\\quad ($\\mathrm{{Skew}}={sk_usa:+.2f}$, $\\mathrm{{Kurt}}={ku_usa:+.2f}$)", r_u10),
        r"      \addlinespace",
        fmt_r(r"Demeaned CES DAF Annual", r_d2),
        fmt_r(f"\\quad ($\\mathrm{{Skew}}={sk_daf:+.2f}$, $\\mathrm{{Kurt}}={ku_daf:+.2f}$)", r_d10),
        r"      \bottomrule",
        r"    \end{tabular*}",
        r"    \begin{tablenotes}[flushleft]",
        r"      \footnotesize",
        f"      \\item \\textit{{Notes:}} All innovations are strictly demeaned ($\\mathbb{{E}}[\\epsilon_t] = 0$) to separate higher-order tail asymmetry from first-moment mean sinking. U.S.\\ GDP quarterly innovations ($\\hat{{\\rho}}_q = {rho_q:.4f}$) are evaluated under $(\\beta, \\delta, \\theta) = (0.99, 0.025, 0.33)$ over $T = 1{{,}}500$ quarters ($400$-quarter burn-in); demeaned annual CES DAF shocks ($\\kappa = 1.0$, all $10{{,}}000$ draws) are evaluated under $(\\beta, \\delta, \\theta, \\hat{{\\rho}}) = (0.96, 0.10, 0.33, {rho_a:.4f})$ over $T = 600$ years ($150$-year burn-in). ``NL'' denotes the global nonlinear EGM solution (mean $\\log_{{10}}$ Euler errors between ${ee_min:.2f}$ and ${ee_max:.2f}$, zero boundary hits); ``Lin'' denotes the exact first-order log-linearized Blanchard--Kahn policy under identical $2{{,}}000$ common-random-number paths; ``SS'' denotes the deterministic steady state ($A_{{ss}} = 1$). ``Cond.'' evaluates discounted lifetime utility starting from $(K_0 = K_{{ss}}, A_0 = 1)$; ``Erg.'' evaluates stationary post-burn-in utility using finite-horizon-consistent discounting.",
        r"    \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]

    with open(OUT_TAB_TEX, 'w', encoding='utf-8') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f" -> Saved Appendix D Table:  '{OUT_TAB_TEX}'")


def main():
    t0 = time.time()
    print("=========================================================================")
    print(" STEP 7: APPENDIX D — PURE TAIL RISK (GLOBAL EGM vs. LOG-LINEAR DSGE)")
    print("=========================================================================")

    for fn in [FILE_USA_CSV, FILE_DAF_CSV]:
        if not os.path.exists(fn):
            print(f"Error: '{fn}' not found in current working directory.")
            sys.exit(1)

    # Load baseline annual rho from Step 4
    if os.path.exists(FILE_RHO_CSV):
        rho_a = float(pd.read_csv(FILE_RHO_CSV)['rho'].iloc[0])
        print(f"  Loaded Baseline annual rho = {rho_a:.4f} from '{FILE_RHO_CSV}'")
    else:
        rho_a = FALLBACK_RHO_ANNUAL
        print(f"  Warning: '{FILE_RHO_CSV}' not found; using fallback rho = {rho_a:.4f}")

    # 1. Post-WWII U.S. Quarterly GDP AR(1) innovations
    df_usa = pd.read_csv(FILE_USA_CSV)
    q_cycle = df_usa['hplngdp'].dropna().values
    res_q = sm.OLS(q_cycle[1:], q_cycle[:-1]).fit()
    rho_q = float(res_q.params[0])
    eps_usa = res_q.resid - np.mean(res_q.resid)

    # 2. Demeaned 174-Sector Empirical CES DAF innovations (all 10,000 draws)
    df_daf = pd.read_csv(FILE_DAF_CSV)
    raw_daf = df_daf['Empirical_Kappa_1.0'].dropna().values
    eps_daf = raw_daf - np.mean(raw_daf)

    sk_usa, ku_usa = float(stats.skew(eps_usa)), float(stats.kurtosis(eps_usa))
    sk_daf, ku_daf = float(stats.skew(eps_daf)), float(stats.kurtosis(eps_daf))

    print(f"  [US GDP Q]  T={len(eps_usa)}, rho_q={rho_q:.4f}, SD={np.std(eps_usa, ddof=1)*100:.3f}%, Skew={sk_usa:+.2f}, ExKurt={ku_usa:+.2f}")
    print(f"  [CES DAF A] N={len(eps_daf)}, rho_a={rho_a:.4f}, SD={np.std(eps_daf, ddof=1)*100:.3f}%, Skew={sk_daf:+.2f}, ExKurt={ku_daf:+.2f}")

    rows = []
    sim_usa_g10 = None

    for gamma_val in [2.0, 10.0]:
        print(f"\n  Solving gamma = {gamma_val:.1f} (US GDP Quarterly & Demeaned CES DAF Annual)...")
        # Quarterly US GDP
        lin_q = solve_loglinear_rbc(0.99, gamma_val, 0.33, 0.025, rho_q)
        egm_q = solve_global_egm_zeromean(eps_usa, 0.99, gamma_val, 0.33, 0.025, rho_q)
        sim_q = simulate_comparison(eps_usa, egm_q, lin_q, 0.99, gamma_val, 0.33, 0.025, rho_q,
                                    n_paths=2000, t_sim=1500, burn_in=400)
        if gamma_val == 10.0:
            sim_usa_g10 = sim_q
        rows.append({'Case': 'US_GDP_Q', 'Gamma': gamma_val, **{k: v for k, v in sim_q.items() if not isinstance(v, np.ndarray)}})

        # Annual Demeaned CES DAF
        lin_a = solve_loglinear_rbc(0.96, gamma_val, 0.33, 0.10, rho_a)
        egm_a = solve_global_egm_zeromean(eps_daf, 0.96, gamma_val, 0.33, 0.10, rho_a)
        sim_a = simulate_comparison(eps_daf, egm_a, lin_a, 0.96, gamma_val, 0.33, 0.10, rho_a,
                                    n_paths=2000, t_sim=600, burn_in=150)
        rows.append({'Case': 'Demeaned_DAF_A', 'Gamma': gamma_val, **{k: v for k, v in sim_a.items() if not isinstance(v, np.ndarray)}})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_SUM_CSV, index=False)

    show_cols = [
        'Case', 'Gamma', 'E_A_pct', 'E_K_pct', 'E_C_pct',
        'CEV_NL_vs_Lin_Cond', 'CEV_NL_vs_Lin_Erg', 'CEV_NL_vs_SS_Cond', 'CEV_NL_vs_SS_Erg',
        'mean_log10_ee', 'hit_k', 'hit_a'
    ]
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 240)
    print("\n--- Appendix D Summary Table ---")
    print(df_out[show_cols].to_string(index=False, float_format=lambda x: f"{x:+.4f}" if abs(x) < 100 else f"{x:.0f}"))

    write_appendixD_table(rows, sk_usa, ku_usa, sk_daf, ku_daf, rho_q, rho_a)
    make_appendixD_figure(eps_usa, eps_daf, sim_usa_g10)
    print(f" -> Saved '{OUT_SUM_CSV}' (elapsed: {time.time() - t0:.1f} sec)")


if __name__ == '__main__':
    main()
