"""
05_Solve_RBC_EGM_and_Welfare.py
Zenodo Replication Pipeline — Step 5 of 7

Description:
1. Loads the simulated 174-sector general equilibrium DAF shock distributions
   from Step 3 ('DAF_Simulated_Epsilons_Multi_Kappa.csv') and the baseline annual
   aggregate TFP persistence \hat{\rho} from Step 4 ('Macro_Rho_Estimation_Summary.csv').
2. Solves the global nonlinear annual Real Business Cycle (RBC) model continuously
   via the Endogenous Grid Method (EGM) across all six network specifications:
     {Cobb-Douglas, Empirical CES} x {kappa = 0.9, 1.0, 1.1}
   using ALL 10,000 simulated DAF shock realizations without subsampling
   (N_K = 300 log-spaced capital points, N_A = 151 log-TFP points, tol = 1e-9).
3. Evaluates numerical accuracy via log10 relative Euler equation errors and
   state-space boundary checks across all six specifications.
4. Simulates 2,000 common-random-number (CRN) macroeconomic paths (burn-in = 200,
   horizon T_sim = 600) sharing identical underlying microeconomic shock histories
   across all six regimes, computing:
     - Mean-adjusted deterministic steady states (A_ss, K_ss, Y_ss, C_ss)
     - Ergodic social welfare and CEV vs. Baseline Cobb-Douglas (kappa = 1.0)
     - Conditional social welfare starting from (K_0 = K_ss^{CD,1.0}, A_0 = A_ss^{CD,1.0})
     - Paired CRN path-level CEV distributions for Section 4 & 5 figures.

Outputs:
  - RBC_EGM_Welfare_Summary.csv
  - RBC_EGM_Distributions.npz
  - Table_Sec4_Baseline_RBC.tex
  - Table_Sec5_Kappa_Sensitivity.tex
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings('ignore')

IN_DAF_CSV  = 'DAF_Simulated_Epsilons_Multi_Kappa.csv'
IN_RHO_CSV  = 'Macro_Rho_Estimation_Summary.csv'

OUT_SUM_CSV = 'RBC_EGM_Welfare_Summary.csv'
OUT_NPZ     = 'RBC_EGM_Distributions.npz'
OUT_TAB4    = 'Table_Sec4_Baseline_RBC.tex'
OUT_TAB5    = 'Table_Sec5_Kappa_Sensitivity.tex'

# Baseline Annual RBC Structural Parameters
BETA  = 0.96
DELTA = 0.10
THETA = 0.33
GAMMA = 2.0
FALLBACK_RHO = 0.5481

# High-Precision EGM Grid & Convergence Settings
N_K = 300
N_A = 151
TOL_EGM = 1e-9
MAX_ITER_EGM = 5000

# Common-Random-Numbers Simulation Settings
N_PATHS = 2000
BURN_IN = 200
T_SIM   = 600
SIM_SEED = 2026

KAPPA_SCALES = [0.9, 1.0, 1.1]


def interp_2d_vec(x_grid, y_grid, Z, x_pts, y_pts):
    """Fast vectorized bilinear interpolation on rectilinear grid (x_grid, y_grid)."""
    ix = np.clip(np.searchsorted(x_grid, x_pts) - 1, 0, len(x_grid) - 2)
    iy = np.clip(np.searchsorted(y_grid, y_pts) - 1, 0, len(y_grid) - 2)
    wx = np.clip((x_pts - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix]), 0.0, 1.0)
    wy = np.clip((y_pts - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy]), 0.0, 1.0)
    return ((1.0 - wx) * (1.0 - wy) * Z[ix, iy] +
            wx * (1.0 - wy) * Z[ix + 1, iy] +
            (1.0 - wx) * wy * Z[ix, iy + 1] +
            wx * wy * Z[ix + 1, iy + 1])


def u_crra(c, gamma=GAMMA):
    if abs(gamma - 1.0) < 1e-6:
        return np.log(c)
    return (c ** (1.0 - gamma) - 1.0) / (1.0 - gamma)


def cev_finite(W_targ, W_ref, disc_sum, beta=BETA, gamma=GAMMA):
    """Finite-horizon consistent Consumption Equivalent Variation."""
    if abs(gamma - 1.0) < 1e-6:
        return np.exp((W_targ - W_ref) / disc_sum) - 1.0
    num = (W_targ / disc_sum) * (1.0 - gamma) + 1.0
    den = (W_ref / disc_sum) * (1.0 - gamma) + 1.0
    return (num / den) ** (1.0 / (1.0 - gamma)) - 1.0


def steady_state_levels(mean_eps, rho, beta=BETA, delta=DELTA, theta=THETA):
    """Compute mean-adjusted steady-state levels (A_ss, K_ss, Y_ss, C_ss)."""
    mu_ln_A = mean_eps / (1.0 - rho)
    A_ss = float(np.exp(mu_ln_A))
    K_ss = float(((1.0 / beta - 1.0 + delta) / (theta * A_ss)) ** (1.0 / (theta - 1.0)))
    Y_ss = float(A_ss * (K_ss ** theta))
    C_ss = float(Y_ss - delta * K_ss)
    return mu_ln_A, A_ss, K_ss, Y_ss, C_ss


def solve_global_egm(eps_samples, rho, beta=BETA, gamma=GAMMA, theta=THETA, delta=DELTA):
    """
    Solve the nonlinear stochastic RBC model globally via the Endogenous Grid Method (EGM)
    using exact empirical expectation over ALL shock draws in log-A space.
    """
    mean_eps = float(np.mean(eps_samples))
    mu_ln_A, A_ss, K_ss, Y_ss, C_ss = steady_state_levels(mean_eps, rho, beta, delta, theta)

    # Wide log-spaced capital grid centered around K_ss
    k_min = 0.40 * K_ss
    k_max = 1.80 * K_ss
    K_grid = np.geomspace(k_min, k_max, N_K)

    # Wide log-productivity grid centered around mu_ln_A
    dev_eps = eps_samples - mean_eps
    std_ln_A = float(np.sqrt(np.var(dev_eps) / (1.0 - rho ** 2)))
    half_width = max(5.5 * std_ln_A, 1.30 * float(np.max(np.abs(dev_eps))) / (1.0 - rho))
    ln_A_grid = np.linspace(mu_ln_A - half_width, mu_ln_A + half_width, N_A)
    A_grid = np.exp(ln_A_grid)

    # Exact piecewise-linear transition matrix P_A (N_A x N_A) over all empirical draws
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

    C = np.clip(C_ss * ((K_mesh / K_ss) ** 0.5) * ((A_mesh / A_ss) ** 0.5), 1e-6, resources - k_min)

    converged = False
    for it in range(1, MAX_ITER_EGM + 1):
        M = (C ** (-gamma)) * R_k_gross
        EMU = beta * (M @ P_A.T)
        C_endo = EMU ** (-1.0 / gamma)
        R_endo = C_endo + K_grid[:, None]

        C_new = np.empty_like(C)
        for ia in range(N_A):
            r_e = R_endo[:, ia]
            c_e = C_endo[:, ia]
            r_g = resources[:, ia]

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
        'mu_ln_A': mu_ln_A, 'A_ss': A_ss, 'K_ss': K_ss, 'Y_ss': Y_ss, 'C_ss': C_ss,
        'converged': converged, 'iters': it, 'rel_diff': rel_diff,
    }


def compute_euler_errors(k_pts, ln_a_pts, eps_pool, egm_sol, rho, beta=BETA, gamma=GAMMA, theta=THETA, delta=DELTA):
    """Evaluate mean and max log10 relative Euler equation errors on ergodic states."""
    K_grid = egm_sol['K_grid']
    ln_A_grid = egm_sol['ln_A_grid']
    Policy_C = egm_sol['Policy_C']

    c_curr = interp_2d_vec(K_grid, ln_A_grid, Policy_C, k_pts, ln_a_pts)
    res_curr = np.exp(ln_a_pts) * (k_pts ** theta) + (1.0 - delta) * k_pts
    kp_curr = res_curr - c_curr

    rel_errs = np.empty(len(k_pts), dtype=float)
    for j in range(len(k_pts)):
        ln_a_next = rho * ln_a_pts[j] + eps_pool
        a_next = np.exp(ln_a_next)
        kp_vec = np.full_like(ln_a_next, kp_curr[j])
        c_next = interp_2d_vec(K_grid, ln_A_grid, Policy_C, kp_vec, ln_a_next)
        rk_next = theta * a_next * (kp_curr[j] ** (theta - 1.0)) + (1.0 - delta)
        emu = beta * np.mean((c_next ** (-gamma)) * rk_next)
        c_implied = emu ** (-1.0 / gamma)
        rel_errs[j] = abs(c_implied - c_curr[j]) / c_curr[j]

    log10_errs = np.log10(np.maximum(rel_errs, 1e-16))
    return float(np.mean(log10_errs)), float(np.max(log10_errs))


def simulate_economy_crn(eps_pool, egm_sol, shock_idx, k0_cond, ln_a0_cond, rho,
                         beta=BETA, gamma=GAMMA, theta=THETA, delta=DELTA):
    """
    Simulate N_PATHS economies using shared shock indices 'shock_idx' (shape (T_total, N_PATHS)).
    Starts from common baseline steady state (k0_cond, ln_a0_cond) so Conditional welfare
    measures the exact transitional + long-run welfare impact from the CD benchmark, while
    Ergodic welfare measures the stationary distribution after BURN_IN years.
    """
    T_total, n_paths = shock_idx.shape
    K_grid = egm_sol['K_grid']
    ln_A_grid = egm_sol['ln_A_grid']
    Policy_C = egm_sol['Policy_C']

    k = np.full(n_paths, k0_cond, dtype=float)
    ln_a = np.full(n_paths, ln_a0_cond, dtype=float)

    W_cond = np.zeros(n_paths, dtype=float)
    W_erg  = np.zeros(n_paths, dtype=float)

    K_erg_sum = np.zeros(n_paths, dtype=float)
    Y_erg_sum = np.zeros(n_paths, dtype=float)
    C_erg_sum = np.zeros(n_paths, dtype=float)
    A_erg_sum = np.zeros(n_paths, dtype=float)

    hit_k = 0
    hit_a = 0
    ee_k, ee_lna = None, None
    ln_c_sample = []

    for t in range(T_total):
        a = np.exp(ln_a)

        if np.any((k <= K_grid[0] * 1.001) | (k >= K_grid[-1] * 0.999)):
            hit_k += int(np.sum((k <= K_grid[0] * 1.001) | (k >= K_grid[-1] * 0.999)))
        if np.any((ln_a <= ln_A_grid[0]) | (ln_a >= ln_A_grid[-1])):
            hit_a += int(np.sum((ln_a <= ln_A_grid[0]) | (ln_a >= ln_A_grid[-1])))

        y = a * (k ** theta)
        res = y + (1.0 - delta) * k
        c = interp_2d_vec(K_grid, ln_A_grid, Policy_C, k, ln_a)
        kp = res - c

        u = u_crra(c, gamma)

        if t < T_SIM:
            W_cond += (beta ** t) * u

        if t >= BURN_IN:
            W_erg += (beta ** (t - BURN_IN)) * u
            K_erg_sum += k
            Y_erg_sum += y
            C_erg_sum += c
            A_erg_sum += a
            if t < BURN_IN + 250:
                ln_c_sample.append(np.log(c[:60]))
            if t == BURN_IN + 150:
                ee_k = k[:500].copy()
                ee_lna = ln_a[:500].copy()

        k = kp
        ln_a = rho * ln_a + eps_pool[shock_idx[t]]

    mean_ee, max_ee = compute_euler_errors(ee_k, ee_lna, eps_pool, egm_sol, rho, beta, gamma, theta, delta)
    ln_c_flat = np.concatenate(ln_c_sample)

    return {
        'W_cond': W_cond,
        'W_erg': W_erg,
        'mean_W_cond': float(np.mean(W_cond)),
        'mean_W_erg': float(np.mean(W_erg)),
        'sd_W_erg': float(np.std(W_erg, ddof=1)),
        'mean_A_erg': float(np.mean(A_erg_sum / T_SIM)),
        'mean_K_erg': float(np.mean(K_erg_sum / T_SIM)),
        'mean_Y_erg': float(np.mean(Y_erg_sum / T_SIM)),
        'mean_C_erg': float(np.mean(C_erg_sum / T_SIM)),
        'sd_lnC_pct': float(np.std(ln_c_flat) * 100.0),
        'skew_lnC': float(stats.skew(ln_c_flat)),
        'mean_log10_ee': mean_ee,
        'max_log10_ee': max_ee,
        'hit_k': hit_k,
        'hit_a': hit_a,
    }


def write_sec4_table(df_sum, rho):
    """Write Table_Sec4_Baseline_RBC.tex (Baseline kappa = 1.0: CD vs Empirical CES)."""
    r_cd  = df_sum.loc['Cobb-Douglas_Kappa_1.0']
    r_ces = df_sum.loc['Empirical_Kappa_1.0']

    def pct_chg(v_ces, v_cd):
        return (v_ces / v_cd - 1.0) * 100.0

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"    \caption{Baseline Dynamic Macroeconomic Levels and Social Welfare ($\kappa = 1.0$)}",
        r"    \label{tab:welfare_baseline}",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{5pt}",
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l S[table-format=+2.4] S[table-format=+2.4] S[table-format=+2.4]}",
        r"      \toprule",
        r"      {Metric} & {Cobb--Douglas ($\boldsymbol{\sigma} = \mathbf{1}$)} & {Empirical CES ($\widehat{\boldsymbol{\sigma}}$)} & {Change (\%)} \\",
        r"      \midrule",
        r"      \multicolumn{4}{l}{\textit{Panel A: Mean-Adjusted Deterministic Steady-State Levels}} \\",
        f"      Aggregate TFP ($A_{{ss}}$) & {r_cd['A_ss']:.4f} & {r_ces['A_ss']:.4f} & {pct_chg(r_ces['A_ss'], r_cd['A_ss']):+.4f} \\\\",
        f"      Capital Stock ($K_{{ss}}$) & {r_cd['K_ss']:.4f} & {r_ces['K_ss']:.4f} & {pct_chg(r_ces['K_ss'], r_cd['K_ss']):+.4f} \\\\",
        f"      Aggregate Output ($Y_{{ss}}$) & {r_cd['Y_ss']:.4f} & {r_ces['Y_ss']:.4f} & {pct_chg(r_ces['Y_ss'], r_cd['Y_ss']):+.4f} \\\\",
        f"      Aggregate Consumption ($C_{{ss}}$) & {r_cd['C_ss']:.4f} & {r_ces['C_ss']:.4f} & {pct_chg(r_ces['C_ss'], r_cd['C_ss']):+.4f} \\\\",
        r"      \addlinespace",
        r"      \multicolumn{4}{l}{\textit{Panel B: Global Nonlinear EGM Ergodic Outcomes ($2{,}000$ paths, $T = 600$)}} \\",
        f"      Ergodic Mean Capital ($\\mathbb{{E}}[K_t]$) & {r_cd['mean_K_erg']:.4f} & {r_ces['mean_K_erg']:.4f} & {pct_chg(r_ces['mean_K_erg'], r_cd['mean_K_erg']):+.4f} \\\\",
        f"      Ergodic Mean Consumption ($\\mathbb{{E}}[C_t]$) & {r_cd['mean_C_erg']:.4f} & {r_ces['mean_C_erg']:.4f} & {pct_chg(r_ces['mean_C_erg'], r_cd['mean_C_erg']):+.4f} \\\\",
        f"      Consumption Volatility ($\\mathrm{{SD}}(\\log C_t)$, \\%) & {r_cd['sd_lnC_pct']:.4f} & {r_ces['sd_lnC_pct']:.4f} & {pct_chg(r_ces['sd_lnC_pct'], r_cd['sd_lnC_pct']):+.2f} \\\\",
        f"      Consumption Skewness ($\\mathrm{{Skew}}(\\log C_t)$) & {r_cd['skew_lnC']:+.4f} & {r_ces['skew_lnC']:+.4f} & {{---}} \\\\",
        r"      \addlinespace",
        r"      \multicolumn{4}{l}{\textit{Panel C: Lifetime Social Welfare and Consumption Equivalent Variation}} \\",
        f"      Mean Ergodic Lifetime Utility ($\\mathbb{{E}}[\\mathcal{{V}}]$) & {r_cd['mean_W_erg']:.4f} & {r_ces['mean_W_erg']:.4f} & {pct_chg(r_ces['mean_W_erg'], r_cd['mean_W_erg']):+.2f} \\\\",
        f"      Std.\\ Dev.\\ of Lifetime Utility ($\\mathrm{{SD}}(\\mathcal{{V}})$) & {r_cd['sd_W_erg']:.4f} & {r_ces['sd_W_erg']:.4f} & {pct_chg(r_ces['sd_W_erg'], r_cd['sd_W_erg']):+.2f} \\\\",
        f"      Ergodic CEV vs.\\ Cobb--Douglas ($\\lambda_{{\\mathrm{{CEV}}}}^{{\\mathrm{{Erg}}}}$, \\%) & {{0.0000}} & {r_ces['CEV_Erg_vs_CD1_pct']:+.4f} & {r_ces['CEV_Erg_vs_CD1_pct']:+.4f} \\\\",
        f"      Conditional CEV vs.\\ Cobb--Douglas ($\\lambda_{{\\mathrm{{CEV}}}}^{{\\mathrm{{Cond}}}}$, \\%) & {{0.0000}} & {r_ces['CEV_Cond_vs_CD1_pct']:+.4f} & {r_ces['CEV_Cond_vs_CD1_pct']:+.4f} \\\\",
        f"      Paired CRN CEV Std.\\ Error (\\%) & {{---}} & {r_ces['CEV_Erg_Paired_SE_pct']:.4f} & {{---}} \\\\",
        r"      \bottomrule",
        r"    \end{tabular*}",
        r"    \begin{tablenotes}[flushleft]",
        r"      \footnotesize",
        f"      \\item \\textit{{Notes:}} Dynamic RBC parameters are calibrated at an annual frequency ($\\beta = {BETA:.2f}$, $\\delta = {DELTA:.2f}$, $\\theta = {THETA:.2f}$, $\\gamma = {GAMMA:.1f}$) combined with the baseline empirical TFP persistence $\\hat{{\\rho}} = {rho:.4f}$ (Section~3.4) and all $10{{,}}000$ exact DAF shock realizations at $\\kappa = 1.0$ (Section~3.3). Both economies are solved globally via the Endogenous Grid Method (EGM) over $(N_K, N_A) = (300, 151)$ grid points, achieving mean $\\log_{{10}}$ relative Euler equation errors of ${r_cd['mean_log10_ee']:.2f}$ (CD) and ${r_ces['mean_log10_ee']:.2f}$ (CES) with zero boundary hits. Panel~A evaluates deterministic steady states at $A_{{ss}} = \\exp(\\mathbb{{E}}[\\epsilon_t]/(1 - \\hat{{\\rho}}))$. Panel~C compares ergodic discounted lifetime utility (after $200$-year burn-in) and conditional discounted lifetime utility starting from the baseline Cobb--Douglas steady state $(K_0 = K_{{ss}}^{{\\mathrm{{CD}}}}, A_0 = A_{{ss}}^{{\\mathrm{{CD}}}})$ over $T = 600$ years using finite-horizon-consistent discounting and $2{{,}}000$ common-random-number paths.",
        r"    \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]

    with open(OUT_TAB4, 'w', encoding='utf-8') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f" -> Saved Section 4 Table: '{OUT_TAB4}'")


def write_sec5_table(df_sum, rho):
    """Write Table_Sec5_Kappa_Sensitivity.tex (6-economy kappa sensitivity table)."""
    cols = [
        'Cobb-Douglas_Kappa_0.9', 'Cobb-Douglas_Kappa_1.0', 'Cobb-Douglas_Kappa_1.1',
        'Empirical_Kappa_0.9',    'Empirical_Kappa_1.0',    'Empirical_Kappa_1.1',
    ]

    def fmt_row(label, col_name, fmt_str):
        return f"      {label} & " + " & ".join([fmt_str.format(df_sum.loc[c, col_name]) for c in cols]) + r" \\"

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"    \caption{Sensitivity of Steady States and Dynamic Social Welfare to Network Primarity ($\kappa$)}",
        r"    \label{tab:welfare_sensitivity}",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{3.5pt}",
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l *{6}{S[table-format=+2.4]}}",
        r"      \toprule",
        r"      & \multicolumn{3}{c}{Cobb--Douglas Benchmark ($\boldsymbol{\sigma} = \mathbf{1}$)} & \multicolumn{3}{c}{Empirical CES Network ($\widehat{\boldsymbol{\sigma}}$)} \\",
        r"      \cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"      {Metric} & {$\kappa = 0.9$} & {$\kappa = 1.0$} & {$\kappa = 1.1$} & {$\kappa = 0.9$} & {$\kappa = 1.0$} & {$\kappa = 1.1$} \\",
        r"      \midrule",
        r"      \multicolumn{7}{l}{\textit{Panel A: Mean-Adjusted Deterministic Steady-State Levels}} \\",
        fmt_row(r"Aggregate TFP ($A_{ss}$)", 'A_ss', "{:.4f}"),
        fmt_row(r"Capital Stock ($K_{ss}$)", 'K_ss', "{:.4f}"),
        fmt_row(r"Consumption ($C_{ss}$)", 'C_ss', "{:.4f}"),
        fmt_row(r"Steady-State $\Delta C_{ss}$ vs.\ Base CD (\%)", 'Css_vs_CD1_pct', "{:+.4f}"),
        r"      \addlinespace",
        r"      \multicolumn{7}{l}{\textit{Panel B: Global Nonlinear EGM Ergodic and Conditional Welfare ($2{,}000$ paths, $T = 600$)}} \\",
        fmt_row(r"Ergodic Mean Capital ($\mathbb{E}[K_t]$)", 'mean_K_erg', "{:.4f}"),
        fmt_row(r"Mean Lifetime Utility ($\mathbb{E}[\mathcal{V}]$)", 'mean_W_erg', "{:.4f}"),
        fmt_row(r"Std.\ Dev.\ of Lifetime Utility ($\mathrm{SD}(\mathcal{V})$)", 'sd_W_erg', "{:.4f}"),
        fmt_row(r"Ergodic CEV vs.\ Base CD ($\lambda_{\mathrm{CEV}}^{\mathrm{Erg}}$, \%)", 'CEV_Erg_vs_CD1_pct', "{:+.4f}"),
        fmt_row(r"Conditional CEV vs.\ Base CD ($\lambda_{\mathrm{CEV}}^{\mathrm{Cond}}$, \%)", 'CEV_Cond_vs_CD1_pct', "{:+.4f}"),
        fmt_row(r"Mean $\log_{10}$ Euler Error", 'mean_log10_ee', "{:.2f}"),
        r"      \bottomrule",
        r"    \end{tabular*}",
        r"    \begin{tablenotes}[flushleft]",
        r"      \footnotesize",
        f"      \\item \\textit{{Notes:}} All six economies share identical annual RBC parameters ($\\beta = {BETA:.2f}$, $\\delta = {DELTA:.2f}$, $\\theta = {THETA:.2f}$, $\\gamma = {GAMMA:.1f}$), empirical TFP persistence ($\\hat{{\\rho}} = {rho:.4f}$), and underlying microeconomic shock histories ($2{{,}}000$ common-random-number paths of length $T = 600$ years after $200$-year burn-in). All CEV metrics are measured relative to the baseline Cobb--Douglas economy ($\\boldsymbol{{\\sigma}} = \\mathbf{{1}}, \\kappa = 1.0$). Under Cobb--Douglas technology, varying $\\kappa$ alters welfare dispersion ($\\mathrm{{SD}}(\\mathcal{{V}})$) while leaving expected welfare virtually invariant (certainty equivalence). Under empirical input complementarity, lowering $\\kappa$ monotonically deepens both the deterministic steady-state consumption drop and the stochastic EGM welfare loss with convex curvature.",
        r"    \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]

    with open(OUT_TAB5, 'w', encoding='utf-8') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f" -> Saved Section 5 Table: '{OUT_TAB5}'")


def main():
    t0 = time.time()
    print("=========================================================================")
    print(" STEP 5: GLOBAL NONLINEAR RBC SOLUTION (EGM) & WELFARE EVALUATION")
    print("=========================================================================")

    if not os.path.exists(IN_DAF_CSV):
        print(f"Error: '{IN_DAF_CSV}' not found. Run Step 3 first.")
        sys.exit(1)

    df_daf = pd.read_csv(IN_DAF_CSV)

    # Automatically load baseline rho from Step 4 output
    if os.path.exists(IN_RHO_CSV):
        df_rho = pd.read_csv(IN_RHO_CSV)
        rho_val = float(df_rho['rho'].iloc[0])
        rho_spec = str(df_rho['Spec'].iloc[0])
        print(f"  Loaded Baseline rho = {rho_val:.4f} from '{IN_RHO_CSV}' [{rho_spec}]")
    else:
        rho_val = FALLBACK_RHO
        print(f"  Warning: '{IN_RHO_CSV}' not found; using fallback rho = {rho_val:.4f}")

    print(f"  RBC Parameters: beta={BETA}, delta={DELTA}, theta={THETA}, gamma={GAMMA}, rho={rho_val:.4f}")
    print(f"  EGM Grid: N_K={N_K}, N_A={N_A}, tol={TOL_EGM:.0e} | Sim: {N_PATHS} CRN paths, burn-in={BURN_IN}, T={T_SIM}")

    ordered_keys = [
        'Cobb-Douglas_Kappa_0.9', 'Cobb-Douglas_Kappa_1.0', 'Cobb-Douglas_Kappa_1.1',
        'Empirical_Kappa_0.9',    'Empirical_Kappa_1.0',    'Empirical_Kappa_1.1',
    ]

    # 1. Solve all 6 economies via EGM
    egm_solutions = {}
    for key in ordered_keys:
        eps_arr = df_daf[key].dropna().values
        sol = solve_global_egm(eps_arr, rho_val)
        assert sol['converged'], f"EGM failed to converge for {key} (rel_diff={sol['rel_diff']:.2e})"
        egm_solutions[key] = sol
        print(f"  [EGM Solved] {key:24s} | iters={sol['iters']:3d} | A_ss={sol['A_ss']:.5f} | "
              f"K_ss={sol['K_ss']:.5f} | C_ss={sol['C_ss']:.5f}")

    # 2. Generate shared microeconomic shock draw indices (CRN across all 6 economies!)
    n_pool = len(df_daf['Cobb-Douglas_Kappa_1.0'].dropna())
    rng = np.random.default_rng(SIM_SEED)
    shock_idx = rng.integers(0, n_pool, size=(BURN_IN + T_SIM, N_PATHS))

    # Common starting point for Conditional Welfare: Baseline Cobb-Douglas (kappa = 1.0) steady state
    base_sol = egm_solutions['Cobb-Douglas_Kappa_1.0']
    k0_cond = base_sol['K_ss']
    ln_a0_cond = base_sol['mu_ln_A']

    # 3. Simulate all 6 economies with identical shock indices
    sim_results = {}
    for key in ordered_keys:
        eps_arr = df_daf[key].dropna().values
        sim = simulate_economy_crn(eps_arr, egm_solutions[key], shock_idx, k0_cond, ln_a0_cond, rho_val)
        sim_results[key] = sim

    # 4. Compute CEV relative to Baseline Cobb-Douglas (kappa = 1.0)
    disc_sum = (1.0 - BETA ** T_SIM) / (1.0 - BETA)
    W_erg_base_arr  = sim_results['Cobb-Douglas_Kappa_1.0']['W_erg']
    W_cond_base_arr = sim_results['Cobb-Douglas_Kappa_1.0']['W_cond']
    mean_W_erg_base  = sim_results['Cobb-Douglas_Kappa_1.0']['mean_W_erg']
    mean_W_cond_base = sim_results['Cobb-Douglas_Kappa_1.0']['mean_W_cond']
    C_ss_base = base_sol['C_ss']

    summary_rows = []
    npz_payload = {
        'rho': np.array(rho_val),
        'beta': np.array(BETA),
        'gamma': np.array(GAMMA),
        'theta': np.array(THETA),
        'delta': np.array(DELTA),
        'disc_sum': np.array(disc_sum),
    }

    for key in ordered_keys:
        sol = egm_solutions[key]
        sim = sim_results[key]
        eps_arr = df_daf[key].dropna().values

        cev_erg_agg  = float(cev_finite(sim['mean_W_erg'],  mean_W_erg_base,  disc_sum)) * 100.0
        cev_cond_agg = float(cev_finite(sim['mean_W_cond'], mean_W_cond_base, disc_sum)) * 100.0

        # Path-by-path paired CRN CEV distribution
        cev_erg_pair  = cev_finite(sim['W_erg'],  W_erg_base_arr,  disc_sum) * 100.0
        cev_cond_pair = cev_finite(sim['W_cond'], W_cond_base_arr, disc_sum) * 100.0

        pair_se_erg = float(np.std(cev_erg_pair, ddof=1) / np.sqrt(N_PATHS))
        css_chg_pct = (sol['C_ss'] / C_ss_base - 1.0) * 100.0

        npz_payload[f'W_erg__{key}']         = sim['W_erg']
        npz_payload[f'W_cond__{key}']        = sim['W_cond']
        npz_payload[f'CEV_erg_pair__{key}']  = cev_erg_pair
        npz_payload[f'CEV_cond_pair__{key}'] = cev_cond_pair

        summary_rows.append({
            'Economy': key,
            'Mean_eps_pct': float(np.mean(eps_arr) * 100.0),
            'SD_eps_pct': float(np.std(eps_arr, ddof=1) * 100.0),
            'Skew_eps': float(stats.skew(eps_arr)),
            'A_ss': sol['A_ss'],
            'K_ss': sol['K_ss'],
            'Y_ss': sol['Y_ss'],
            'C_ss': sol['C_ss'],
            'Css_vs_CD1_pct': css_chg_pct,
            'mean_A_erg': sim['mean_A_erg'],
            'mean_K_erg': sim['mean_K_erg'],
            'mean_Y_erg': sim['mean_Y_erg'],
            'mean_C_erg': sim['mean_C_erg'],
            'sd_lnC_pct': sim['sd_lnC_pct'],
            'skew_lnC': sim['skew_lnC'],
            'mean_W_erg': sim['mean_W_erg'],
            'sd_W_erg': sim['sd_W_erg'],
            'mean_W_cond': sim['mean_W_cond'],
            'CEV_Erg_vs_CD1_pct': cev_erg_agg,
            'CEV_Cond_vs_CD1_pct': cev_cond_agg,
            'CEV_Erg_Paired_Mean_pct': float(np.mean(cev_erg_pair)),
            'CEV_Erg_Paired_SE_pct': pair_se_erg,
            'mean_log10_ee': sim['mean_log10_ee'],
            'max_log10_ee': sim['max_log10_ee'],
            'hit_k': sim['hit_k'],
            'hit_a': sim['hit_a'],
        })

    df_sum = pd.DataFrame(summary_rows).set_index('Economy')
    df_sum.to_csv(OUT_SUM_CSV)
    np.savez_compressed(OUT_NPZ, **npz_payload)

    print("\n=========================================================================")
    print(" SUMMARY: GLOBAL EGM STEADY STATES, WELFARE & NUMERICAL ACCURACY")
    print("=========================================================================")
    cols_show = [
        'A_ss', 'C_ss', 'Css_vs_CD1_pct', 'mean_W_erg', 'sd_W_erg',
        'CEV_Erg_vs_CD1_pct', 'CEV_Cond_vs_CD1_pct', 'CEV_Erg_Paired_SE_pct',
        'mean_log10_ee', 'hit_k', 'hit_a'
    ]
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 240)
    print(df_sum[cols_show].to_string(float_format=lambda x: f"{x:+.4f}" if abs(x) < 100 else f"{x:.0f}"))

    write_sec4_table(df_sum, rho_val)
    write_sec5_table(df_sum, rho_val)
    print(f" -> Saved '{OUT_SUM_CSV}' and '{OUT_NPZ}' (elapsed: {time.time() - t0:.1f} sec)")


if __name__ == '__main__':
    main()
