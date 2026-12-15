"""
02_Estimate_Sectoral_Sigma.py
Zenodo Replication Pipeline — Step 2 of 7

Description:
Loads the normalized BEA 174-sector panel ('BEA_IO_Cleaned_Panel.npz') from Step 1
and estimates time-invariant sectoral elasticities of substitution (\sigma_i) via:
  - Baseline (M3): First-Differenced Nonlinear Least Squares (FD-NLS) matching
    chained annual Törnqvist input-cost growth against the first difference of
    the base-year-anchored CES log unit cost function:
      \Delta \ln g_{it}^{TQ} = \Delta \ln g_i(p_t | \alpha_i, \sigma_i) + \Delta u_{it}
  - Robustness Benchmarks (reported alongside baseline in Table_Sec3_Sigma.tex):
      * M1: Level NLS against fixed-base Törnqvist unit cost
      * M4: Local 1-Step FD-NLS using lagged shares s_{t-1} (short-run curvature)
      * M0: Period-by-period exact match \hat{\sigma}_{it} temporal mean

Computes OLS/NLS and Newey-West HAC standard errors, centered R^2, residual AR(1)
autocorrelation, Durbin-Watson statistics, and hypothesis test shares (H0: sigma_i >= 1).

Outputs:
  - Sigma_FDNLS_Chained_174.csv
  - Table_Sec3_Sigma.tex
  - Fig_Sec3_Sigma_Distribution.pdf / .png
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import minimize_scalar
from statsmodels.stats.stattools import durbin_watson
import matplotlib.pyplot as plt
from matplotlib import cm

warnings.filterwarnings('ignore')

IN_NPZ      = 'BEA_IO_Cleaned_Panel.npz'
OUT_CSV     = 'Sigma_FDNLS_Chained_174.csv'
OUT_TAB_TEX = 'Table_Sec3_Sigma.tex'
OUT_FIG_PDF = 'Fig_Sec3_Sigma_Distribution.pdf'
OUT_FIG_PNG = 'Fig_Sec3_Sigma_Distribution.png'

SIGMA_BOUNDS = (-15.0, 15.0)


def log_ces_cost_vec(ln_p_mat, shares_vec, sigma):
    """Numerically stable log-sum-exp CES log unit cost over all years T."""
    if abs(1.0 - sigma) < 1e-6:
        return ln_p_mat @ shares_vec
    g = 1.0 - sigma
    x = g * ln_p_mat
    m = np.max(x, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.maximum(np.exp(x - m) @ shares_vec, 1e-300))
    return lse / g


def log_ces_onestep_vec(dln_p_mat, shares_prev_mat, sigma):
    """One-step local CES log cost growth using lagged observed shares s_{t-1}."""
    if abs(1.0 - sigma) < 1e-6:
        return np.sum(shares_prev_mat * dln_p_mat, axis=1)
    g = 1.0 - sigma
    x = g * dln_p_mat
    m = np.max(x, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.maximum(np.sum(shares_prev_mat * np.exp(x - m), axis=1), 1e-300))
    return lse / g


def optimize_1d_global(obj_func, bounds=SIGMA_BOUNDS, n_grid=61):
    """Coarse global grid scan followed by bounded Brent refinement."""
    grid = np.linspace(bounds[0], bounds[1], n_grid)
    vals = np.array([obj_func(s) for s in grid])
    best_idx = int(np.argmin(vals))
    lo = grid[max(0, best_idx - 1)]
    hi = grid[min(n_grid - 1, best_idx + 1)]
    res = minimize_scalar(obj_func, bounds=(lo, hi), method='bounded',
                          options={'xatol': 1e-10, 'maxiter': 500})
    return float(res.x), float(res.fun)


def nls_inference(pred_func, y_obs, sigma_hat, eps_fd=1e-5):
    """Compute NLS OLS/HAC standard errors, R^2, residual AR(1), and Durbin-Watson."""
    f_hat = pred_func(sigma_hat)
    resid = y_obs - f_hat
    T_eff = len(y_obs)

    J = (pred_func(sigma_hat + eps_fd) - pred_func(sigma_hat - eps_fd)) / (2.0 * eps_fd)
    jtj = float(np.dot(J, J))

    sst = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    ssr = float(np.sum(resid ** 2))
    r2  = 1.0 - ssr / sst if sst > 1e-30 else np.nan
    s2  = ssr / max(T_eff - 1, 1)

    if jtj > 1e-24:
        se_ols = float(np.sqrt(s2 / jtj))
        g_t = J * resid
        gamma0 = float(np.dot(g_t, g_t))
        gamma1 = float(np.dot(g_t[1:], g_t[:-1])) if T_eff > 2 else 0.0
        meat = max(gamma0 + gamma1, 1e-30)  # Bartlett weight w_1 = 1 - 1/2 = 0.5 -> 2*0.5 = 1
        var_hac = (T_eff / max(T_eff - 1, 1)) * meat / (jtj ** 2)
        se_hac = float(np.sqrt(max(var_hac, 0.0)))
    else:
        se_ols, se_hac = np.nan, np.nan

    if T_eff > 3 and np.std(resid) > 1e-15:
        rho_e = float(np.dot(resid[1:], resid[:-1]) / np.dot(resid[:-1], resid[:-1]))
        dw    = float(durbin_watson(resid))
    else:
        rho_e, dw = np.nan, np.nan

    return {
        'se_ols': se_ols,
        'se_hac': se_hac,
        'r2': r2,
        'rho_resid': rho_e,
        'dw': dw,
    }


def write_sigma_latex_table(df_sig, year_start, year_end, base_year):
    """Write publication-ready LaTeX summary table for sectoral CES elasticities."""
    specs = [
        (r"Baseline: FD-NLS (Chained TQ)",       'Sigma_FDNLS_Chained', 'M3'),
        (r"Robustness: Local 1-Step FD-NLS",     'Sigma_Local1Step',    'M4'),
        (r"Robustness: Level NLS (Fixed TQ)",    'Sigma_Level_NLS',     'M1'),
        (r"Reference: Period-by-Period Mean",    'Sigma_PeriodMean',    None),
    ]

    rows_tex = []
    for label, col, pfx in specs:
        v = df_sig[col].values
        pct_lt1 = float(np.mean(v < 1.0) * 100.0)
        pct_le0 = float(np.mean(v <= 0.0) * 100.0)
        if pfx is not None:
            se_hac = df_sig[f'{pfx}_SE_HAC'].values
            sig_lt1 = float(np.nanmean(((v - 1.0) / se_hac) < -1.96) * 100.0)
            med_se  = float(np.nanmedian(se_hac))
            med_r2  = float(np.nanmedian(df_sig[f'{pfx}_R2'].values))
            med_rho = float(np.nanmedian(df_sig[f'{pfx}_Rho_Resid'].values))
            extra = f"{med_se:.3f} & {med_r2:.3f} & {med_rho:+.3f} & {sig_lt1:.1f}"
        else:
            med_rho = float(np.nanmedian(df_sig['M0_Rho_Sigma_t'].values))
            extra = f"{{---}} & {{---}} & {med_rho:+.3f} & {{---}}"

        rows_tex.append(
            f"      {label} & {np.mean(v):.4f} & {np.std(v, ddof=1):.4f} & "
            f"{np.median(v):.4f} & {pct_lt1:.1f} & {pct_le0:.1f} & {extra} \\\\"
        )

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"    \caption{Summary Statistics and Diagnostics of Estimated Sectoral Substitution Elasticities ($\hat{\sigma}_i$, $n = 174$)}",
        r"    \label{tab:sigma_summary}",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{3.5pt}",
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l S[table-format=1.4] S[table-format=1.4] S[table-format=1.4] S[table-format=2.1] S[table-format=2.1] S[table-format=1.3] S[table-format=1.3] S[table-format=+1.3] S[table-format=2.1]}",
        r"      \toprule",
        r"      & & & & {$\hat{\sigma}_i < 1$} & {$\hat{\sigma}_i \le 0$} & {Med.} & {Med.} & {Med.} & {Sig.\ $<1$} \\",
        r"      {Estimator} & {Mean} & {SD} & {Median} & {(\%)} & {(\%)} & {HAC SE} & {$R^2$} & {$\hat{\rho}_e$} & {(\%, 5\%)} \\",
        r"      \midrule",
        *rows_tex,
        r"      \bottomrule",
        r"    \end{tabular*}",
        r"    \begin{tablenotes}[flushleft]",
        r"      \footnotesize",
        f"      \\item \\textit{{Notes:}} Estimates are based on U.S.\\ BEA 174-sector Input-Output Accounts ({year_start}--{year_end}, base year $t_0 = {base_year}$, value added numeraire $p_{{0t}} = 1$, exact cost-share normalization $\\sum_{{j=0}}^{{174}} s_{{ijt}} = 1$). The baseline estimator (FD-NLS, Chained TQ) identifies a time-invariant $\\sigma_i$ for each industry by nonlinear least squares on first-differenced log CES unit costs matched to chained annual T\\\"ornqvist input-cost growth, removing persistent level trends while maintaining exact structural alignment with the base-year CES network. ``Med.\\ HAC SE'' denotes the cross-sectoral median Newey--West standard error (1 lag); ``Med.\\ $\\hat{{\\rho}}_e$'' denotes the median first-order residual autocorrelation (or the autocorrelation of $\\hat{{\\sigma}}_{{it}}$ itself for the period-by-period reference); ``Sig.\\ $< 1$'' reports the percentage of sectors rejecting $H_0: \\sigma_i \\ge 1$ in favor of input complementarity at the one-sided $5\\%$ level ($t_{{\\mathrm{{HAC}}}} < -1.96$).",
        r"    \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]

    with open(OUT_TAB_TEX, 'w', encoding='utf-8') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f" -> Saved LaTeX table: '{OUT_TAB_TEX}'")


def make_sigma_figure(df_sig):
    """Generate clean 2-panel figure: (A) Histogram of baseline \hat{\sigma}_i, (B) Residual AR(1) comparison."""
    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'axes.unicode_minus': True,
        'axes.linewidth': 0.85,
        'xtick.labelsize': 9.0,
        'ytick.labelsize': 9.0,
    })

    viridis = cm.get_cmap('viridis')
    col_main = viridis(0.30)
    col_lvl  = '#999999'

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel (A): Histogram of baseline FD-NLS Chained \hat{\sigma}_i
    ax = axes[0]
    sig = df_sig['Sigma_FDNLS_Chained'].values
    bins = np.linspace(max(-1.5, sig.min() - 0.1), min(2.5, sig.max() + 0.1), 32)
    ax.hist(sig, bins=bins, color=col_main, edgecolor='#111111', linewidth=0.6, alpha=0.65)
    ax.axvline(1.0, color='#111111', linestyle='--', linewidth=1.4, label='Cobb\u2013Douglas ($\\sigma = 1$)')
    ax.axvline(np.mean(sig), color='#8c2d04', linestyle='-', linewidth=1.6,
               label=f'Mean $\\hat{{\\sigma}}_i = {np.mean(sig):.2f}$ (Median $= {np.median(sig):.2f}$)')
    ax.axvline(0.0, color='#555555', linestyle=':', linewidth=1.1, label='Leontief ($\\sigma = 0$)')

    pct_lt1 = np.mean(sig < 1.0) * 100.0
    pct_sig = np.nanmean(((sig - 1.0) / df_sig['M3_SE_HAC'].values) < -1.96) * 100.0
    ax.annotate(
        f'$n = {len(sig)}$ sectors\n'
        f'$\\hat{{\\sigma}}_i < 1$: ${pct_lt1:.1f}\\%$\n'
        f'Sig. $< 1$ (5%): ${pct_sig:.1f}\\%$',
        xy=(0.64, 0.62), xycoords='axes fraction',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#888888', lw=0.8, alpha=0.94),
        fontsize=8.3
    )

    ax.set_title('(A) Distribution of Sectoral Substitution Elasticities (FD-NLS)', fontsize=10.3, fontweight='bold', pad=8)
    ax.set_xlabel('Estimated Elasticity of Substitution ($\\hat{\\sigma}_i$)', fontsize=9.4)
    ax.set_ylabel('Number of Sectors', fontsize=9.4)
    ax.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.9)

    # Panel (B): Residual Persistence Comparison (Level NLS vs FD-NLS Chained)
    ax2 = axes[1]
    bins_r = np.linspace(-0.8, 1.0, 28)
    r_lvl = df_sig['M1_Rho_Resid'].dropna().values
    r_fd  = df_sig['M3_Rho_Resid'].dropna().values

    ax2.hist(r_lvl, bins=bins_r, density=True, color=col_lvl, edgecolor='#333333',
             linewidth=0.6, alpha=0.50,
             label=f'Level NLS Residuals (Med $= {np.median(r_lvl):+.2f}$)')
    ax2.hist(r_fd, bins=bins_r, density=True, color=col_main, edgecolor='#111111',
             linewidth=0.7, alpha=0.65,
             label=f'Baseline FD-NLS Residuals (Med $= {np.median(r_fd):+.2f}$)')
    ax2.axvline(0.0, color='#111111', linestyle='--', linewidth=1.2)
    ax2.set_title('(B) Elimination of Residual Persistence via First-Differencing', fontsize=10.3, fontweight='bold', pad=8)
    ax2.set_xlabel('Residual First-Order Autocorrelation ($\\hat{\\rho}_e$)', fontsize=9.4)
    ax2.set_ylabel('Density across Sectors', fontsize=9.4)
    ax2.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.0)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(OUT_FIG_PDF, bbox_inches='tight', pad_inches=0.04)
    plt.savefig(OUT_FIG_PNG, dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close()
    print(f" -> Saved figure: '{OUT_FIG_PDF}' and '{OUT_FIG_PNG}'")


def main():
    print("===================================================================")
    print(" STEP 2: STRUCTURAL FD-NLS ESTIMATION OF SECTORAL ELASTICITIES")
    print("===================================================================")

    if not os.path.exists(IN_NPZ):
        print(f"Error: '{IN_NPZ}' not found. Run '01_Extract_BEA_IO_and_Tau.py' first.")
        sys.exit(1)

    data = np.load(IN_NPZ, allow_pickle=True)
    sectors      = [str(s) for s in data['sectors'].tolist()]
    years        = [str(y) for y in data['years'].tolist()]
    base_year    = str(data['base_year'].item())
    base_idx     = int(data['base_idx'].item())
    S_norm_panel = data['S_norm_panel']  # (T, 175, 174)
    S_0          = data['S_0']           # (175, 174)
    ln_P_panel   = data['ln_P_panel']    # (T, 175)
    dln_g_chain  = data['dln_g_chain']   # (T-1, 174)
    ln_g_fixed   = data['ln_g_fixed']    # (T, 174)

    T = len(years)
    N = len(sectors)
    dln_P_panel = np.diff(ln_P_panel, axis=0)  # (T-1, 175)
    non_base_mask = np.arange(T) != base_idx

    rows = []
    for i in range(N):
        sys.stdout.write(f"\r  Estimating Sector {i+1:3d}/{N} ({sectors[i][:20]:20s})")
        sys.stdout.flush()

        s0_i = S_0[:, i]
        valid_idx = np.where(s0_i > 1e-12)[0]
        s0_valid = s0_i[valid_idx] / np.sum(s0_i[valid_idx])
        ln_P_valid = ln_P_panel[:, valid_idx]

        # 1. BASELINE (M3): FD-NLS against Chained Annual Törnqvist
        y_m3 = dln_g_chain[:, i]
        pred_m3 = lambda s: np.diff(log_ces_cost_vec(ln_P_valid, s0_valid, s))
        m3_hat, _ = optimize_1d_global(lambda s: float(np.sum((pred_m3(s) - y_m3) ** 2)))
        inf_m3 = nls_inference(pred_m3, y_m3, m3_hat)

        # 2. ROBUSTNESS (M4): Local 1-Step FD-NLS (lagged shares s_{t-1})
        y_m4 = dln_g_chain[:, i]
        S_prev_i = S_norm_panel[:-1, :, i]  # (T-1, 175)
        pred_m4 = lambda s: log_ces_onestep_vec(dln_P_panel, S_prev_i, s)
        m4_hat, _ = optimize_1d_global(lambda s: float(np.sum((pred_m4(s) - y_m4) ** 2)))
        inf_m4 = nls_inference(pred_m4, y_m4, m4_hat)

        # 3. ROBUSTNESS (M1): Level NLS against Fixed-Base Törnqvist
        y_m1 = ln_g_fixed[non_base_mask, i]
        pred_m1 = lambda s: log_ces_cost_vec(ln_P_valid, s0_valid, s)[non_base_mask]
        m1_hat, _ = optimize_1d_global(lambda s: float(np.sum((pred_m1(s) - y_m1) ** 2)))
        inf_m1 = nls_inference(pred_m1, y_m1, m1_hat)

        # 4. REFERENCE (M0): Period-by-period exact match -> temporal mean
        sig_it = np.full(T, np.nan)
        for t in range(T):
            if t == base_idx:
                continue
            targ_t = ln_g_fixed[t, i]
            ln_p_t = ln_P_valid[t:t+1, :]
            s_t, _ = optimize_1d_global(
                lambda s: (log_ces_cost_vec(ln_p_t, s0_valid, s)[0] - targ_t) ** 2,
                bounds=SIGMA_BOUNDS, n_grid=41
            )
            sig_it[t] = s_t
        m0_mean = float(np.nanmean(sig_it[non_base_mask]))

        py, px = [], []
        for t in range(1, T):
            if not np.isnan(sig_it[t]) and not np.isnan(sig_it[t - 1]):
                py.append(sig_it[t])
                px.append(sig_it[t - 1])
        m0_rho = float(np.corrcoef(py, px)[0, 1]) if (len(py) > 3 and np.std(px) > 1e-12) else np.nan

        rows.append({
            'Sector': sectors[i],
            'Sigma_FDNLS_Chained': m3_hat,
            'M3_SE_OLS': inf_m3['se_ols'],
            'M3_SE_HAC': inf_m3['se_hac'],
            'M3_R2':     inf_m3['r2'],
            'M3_Rho_Resid': inf_m3['rho_resid'],
            'M3_DW':     inf_m3['dw'],
            'Sigma_Local1Step': m4_hat,
            'M4_SE_HAC': inf_m4['se_hac'],
            'M4_R2':     inf_m4['r2'],
            'M4_Rho_Resid': inf_m4['rho_resid'],
            'M4_DW':     inf_m4['dw'],
            'Sigma_Level_NLS': m1_hat,
            'M1_SE_HAC': inf_m1['se_hac'],
            'M1_R2':     inf_m1['r2'],
            'M1_Rho_Resid': inf_m1['rho_resid'],
            'M1_DW':     inf_m1['dw'],
            'Sigma_PeriodMean': m0_mean,
            'M0_Rho_Sigma_t': m0_rho,
        })

    print("\n  Estimation complete.")
    df_sig = pd.DataFrame(rows).set_index('Sector')
    df_sig.to_csv(OUT_CSV)

    # Console summary
    print("\n--- Summary of Estimated Sectoral Elasticities (n = 174) ---")
    for label, col, pfx in [
        ('Baseline FD-NLS (Chained)', 'Sigma_FDNLS_Chained', 'M3'),
        ('Local 1-Step FD-NLS',       'Sigma_Local1Step',    'M4'),
        ('Level NLS (Fixed TQ)',      'Sigma_Level_NLS',     'M1'),
        ('Period-by-Period Mean',     'Sigma_PeriodMean',    None),
    ]:
        v = df_sig[col].values
        line = (f"  {label:26s}: Mean={np.mean(v):.4f}, SD={np.std(v, ddof=1):.4f}, "
                f"Med={np.median(v):.4f}, <1={np.mean(v < 1)*100:5.1f}%, <=0={np.mean(v <= 0)*100:4.1f}%")
        if pfx:
            se = df_sig[f'{pfx}_SE_HAC'].values
            line += (f" | MedSE={np.nanmedian(se):.3f}, MedR2={np.nanmedian(df_sig[f'{pfx}_R2']):.3f}, "
                     f"MedRhoE={np.nanmedian(df_sig[f'{pfx}_Rho_Resid']):+.3f}, "
                     f"Sig<1={np.nanmean(((v-1)/se)<-1.96)*100:4.1f}%")
        else:
            line += f" | MedRhoSig={np.nanmedian(df_sig['M0_Rho_Sigma_t']):+.3f}"
        print(line)

    write_sigma_latex_table(df_sig, years[0], years[-1], base_year)
    make_sigma_figure(df_sig)
    print(f" -> Saved sectoral estimates: '{OUT_CSV}'")


if __name__ == '__main__':
    main()
