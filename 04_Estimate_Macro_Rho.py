"""
04_Estimate_Macro_Rho.py
Zenodo Replication Pipeline — Step 4 of 7 (Baseline: Chained Törnqvist, Linear Detrended)

Description:
1. Loads the cleaned BEA relative-price and final-demand-weight panel from Step 1
   ('BEA_IO_Cleaned_Panel.npz') and the baseline Empirical CES mean-sinking innovation
   from Step 3 ('DAF_Simulated_Epsilons_Multi_Kappa.csv').
2. Reconstructs the empirical aggregate price-dual log TFP series using the
   base-year-invariant Chained Törnqvist index (consistent with Steps 1 and 2):
     \Delta \log A_t^{chain} = -\sum_{j=1}^{174} 0.5 * (\mu_{jt} + \mu_{j,t-1}) * \Delta \log p_{jt},
   cumulated with anchor \log A_{2012}^{chain} = 0, alongside the fixed base-year
   weight (\mu_0) series for robustness.
3. Estimates annual AR(1) persistence (\rho) across five specifications:
     (1) Baseline: Chained Törnqvist, Linear Detrended (avoids short-sample HP downward bias)
     (2) Fixed \mu_0, Linear Detrended
     (3) Chained Törnqvist, HP(\lambda = 100)
     (4) Fixed \mu_0, HP(\lambda = 100)
     (5) Chained Törnqvist, Ravn-Uhlig HP(\lambda = 6.25)
4. Reports full inference (OLS SE, Newey-West HAC SE, 95% CI, R^2, residual SD &
   skewness, Durbin-Watson, Ljung-Box Q(1)/Q(4)) and the purely data-driven
   steady-state TFP shift exp(E[eps_t] / (1 - \hat{\rho})) - 1.

Outputs:
  - Macro_Productivity_A_t.csv
  - Macro_Rho_Estimation_Summary.csv  (row 0 is read automatically by Steps 5 and 7)
  - Table_Sec3_Macro_Rho.tex
  - Fig_Sec3_Macro_TFP.pdf / .png
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt
from matplotlib import cm

warnings.filterwarnings('ignore')

IN_NPZ      = 'BEA_IO_Cleaned_Panel.npz'
IN_DAF_CSV  = 'DAF_Simulated_Epsilons_Multi_Kappa.csv'

OUT_A_CSV   = 'Macro_Productivity_A_t.csv'
OUT_SUM_CSV = 'Macro_Rho_Estimation_Summary.csv'
OUT_TAB_TEX = 'Table_Sec3_Macro_Rho.tex'
OUT_FIG_PDF = 'Fig_Sec3_Macro_TFP.pdf'
OUT_FIG_PNG = 'Fig_Sec3_Macro_TFP.png'


def run_ar1_spec(series_values, add_const=False, hac_lags=2, mean_eps=-0.001099, label=''):
    """Estimate AR(1) with OLS & Newey-West HAC inference plus residual diagnostics."""
    y = series_values[1:]
    x = series_values[:-1]

    if add_const:
        X = sm.add_constant(x)
        rho_idx = 1
    else:
        X = x[:, None]
        rho_idx = 0

    ols_res = sm.OLS(y, X).fit()
    hac_res = ols_res.get_robustcov_results(cov_type='HAC', maxlags=hac_lags)

    rho_hat = float(ols_res.params[rho_idx])
    se_ols  = float(ols_res.bse[rho_idx])
    se_hac  = float(hac_res.bse[rho_idx])
    p_ols   = float(ols_res.pvalues[rho_idx])
    p_hac   = float(hac_res.pvalues[rho_idx])
    ci_ols  = ols_res.conf_int(alpha=0.05)[rho_idx]

    resid = np.asarray(ols_res.resid)
    n_obs = len(y)
    sst = float(np.sum((y - np.mean(y)) ** 2))
    ssr = float(np.sum(resid ** 2))
    r2_centered = 1.0 - ssr / sst if sst > 0 else np.nan

    sigma_eta = float(np.std(resid, ddof=1))
    skew_eta  = float(stats.skew(resid))
    dw_stat   = float(durbin_watson(resid))

    max_q = min(4, max(1, n_obs // 4))
    lb_df = acorr_ljungbox(resid, lags=[1, max_q], return_df=True)
    lb_p1 = float(lb_df['lb_pvalue'].iloc[0])
    lb_p4 = float(lb_df['lb_pvalue'].iloc[-1])

    mult_ss = 1.0 / (1.0 - rho_hat)
    a_ss_shift_pct = (np.exp(mean_eps * mult_ss) - 1.0) * 100.0
    rho_q_equiv = (rho_hat ** 0.25) if rho_hat > 0 else np.nan

    return {
        'Spec': label,
        'N_obs': n_obs,
        'rho': rho_hat,
        'rho_q': rho_q_equiv,
        'se_ols': se_ols,
        'se_hac': se_hac,
        'p_ols': p_ols,
        'p_hac': p_hac,
        'ci_lo': float(ci_ols[0]),
        'ci_hi': float(ci_ols[1]),
        'R2': r2_centered,
        'sigma_eta': sigma_eta,
        'skew_eta': skew_eta,
        'DW': dw_stat,
        'LB_p1': lb_p1,
        'LB_p4': lb_p4,
        'Mult_1_minus_rho': mult_ss,
        'A_ss_shift_pct': a_ss_shift_pct,
    }


def stars(p):
    if p < 0.01:
        return r"^{***}"
    elif p < 0.05:
        return r"^{**}"
    elif p < 0.10:
        return r"^{*}"
    return ""


def write_rho_latex_table(specs, year_start, year_end, mean_eps):
    """Write publication-ready 5-column LaTeX regression table for AR(1) persistence."""
    cols = specs

    rho_row  = " & ".join([f"{r['rho']:.4f}{stars(r['p_ols'])}" for r in cols])
    se_row   = " & ".join([f"({r['se_ols']:.4f})" for r in cols])
    hac_row  = " & ".join([f"[{r['se_hac']:.4f}]" for r in cols])
    ci_row   = " & ".join([f"{{[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]}}" for r in cols])
    r2_row   = " & ".join([f"{r['R2']:.4f}" for r in cols])
    sig_row  = " & ".join([f"{r['sigma_eta']:.4f}" for r in cols])
    skw_row  = " & ".join([f"{r['skew_eta']:+.4f}" for r in cols])
    dw_row   = " & ".join([f"{r['DW']:.3f}" for r in cols])
    lb1_row  = " & ".join([f"{r['LB_p1']:.3f}" for r in cols])
    lb4_row  = " & ".join([f"{r['LB_p4']:.3f}" for r in cols])
    n_row    = " & ".join([f"{{{r['N_obs']}}}" for r in cols])
    mult_row = " & ".join([f"{r['Mult_1_minus_rho']:.2f}" for r in cols])
    ass_row  = " & ".join([f"{r['A_ss_shift_pct']:+.4f}" for r in cols])

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"    \caption{Estimation of Annual Macroeconomic TFP Persistence ($\tilde{a}_t = \rho \tilde{a}_{t-1} + \eta_t$)}",
        r"    \label{tab:macro_rho}",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{3.5pt}",
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l *{5}{S[table-format=+2.4, table-space-text-post={^{***}}, input-symbols={()[]}]}}",
        r"      \toprule",
        r"      & {(1)} & {(2)} & {(3)} & {(4)} & {(5)} \\",
        r"      & {Baseline} & {Fixed $\mu_0$} & {Chained TQ} & {Fixed $\mu_0$} & {Ravn--Uhlig} \\",
        r"      {Parameter / Diagnostic} & {Linear} & {Linear} & {HP ($\lambda=100$)} & {HP ($\lambda=100$)} & {HP ($\lambda=6.25$)} \\",
        r"      \midrule",
        r"      \multicolumn{6}{l}{\textit{Panel A: AR(1) Regression Estimates}} \\",
        f"      Persistence ($\\hat{{\\rho}}$) & {rho_row} \\\\",
        f"      \\quad OLS Std.\\ Error & {se_row} \\\\",
        f"      \\quad Newey--West HAC SE & {hac_row} \\\\",
        f"      \\quad 95\\% Confidence Interval & {ci_row} \\\\",
        r"      \addlinespace",
        r"      \multicolumn{6}{l}{\textit{Panel B: Fit and Residual Diagnostics}} \\",
        f"      Centered $R^2$ & {r2_row} \\\\",
        f"      Residual Std.\\ Dev.\\ ($\\hat{{\\sigma}}_{{\\eta}}$) & {sig_row} \\\\",
        f"      Residual Skewness & {skw_row} \\\\",
        f"      Durbin--Watson Statistic & {dw_row} \\\\",
        f"      Ljung--Box $Q(1)$ $p$-value & {lb1_row} \\\\",
        f"      Ljung--Box $Q(4)$ $p$-value & {lb4_row} \\\\",
        f"      Observations ($T$) & {n_row} \\\\",
        r"      \addlinespace",
        f"      \\multicolumn{{6}}{{l}}{{\\textit{{Panel C: Implied Data-Driven Steady-State TFP Propagation (Baseline $\\mathbb{{E}}[\\epsilon_t] = {mean_eps*100:+.4f}\\%$)}}}} \\\\",
        f"      Persistence Multiplier $(1 - \\hat{{\\rho}})^{{-1}}$ & {mult_row} \\\\",
        f"      Implied $A_{{ss}}$ Shift ($\\%$) & {ass_row} \\\\",
        r"      \bottomrule",
        r"    \end{tabular*}",
        r"    \begin{tablenotes}[flushleft]",
        r"      \footnotesize",
        f"      \\item \\textit{{Notes:}} Dependent variable is the detrended annual aggregate price-dual log TFP series $\\tilde{{a}}_t$ constructed from U.S.\\ BEA 174-sector Input-Output Accounts ({year_start}--{year_end}). Columns~(1), (3), and~(5) use the base-year-invariant chained T\\\"ornqvist aggregate dual TFP index ($\\Delta \\log A_t^{{\\mathrm{{chain}}}} = -\\sum_{{j=1}}^{{174}} \\frac{{1}}{{2}}(\\mu_{{jt}}+\\mu_{{j,t-1}})\\Delta \\log p_{{jt}}$); Columns~(2) and~(4) use fixed $2012$ final-demand expenditure weights $\\mu_0$. Column~(1) is the baseline linear-detrended specification, which avoids the severe short-sample downward bias induced by two-sided HP filtering over $T = 29$ annual observations; Columns~(3)--(5) report Hodrick--Prescott filtered benchmarks ($\\lambda = 100$ and $\\lambda = 6.25$). OLS standard errors are in parentheses and Newey--West HAC standard errors (2 lags) in square brackets. Significance levels (OLS $t$-statistics): $^{{*}} p < 0.10$, $^{{**}} p < 0.05$, $^{{***}} p < 0.01$. Panel~C reports the purely data-driven steady-state TFP shift $\\exp(\\mathbb{{E}}[\\epsilon_t]/(1 - \\hat{{\\rho}})) - 1$ obtained by combining each $\\hat{{\\rho}}$ with the baseline empirical CES mean-sinking innovation ($\\mathbb{{E}}[\\epsilon_t] = {mean_eps*100:+.4f}\\%$ at $\\kappa = 1.0$), independently of exogenous RBC preference or capital parameters.",
        r"    \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]

    with open(OUT_TAB_TEX, 'w', encoding='utf-8') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f" -> Saved Section 3 Table:  '{OUT_TAB_TEX}'")


def make_macro_tfp_plot(years_int, ln_A_chain, trend_lin, trend_hp100, cycle_lin, cycle_hp100):
    """Generate clean 2-panel publication figure for Chained Törnqvist aggregate dual TFP."""
    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'axes.unicode_minus': True,
        'axes.linewidth': 0.85,
        'xtick.labelsize': 9.0,
        'ytick.labelsize': 9.0,
    })

    viridis = cm.get_cmap('viridis')
    col_main = viridis(0.28)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))

    axes[0].plot(years_int, ln_A_chain, color='#111111', linewidth=1.7,
                 label='Chained T\u00f6rnqvist $\\log A_t^{\\mathrm{chain}}$')
    axes[0].plot(years_int, trend_lin, color=col_main, linestyle='--', linewidth=1.6,
                 label='Linear Trend (Baseline)')
    axes[0].plot(years_int, trend_hp100, color='#777777', linestyle=':', linewidth=1.4,
                 label='HP Trend ($\\lambda = 100$)')
    axes[0].set_title('(A) Chained Price-Dual Aggregate TFP ($\\log A_t^{\\mathrm{chain}}$)',
                      fontsize=10.2, fontweight='bold', pad=8)
    axes[0].set_xlabel('Year', fontsize=9.3)
    axes[0].set_ylabel('Log Aggregate TFP (2012 = 0)', fontsize=9.3)
    axes[0].grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    axes[0].legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.1)

    axes[1].axhline(0.0, color='#444444', linestyle=':', linewidth=1.0)
    axes[1].plot(years_int, cycle_lin * 100.0, color=col_main, marker='o', markersize=3.6,
                 linewidth=1.6, label='Linearly Detrended Cycle (Baseline)')
    axes[1].plot(years_int, cycle_hp100 * 100.0, color='#777777', linestyle='--',
                 linewidth=1.25, alpha=0.85, label='HP-Filtered Cycle ($\\lambda = 100$)')
    axes[1].set_title('(B) Detrended Cyclical Component ($\\tilde{a}_t$, %)',
                      fontsize=10.2, fontweight='bold', pad=8)
    axes[1].set_xlabel('Year', fontsize=9.3)
    axes[1].set_ylabel('Deviation from Trend (%)', fontsize=9.3)
    axes[1].grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    axes[1].legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.1)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(OUT_FIG_PDF, bbox_inches='tight', pad_inches=0.04)
    plt.savefig(OUT_FIG_PNG, dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close()
    print(f" -> Saved Section 3 Figure: '{OUT_FIG_PDF}' and '{OUT_FIG_PNG}'")


def main():
    print("===================================================================")
    print(" STEP 4: MACROECONOMIC TFP PERSISTENCE (BASELINE: LINEAR CHAINED TQ)")
    print("===================================================================")

    if not os.path.exists(IN_NPZ):
        print(f"Error: '{IN_NPZ}' not found. Run Step 1 first.")
        sys.exit(1)

    data = np.load(IN_NPZ, allow_pickle=True)
    years      = [str(y) for y in data['years'].tolist()]
    years_int  = np.array([int(y) for y in years])
    base_idx   = int(data['base_idx'].item())
    ln_P_panel = data['ln_P_panel']   # (T, 175), rebased to 2012 = 1
    Mu_panel   = data['Mu_panel']     # (T, 174), annual final demand shares
    mu_0       = data['mu_0']         # (174,), 2012 final demand shares
    n_sec      = len(mu_0)
    T          = len(years_int)

    if os.path.exists(IN_DAF_CSV):
        df_daf = pd.read_csv(IN_DAF_CSV)
        mean_eps = float(df_daf['Empirical_Kappa_1.0'].dropna().mean())
        print(f"  Loaded baseline Mean Sinking from '{IN_DAF_CSV}': E[eps_t] = {mean_eps*100:+.4f}%")
    else:
        print(f"  Warning: '{IN_DAF_CSV}' not found; using fallback mean_eps = -0.1099%.")
        mean_eps = -0.001099

    # 1. Chained Törnqvist aggregate dual TFP (base-year invariant)
    dln_P_sec   = np.diff(ln_P_panel[:, :n_sec], axis=0)
    mu_bar      = 0.5 * (Mu_panel[1:, :] + Mu_panel[:-1, :])
    dln_A_chain = -np.sum(mu_bar * dln_P_sec, axis=1)
    ln_A_chain  = np.zeros(T, dtype=float)
    ln_A_chain[1:] = np.cumsum(dln_A_chain)
    ln_A_chain -= ln_A_chain[base_idx]

    # 2. Fixed base-year weight series (mu_0)
    ln_A_fixed = -(ln_P_panel[:, :n_sec] @ mu_0)

    # Save macro TFP series
    df_A = pd.DataFrame({
        'Year': years_int,
        'ln_A_ChainedTQ': ln_A_chain,
        'ln_A_FixedMu0': ln_A_fixed,
    }).set_index('Year')
    df_A.to_csv(OUT_A_CSV)

    # Detrending
    t_idx = np.arange(T, dtype=float)
    X_lin = sm.add_constant(t_idx)

    fit_lin_chain = sm.OLS(ln_A_chain, X_lin).fit()
    trend_lin_chain = fit_lin_chain.fittedvalues
    cycle_lin_chain = fit_lin_chain.resid

    fit_lin_fixed = sm.OLS(ln_A_fixed, X_lin).fit()
    cycle_lin_fixed = fit_lin_fixed.resid

    cycle_hp100_chain, trend_hp100_chain = sm.tsa.filters.hpfilter(ln_A_chain, lamb=100)
    cycle_hp100_fixed, _                 = sm.tsa.filters.hpfilter(ln_A_fixed, lamb=100)
    cycle_hp625_chain, _                 = sm.tsa.filters.hpfilter(ln_A_chain, lamb=6.25)

    # 5 Table Specifications (Column 1 = Baseline!)
    specs_table = [
        run_ar1_spec(cycle_lin_chain,   add_const=False, hac_lags=2, mean_eps=mean_eps, label='(1) Baseline Chained TQ, Linear'),
        run_ar1_spec(cycle_lin_fixed,   add_const=False, hac_lags=2, mean_eps=mean_eps, label='(2) Fixed mu_0, Linear'),
        run_ar1_spec(cycle_hp100_chain, add_const=False, hac_lags=2, mean_eps=mean_eps, label='(3) Chained TQ, HP(100)'),
        run_ar1_spec(cycle_hp100_fixed, add_const=False, hac_lags=2, mean_eps=mean_eps, label='(4) Fixed mu_0, HP(100)'),
        run_ar1_spec(cycle_hp625_chain, add_const=False, hac_lags=2, mean_eps=mean_eps, label='(5) Chained TQ, Ravn-Uhlig HP(6.25)'),
    ]

    df_sum = pd.DataFrame(specs_table)
    df_sum.to_csv(OUT_SUM_CSV, index=False)

    print("\n--- AR(1) Persistence Estimation Summary ---")
    show_cols = ['Spec', 'N_obs', 'rho', 'rho_q', 'se_ols', 'se_hac', 'p_ols', 'R2', 'sigma_eta', 'skew_eta', 'DW', 'LB_p1', 'A_ss_shift_pct']
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 240)
    print(df_sum[show_cols].to_string(index=False, float_format=lambda x: f"{x:+.4f}" if abs(x) < 10 else f"{x:.2f}"))

    write_rho_latex_table(specs_table, int(years_int[0]), int(years_int[-1]), mean_eps)
    make_macro_tfp_plot(years_int, ln_A_chain, trend_lin_chain, trend_hp100_chain, cycle_lin_chain, cycle_hp100_chain)
    print(f" -> Saved '{OUT_A_CSV}' and '{OUT_SUM_CSV}'")


if __name__ == '__main__':
    main()
