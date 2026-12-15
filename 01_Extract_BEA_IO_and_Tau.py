"""
01_Extract_BEA_IO_and_Tau.py
Zenodo Replication Pipeline — Step 1 of 7

Description:
1. Parses the four annual U.S. BEA 174-sector Input-Output Excel workbooks
   (NOMINAL_USE.xlsx, NOMINAL_INDOUTPUT.xlsx, REAL_USE.xlsx, REAL_INDOUTPUT.xlsx).
2. Establishes aggregate Value Added as the numeraire (p_{0t} = 1) and normalizes
   all sectoral relative prices to unity in the base year (t_0 = 2012).
3. Enforces exact zero-profit cost-share normalization (sum_{j=0}^{174} s_{ijt} = 1
   for every sector i and year t via proportional renormalization, Norm A),
   eliminating non-unit column-sum artifacts from omitted non-industry rows.
4. Constructs sectoral dual Törnqvist log-TFP panels (chained superlative baseline
   and fixed-base benchmark) and estimates sector-specific innovation volatilities
   \hat{\tau}_i^{AR1} and \hat{\tau}_i^{GBM}.
5. Saves all cleaned IO arrays into a single binary archive ('BEA_IO_Cleaned_Panel.npz')
   so downstream scripts (02--04) load identical data instantaneously.

Outputs:
  - BEA_IO_Cleaned_Panel.npz
  - TFP_Panel_Chained.csv
  - Tau_Volatility_174.csv
  - Table_Sec3_Tau.tex
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings('ignore')

FILE_NOMINAL_USE = 'NOMINAL_USE.xlsx'
FILE_NOMINAL_OUT = 'NOMINAL_INDOUTPUT.xlsx'
FILE_REAL_USE    = 'REAL_USE.xlsx'
FILE_REAL_OUT    = 'REAL_INDOUTPUT.xlsx'

OUT_NPZ     = 'BEA_IO_Cleaned_Panel.npz'
OUT_TFP_CSV = 'TFP_Panel_Chained.csv'
OUT_TAU_CSV = 'Tau_Volatility_174.csv'
OUT_TAB_TEX = 'Table_Sec3_Tau.tex'

BASE_YEAR  = '2012'
N_SECTORS  = 174
VA_ROW_IDX = 176


def write_tau_latex_table(df_tau, year_start, year_end):
    """Write publication-ready LaTeX summary table for sectoral volatilities."""
    specs = [
        (r"$\hat{\tau}_i^{\mathrm{AR1}}$ (Chained AR(1) Innovation)", df_tau['Tau_AR1_Chained'].values),
        (r"$\hat{\tau}_i^{\mathrm{GBM}}$ (Chained Log-Difference)",   df_tau['Tau_GBM_Chained'].values),
        (r"$\hat{\tau}_i^{\mathrm{AR1,fix}}$ (Fixed-Base AR(1))",     df_tau['Tau_AR1_Fixed'].values),
    ]

    rows_tex = []
    for label, arr in specs:
        v = arr[~np.isnan(arr)]
        rows_tex.append(
            f"      {label} & {np.mean(v):.4f} & {np.std(v, ddof=1):.4f} & "
            f"{np.median(v):.4f} & {np.quantile(v, 0.25):.4f} & {np.quantile(v, 0.75):.4f} & "
            f"{np.min(v):.4f} & {np.max(v):.4f} \\\\"
        )

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"    \caption{Summary Statistics of Estimated Sectoral Productivity Volatilities ($\hat{\tau}_i$, $n = 174$)}",
        r"    \label{tab:tau_summary}",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{4pt}",
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l *{7}{S[table-format=1.4]}}",
        r"      \toprule",
        r"      {Estimator} & {Mean} & {Std.\ Dev.} & {Median} & {25th Pct.} & {75th Pct.} & {Min} & {Max} \\",
        r"      \midrule",
        *rows_tex,
        r"      \bottomrule",
        r"    \end{tabular*}",
        r"    \begin{tablenotes}[flushleft]",
        r"      \footnotesize",
        f"      \\item \\textit{{Notes:}} Volatilities are estimated from annual dual T\\\"ornqvist sectoral log-TFP panels across $n = 174$ U.S.\\ BEA industries ({year_start}--{year_end}, base year $t_0 = {BASE_YEAR}$, value added numeraire $p_{{0t}} = 1$, exact cost-share normalization $\\sum_{{j=0}}^{{174}} s_{{ijt}} = 1$). Baseline $\\hat{{\\tau}}_i^{{\\mathrm{{AR1}}}}$ denotes the sample standard deviation of residuals from sector-level $\\mathrm{{AR}}(1)$ regressions on chained dual T\\\"ornqvist log-TFP; $\\hat{{\\tau}}_i^{{\\mathrm{{GBM}}}}$ denotes the sample standard deviation of first log-differences; $\\hat{{\\tau}}_i^{{\\mathrm{{AR1,fix}}}}$ reports the fixed-base T\\\"ornqvist counterpart for comparison.",
        r"    \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]

    with open(OUT_TAB_TEX, 'w', encoding='utf-8') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f" -> Saved LaTeX table: '{OUT_TAB_TEX}'")


def main():
    print("===================================================================")
    print(" STEP 1: EXTRACT BEA 174-SECTOR IO PANEL & SECTORAL VOLATILITY")
    print("===================================================================")

    for fn in [FILE_NOMINAL_USE, FILE_NOMINAL_OUT, FILE_REAL_USE, FILE_REAL_OUT]:
        if not os.path.exists(fn):
            print(f"Error: Required BEA Excel file '{fn}' not found in current directory.")
            sys.exit(1)

    xls_nom_use  = pd.ExcelFile(FILE_NOMINAL_USE)
    xls_real_use = pd.ExcelFile(FILE_REAL_USE)
    df_nom_out   = pd.read_excel(FILE_NOMINAL_OUT, index_col=0)
    df_real_out  = pd.read_excel(FILE_REAL_OUT, index_col=0)

    df_nom_out.columns  = df_nom_out.columns.astype(str)
    df_real_out.columns = df_real_out.columns.astype(str)
    sectors = [str(s) for s in df_nom_out.index[:N_SECTORS].tolist()]

    available_years = sorted([str(s) for s in xls_nom_use.sheet_names if str(s).isdigit()])
    actual_base = str(BASE_YEAR) if str(BASE_YEAR) in available_years else available_years[0]
    base_idx = available_years.index(actual_base)
    T = len(available_years)

    print(f"  Sample span: {available_years[0]}--{available_years[-1]} (T = {T} years, Base = {actual_base})")

    # Allocate clean tensors
    # S_norm_panel: (T, 175, 174) — rows 0..173 intermediate, row 174 VA; col sums = 1.000000
    # S_raw_panel:  (T, 175, 174) — unnormalized shares for audit
    # P_raw_panel:  (T, 175)      — relative prices w.r.t. VA numeraire (un-rebased)
    # Mu_panel:     (T, 174)      — final demand expenditure shares (non-negative, sum = 1)
    S_norm_panel = np.zeros((T, N_SECTORS + 1, N_SECTORS), dtype=float)
    S_raw_panel  = np.zeros((T, N_SECTORS + 1, N_SECTORS), dtype=float)
    P_raw_panel  = np.zeros((T, N_SECTORS + 1), dtype=float)
    Mu_panel     = np.zeros((T, N_SECTORS), dtype=float)

    min_raw_colsum = 1.0
    neg_entry_count = 0

    for t, y in enumerate(available_years):
        sys.stdout.write(f"\r  Parsing BEA IO Tables... Year {y} ({t+1}/{T})")
        sys.stdout.flush()

        df_nom_u  = pd.read_excel(xls_nom_use, sheet_name=y, index_col=0)
        df_real_u = pd.read_excel(xls_real_use, sheet_name=y, index_col=0)

        Z_n  = df_nom_u.iloc[:N_SECTORS, :N_SECTORS].values.astype(float)
        VA_n = df_nom_u.iloc[VA_ROW_IDX, :N_SECTORS].values.astype(float)
        GO_n = df_nom_out[y].iloc[:N_SECTORS].values.astype(float)

        VA_r = df_real_u.iloc[VA_ROW_IDX, :N_SECTORS].values.astype(float)
        GO_r = df_real_out[y].iloc[:N_SECTORS].values.astype(float)

        GO_n_safe = np.where(GO_n <= 0, 1e-10, GO_n)
        GO_r_safe = np.where(GO_r <= 0, 1e-10, GO_r)

        # Raw cost shares
        A_Z_raw  = np.divide(Z_n, GO_n_safe)
        A_VA_raw = np.divide(VA_n, GO_n_safe)
        S_raw    = np.vstack([A_Z_raw, A_VA_raw])  # (175, 174)
        S_raw_panel[t] = S_raw

        # Audit non-negativity & proportional renormalization (Norm A: sum_{j=0}^{174} s_{ijt} = 1)
        neg_entry_count += int(np.sum(S_raw < -1e-12))
        S_pos = np.maximum(S_raw, 0.0)
        W_t = np.sum(S_pos, axis=0)
        min_raw_colsum = min(min_raw_colsum, float(np.min(W_t)))
        S_norm_panel[t] = S_pos / np.where(W_t > 1e-12, W_t, 1.0)[None, :]

        # Relative prices with Aggregate Value Added as Numeraire (p_{0t} = 1)
        p_sec_raw = np.divide(GO_n, GO_r_safe)
        sum_va_r  = float(np.sum(VA_r))
        p_va_raw  = float(np.sum(VA_n)) / sum_va_r if sum_va_r != 0.0 else 1.0
        P_raw_panel[t, :N_SECTORS] = np.maximum(p_sec_raw / p_va_raw, 1e-10)
        P_raw_panel[t, N_SECTORS]  = 1.0

        # Final demand expenditure shares mu_{jt} = max(GO_j - sum_i Z_{ji}, 0) / total
        FD_n = GO_n - np.sum(Z_n, axis=1)
        FD_safe = np.maximum(FD_n, 0.0)
        tot_FD = float(np.sum(FD_safe))
        Mu_panel[t] = FD_safe / tot_FD if tot_FD > 0.0 else (np.ones(N_SECTORS) / N_SECTORS)

    print("\n  Parsing complete.")

    # Rebase relative prices to base year t_0 = 2012 (p_{j,t0} = 1 for all j = 0..174)
    P_base = P_raw_panel[base_idx, :]
    P_norm_panel = P_raw_panel / np.where(P_base > 1e-12, P_base, 1.0)[None, :]
    ln_P_panel   = np.log(np.maximum(P_norm_panel, 1e-10))  # (T, 175)

    # Strict normalization assertions
    col_sums_all = np.sum(S_norm_panel, axis=1)
    assert np.max(np.abs(col_sums_all - 1.0)) < 1e-12, "Cost shares failed exact unity normalization!"
    assert np.max(np.abs(P_norm_panel[base_idx] - 1.0)) < 1e-12, "Base-year prices failed unity check!"
    assert np.all(S_norm_panel[base_idx, N_SECTORS, :] > 0.0), "Zero VA share detected in base year!"

    print(f"  [Audit] Min raw col-sum across panel: {min_raw_colsum:.6f} -> renormalized to exact 1.000000")
    print(f"  [Audit] Negative raw entries clipped: {neg_entry_count}")
    print(f"  [Audit] Base-year VA share range: [{S_norm_panel[base_idx, N_SECTORS].min():.4f}, "
          f"{S_norm_panel[base_idx, N_SECTORS].max():.4f}]")

    # -----------------------------------------------------------------------
    # Dual Törnqvist Sectoral Log-TFP Panels (Chained Baseline & Fixed-Base)
    # -----------------------------------------------------------------------
    # 1. Chained superlative dual Törnqvist:
    #    Delta ln z_{it} = -Delta ln p_{it} + sum_{j=0}^{174} 0.5*(s_{ijt} + s_{ij,t-1}) * Delta ln p_{jt}
    dln_P = np.diff(ln_P_panel, axis=0)  # (T-1, 175)
    S_bar_chain = 0.5 * (S_norm_panel[1:, :, :] + S_norm_panel[:-1, :, :])  # (T-1, 175, 174)
    # Cost-push growth: shape (T-1, 174)
    dln_g_chain = np.einsum('tji,tj->ti', S_bar_chain, dln_P)
    dln_z_chain = -dln_P[:, :N_SECTORS] + dln_g_chain  # (T-1, 174)

    # Cumulate chained log-TFP anchored at ln z_{i,t0} = 0
    ln_z_chain = np.zeros((T, N_SECTORS), dtype=float)
    ln_z_chain[1:, :] = np.cumsum(dln_z_chain, axis=0)
    ln_z_chain -= ln_z_chain[base_idx:base_idx+1, :]

    # 2. Fixed-base dual Törnqvist (for comparison):
    S_0 = S_norm_panel[base_idx]  # (175, 174)
    S_bar_fixed = 0.5 * (S_norm_panel + S_0[None, :, :])  # (T, 175, 174)
    ln_g_fixed  = np.einsum('tji,tj->ti', S_bar_fixed, ln_P_panel)
    ln_z_fixed  = -ln_P_panel[:, :N_SECTORS] + ln_g_fixed
    ln_z_fixed[base_idx, :] = 0.0

    # Save chained TFP level panel
    df_tfp = pd.DataFrame(np.exp(ln_z_chain).T, index=sectors, columns=available_years)
    df_tfp.index.name = 'Sector'
    df_tfp.to_csv(OUT_TFP_CSV)

    # -----------------------------------------------------------------------
    # Estimate Sectoral Innovation Volatilities (\hat{\tau}_i)
    # -----------------------------------------------------------------------
    tau_rows = []
    for i, sec in enumerate(sectors):
        # Chained AR(1) and GBM
        z_c = ln_z_chain[:, i]
        tau_gbm_c = float(np.std(np.diff(z_c), ddof=1))
        res_c = sm.OLS(z_c[1:], sm.add_constant(z_c[:-1])).fit()
        tau_ar1_c = float(np.std(res_c.resid, ddof=1))
        rho_i_c   = float(res_c.params[1])

        # Fixed-base AR(1) for robustness check
        z_f = ln_z_fixed[:, i]
        res_f = sm.OLS(z_f[1:], sm.add_constant(z_f[:-1])).fit()
        tau_ar1_f = float(np.std(res_f.resid, ddof=1))

        tau_rows.append({
            'Sector': sec,
            'Tau_AR1_Chained': tau_ar1_c,
            'Tau_GBM_Chained': tau_gbm_c,
            'Tau_AR1_Fixed':   tau_ar1_f,
            'Rho_i_Chained':   rho_i_c,
        })

    df_tau = pd.DataFrame(tau_rows).set_index('Sector')
    df_tau.to_csv(OUT_TAU_CSV)

    # Save unified cleaned data archive for Steps 2--4
    np.savez_compressed(
        OUT_NPZ,
        sectors=np.array(sectors),
        years=np.array(available_years),
        base_year=np.array(actual_base),
        base_idx=np.array(base_idx),
        S_norm_panel=S_norm_panel,
        S_raw_panel=S_raw_panel,
        S_0=S_0,
        P_norm_panel=P_norm_panel,
        P_raw_panel=P_raw_panel,
        ln_P_panel=ln_P_panel,
        Mu_panel=Mu_panel,
        mu_0=Mu_panel[base_idx],
        ln_z_chain=ln_z_chain,
        ln_z_fixed=ln_z_fixed,
        dln_g_chain=dln_g_chain,
        ln_g_fixed=ln_g_fixed,
        tau_ar1_chain=df_tau['Tau_AR1_Chained'].values,
        tau_gbm_chain=df_tau['Tau_GBM_Chained'].values,
        tau_ar1_fixed=df_tau['Tau_AR1_Fixed'].values,
    )

    print("\n--- Summary of Estimated Sectoral Volatilities (n = 174) ---")
    for col in ['Tau_AR1_Chained', 'Tau_GBM_Chained', 'Tau_AR1_Fixed']:
        v = df_tau[col].values
        print(f"  {col:16s}: Mean={np.mean(v):.4f}, SD={np.std(v, ddof=1):.4f}, "
              f"Med={np.median(v):.4f}, IQR=[{np.quantile(v, 0.25):.4f}, {np.quantile(v, 0.75):.4f}], "
              f"Min={np.min(v):.4f}, Max={np.max(v):.4f}")

    write_tau_latex_table(df_tau, available_years[0], available_years[-1])
    print(f" -> Saved cleaned archive: '{OUT_NPZ}', '{OUT_TFP_CSV}', '{OUT_TAU_CSV}'")


if __name__ == '__main__':
    main()
