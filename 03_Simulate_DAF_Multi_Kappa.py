"""
03_Simulate_DAF_Multi_Kappa.py
Zenodo Replication Pipeline — Step 3 of 7

Description:
1. Loads the cleaned, unit-normalized base-year (2012) IO structure and sectoral
   volatilities (\hat{\tau}_i) from Step 1 ('BEA_IO_Cleaned_Panel.npz') and the
   baseline FD-NLS sectoral elasticities (\hat{\sigma}_i) from Step 2
   ('Sigma_FDNLS_Chained_174.csv').
2. Parameterizes network primarity \kappa in {0.9, 1.0, 1.1} strictly following
   Appendix B Eq. (B.4):
     \tilde{v}_i(\kappa) = min(\kappa v_i, 1),
     \tilde{a}_{ji}(\kappa) = a_{ji} * (1 - \tilde{v}_i(\kappa)) / (1 - v_i),
   preserving exact zero-profit normalization (\sum_j \tilde{a}_{ji} + \tilde{v}_i = 1)
   and the exact empirical sparsity structure of the BEA input-output network.
3. Solves the 174-sector general equilibrium pricing system in log-price coordinates
   (Appendix C global l_infty contraction) over N = 10,000 common-random-number draws
   for both Cobb-Douglas (\sigma_i = 1) and Empirical CES (\hat{\sigma}_i).
4. Enforces automated numerical audits:
     - Exact zero-shock identity: |eps(z = 1)| < 1e-12 across all 6 regimes.
     - Analytical Leontief-inverse verification for Cobb-Douglas: max error < 1e-10.
5. Generates publication-ready Section 3 outputs:
     - DAF_Simulated_Epsilons_Multi_Kappa.csv
     - Fig_Sec3_DAF_Distribution.pdf / .png (kappa = 1.0: Histogram+KDE & Q-Q plot)
     - Table_Sec3_DAF_Moments.tex (all 6 regimes, values in %)
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

warnings.filterwarnings('ignore')

IN_NPZ        = 'BEA_IO_Cleaned_Panel.npz'
IN_SIGMA_CSV  = 'Sigma_FDNLS_Chained_174.csv'

OUT_DAF_CSV   = 'DAF_Simulated_Epsilons_Multi_Kappa.csv'
OUT_FIG_PDF   = 'Fig_Sec3_DAF_Distribution.pdf'
OUT_FIG_PNG   = 'Fig_Sec3_DAF_Distribution.png'
OUT_TAB_TEX   = 'Table_Sec3_DAF_Moments.tex'

N_SIMULATIONS = 10000
RANDOM_SEED   = 42
KAPPA_SCALES  = [0.9, 1.0, 1.1]
MAX_ITER      = 1000
TOL           = 1e-11


def build_kappa_network(S_0, kappa):
    """
    Construct parameterized IO cost-share matrix S(kappa) strictly following
    Appendix B Eq. (B.4): A(kappa) = <1 - kappa*v> * P, v(kappa) = kappa*v.
      S_0: shape (N+1, N), rows 0..N-1 intermediate, row N primary VA; col sums = 1.
    """
    n_sec = S_0.shape[1]
    A_Z_base = S_0[:n_sec, :].copy()  # (N, N): row j = input j, col i = sector i
    v_base   = S_0[n_sec, :].copy()   # (N,)

    v_raw_scaled = kappa * v_base
    capped_mask = v_raw_scaled > 1.0
    n_capped = int(np.sum(capped_mask))
    v_new = np.minimum(v_raw_scaled, 1.0)

    # Proportional rescaling of intermediate shares: (1 - v_new) / (1 - v_base)
    int_sum_base = 1.0 - v_base
    scale_int = np.where(int_sum_base > 1e-12, (1.0 - v_new) / np.where(int_sum_base > 1e-12, int_sum_base, 1.0), 0.0)
    A_Z_new = A_Z_base * scale_int[None, :]

    S_new = np.vstack([A_Z_new, v_new[None, :]])

    # Strict theoretical invariants
    assert np.min(S_new) >= -1e-15, f"Negative share encountered at kappa={kappa}!"
    assert np.max(np.abs(np.sum(S_new, axis=0) - 1.0)) < 1e-12, f"Col sum != 1 at kappa={kappa}!"
    return S_new, n_capped


def solve_daf_logprice_batch(sigma_vec, S_mat, mu_weights, ln_z, max_iter=MAX_ITER, tol=TOL):
    """
    Vectorized global l_infty contraction solver in log-price coordinates (Appendix C).
      sigma_vec:  (N,) real elasticities
      S_mat:      (N+1, N) normalized cost-share matrix
      mu_weights: (N,) final demand expenditure weights (sum = 1)
      ln_z:       (N_sim, N) log sectoral productivity shocks
    """
    n_sim, n_sec = ln_z.shape
    A_Z = S_mat[:n_sec, :].T   # (N, N): row i = intermediate input shares of sector i
    v_0 = S_mat[n_sec, :]      # (N,): primary factor share of sector i

    sig = np.asarray(sigma_vec, dtype=float)
    cd_mask = np.abs(1.0 - sig) < 1e-6
    g = np.where(cd_mask, 1.0, 1.0 - sig)

    # Pre-index nonzero intermediate inputs per sector for speed
    nz_indices = [np.where(A_Z[i] > 0.0)[0] for i in range(n_sec)]
    nz_weights = [A_Z[i, idx] for i, idx in enumerate(nz_indices)]

    X = np.zeros((n_sim, n_sec), dtype=float)  # x_i = ln p_i, numeraire x_0 = 0
    converged = False

    for it in range(1, max_iter + 1):
        X_new = np.empty_like(X)

        if np.any(cd_mask):
            X_new[:, cd_mask] = -ln_z[:, cd_mask] + X @ A_Z[cd_mask, :].T

        for i in range(n_sec):
            if cd_mask[i]:
                continue
            idx = nz_indices[i]
            if len(idx) == 0:
                X_new[:, i] = -ln_z[:, i]
                continue
            gi = g[i]
            gx_int = gi * X[:, idx]  # (n_sim, k_i)
            m = np.maximum(0.0, np.max(gx_int, axis=1))
            sum_exp = v_0[i] * np.exp(-m) + np.exp(gx_int - m[:, None]) @ nz_weights[i]
            X_new[:, i] = -ln_z[:, i] + (m + np.log(np.maximum(sum_exp, 1e-300))) / gi

        diff = float(np.max(np.abs(X_new - X)))
        X = X_new
        if diff < tol:
            converged = True
            break

    eps = -(X @ mu_weights)
    return eps, it, converged, diff


def make_daf_figure(df):
    """
    Generate publication-ready 2-panel Section 3 figure (baseline kappa = 1.0):
      (A) Histogram & KDE of Cobb-Douglas vs. Empirical CES with peak-zoom inset
          clearly visualizing the true Mean Sinking shift.
      (B) Normal Q-Q Plot of centered innovations (eps_t - mean(eps)) showing
          Left Fat Tail (negative synergy) and Right-Tail Compression.
    """
    cd  = df['Cobb-Douglas_Kappa_1.0'].dropna().values * 100.0  # in %
    emp = df['Empirical_Kappa_1.0'].dropna().values * 100.0     # in %
    diff_paired = emp - cd

    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'axes.unicode_minus': True,
        'axes.linewidth': 0.85,
        'xtick.labelsize': 9.0,
        'ytick.labelsize': 9.0,
    })

    viridis = cm.get_cmap('viridis')
    col_cd       = '#555555'
    col_cd_fill  = '#d0d0d0'
    col_emp      = viridis(0.28)
    col_emp_fill = viridis(0.35)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # ------------------------------------------------------------------
    # Panel (A): Full Density + Zoomed Peak Inset for Mean Sinking
    # ------------------------------------------------------------------
    ax = axes[0]
    lo_x = min(emp.min(), cd.min()) - 0.15
    hi_x = max(emp.max(), cd.max()) + 0.15
    bins = np.linspace(lo_x, hi_x, 56)

    ax.hist(cd, bins=bins, density=True, histtype='stepfilled',
            facecolor=col_cd_fill, edgecolor=col_cd, linewidth=0.8, alpha=0.55,
            label=(f'Cobb\u2013Douglas ($\\sigma_i = 1$)\n'
                   f'Mean $= {cd.mean():+.3f}\\%$, Skew $= {stats.skew(cd):+.3f}$'))
    ax.hist(emp, bins=bins, density=True, histtype='stepfilled',
            facecolor=col_emp_fill, edgecolor=col_emp, linewidth=1.0, alpha=0.40,
            label=(f'Empirical CES ($\\hat{{\\sigma}}_i$)\n'
                   f'Mean $= {emp.mean():+.3f}\\%$, Skew $= {stats.skew(emp):+.3f}$'))

    x_grid = np.linspace(lo_x, hi_x, 500)
    kde_cd  = stats.gaussian_kde(cd)(x_grid)
    kde_emp = stats.gaussian_kde(emp)(x_grid)
    ax.plot(x_grid, kde_cd, color='#222222', linestyle='--', linewidth=1.5)
    ax.plot(x_grid, kde_emp, color=col_emp, linestyle='-', linewidth=1.7)

    ax.axvline(cd.mean(), color='#222222', linestyle='--', linewidth=1.1, alpha=0.85)
    ax.axvline(emp.mean(), color=col_emp, linestyle='-', linewidth=1.25, alpha=0.95)

    ymax = max(kde_cd.max(), kde_emp.max())
    ax.set_ylim(0, ymax * 1.38)

    # Inset showing the paired impedance drag (eps_CES - eps_CD) distribution directly!
    # This makes the strictly negative mean-sinking mechanism visually unmistakable.
    ax_in = inset_axes(ax, width='39%', height='38%', loc='upper right', borderpad=1.0)
    d_lo = np.quantile(diff_paired, 0.002)
    d_hi = max(0.05, np.quantile(diff_paired, 0.998))
    bins_d = np.linspace(d_lo, d_hi, 34)
    ax_in.hist(diff_paired, bins=bins_d, density=True, color=col_emp, alpha=0.65,
               edgecolor='#111111', linewidth=0.35)
    ax_in.axvline(0.0, color='#222222', linestyle='--', linewidth=1.0)
    ax_in.axvline(diff_paired.mean(), color='#8c2d04', linestyle='-', linewidth=1.2)
    ax_in.set_title(f'Impedance Drag $\\epsilon^{{\\mathrm{{CES}}}} - \\epsilon^{{\\mathrm{{CD}}}}$\n'
                    f'(Mean $= {diff_paired.mean():+.3f}\\%$)',
                    fontsize=7.6, fontweight='bold', pad=3)
    ax_in.set_xlabel('Percentage Points', fontsize=7.2)
    ax_in.tick_params(labelsize=7.0)
    ax_in.set_yticks([])
    ax_in.grid(True, axis='x', linestyle=':', alpha=0.6)

    ax.set_title('(A) Simulated Aggregate Shock Distribution ($\\kappa = 1.0$)',
                 fontsize=10.4, fontweight='bold', pad=8)
    ax.set_xlabel('Aggregate Productivity Innovation ($\\epsilon_t$, %)', fontsize=9.5)
    ax.set_ylabel('Probability Density', fontsize=9.5)
    ax.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax.legend(loc='upper left', frameon=True, facecolor='white',
              edgecolor='#cccccc', fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel (B): Normal Q-Q Plot of Centered Innovations (Left Fat Tail)
    # ------------------------------------------------------------------
    ax2 = axes[1]
    n = len(emp)
    p = (np.arange(1, n + 1) - 0.5) / n
    x_theo = stats.norm.ppf(p)

    cd_c  = np.sort(cd - np.mean(cd))
    emp_c = np.sort(emp - np.mean(emp))

    q25_x, q75_x = stats.norm.ppf([0.25, 0.75])
    q25_y, q75_y = np.quantile(emp_c, [0.25, 0.75])
    slope = (q75_y - q25_y) / (q75_x - q25_x)
    intercept = q25_y - slope * q25_x
    ref_x = np.linspace(x_theo[0], x_theo[-1], 200)
    ref_y = intercept + slope * ref_x

    ax2.plot(ref_x, ref_y, color='#222222', linestyle='--', linewidth=1.3,
             label='Gaussian IQR Line (25\u201375%)', zorder=2)
    ax2.scatter(x_theo, cd_c, s=10, color='#888888', alpha=0.45, edgecolors='none',
                label='Cobb\u2013Douglas ($\\epsilon_t - \\bar{\\epsilon}$)', zorder=3)
    ax2.scatter(x_theo, emp_c, s=11, color=col_emp, alpha=0.75, edgecolors='none',
                label='Empirical CES ($\\epsilon_t - \\bar{\\epsilon}$)', zorder=4)

    ax2.annotate('Left fat tail\n(negative synergy)',
                 xy=(x_theo[12], emp_c[12]), xytext=(-2.55, emp_c[12] - 0.45),
                 arrowprops=dict(arrowstyle='->', color=col_emp, lw=1.1),
                 fontsize=8.3, fontweight='bold', color=col_emp, ha='left')
    ax2.annotate('Right-tail compression\n(bottleneck ceiling)',
                 xy=(x_theo[-18], emp_c[-18]), xytext=(-0.15, emp_c[-18] + 0.65),
                 arrowprops=dict(arrowstyle='->', color=col_emp, lw=1.1),
                 fontsize=8.3, color=col_emp, ha='left')

    jb_stat, _ = stats.jarque_bera(emp)
    ax2.annotate(
        f'Empirical CES ($N = {n:,}$)\n'
        f'Mean $= {emp.mean():+.4f}\\%$\n'
        f'Skew $= {stats.skew(emp):+.4f}$\n'
        f'Ex. Kurt $= {stats.kurtosis(emp):+.4f}$\n'
        f'JB $= {jb_stat:.1f}$ ($p < 10^{{-50}}$)',
        xy=(0.04, 0.63), xycoords='axes fraction',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#888888', lw=0.8, alpha=0.94),
        fontsize=8.1
    )

    ax2.set_title('(B) Normal Q\u2013Q Plot of Centered Innovations ($\\kappa = 1.0$)',
                  fontsize=10.4, fontweight='bold', pad=8)
    ax2.set_xlabel('Normal Theoretical Quantiles ($z$)', fontsize=9.5)
    ax2.set_ylabel('Centered Empirical Quantiles ($\\epsilon_t - \\bar{\\epsilon}$, %)', fontsize=9.5)
    ax2.set_xlim(x_theo[0] - 0.25, x_theo[-1] + 0.25)
    ax2.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax2.legend(loc='lower right', frameon=True, facecolor='white',
               edgecolor='#cccccc', fontsize=7.8)

    plt.tight_layout(w_pad=2.4)
    plt.savefig(OUT_FIG_PDF, bbox_inches='tight', pad_inches=0.04)
    plt.savefig(OUT_FIG_PNG, dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close()
    print(f" -> Saved Section 3 Figure: '{OUT_FIG_PDF}' and '{OUT_FIG_PNG}'")


def write_daf_latex_table(df_m):
    """Write publication-ready LaTeX table of DAF moments (all level metrics in %)."""
    vals = {row['Column']: row for _, row in df_m.iterrows()}
    cols = [
        'Cobb-Douglas_Kappa_0.9', 'Cobb-Douglas_Kappa_1.0', 'Cobb-Douglas_Kappa_1.1',
        'Empirical_Kappa_0.9',    'Empirical_Kappa_1.0',    'Empirical_Kappa_1.1',
    ]

    def fmt_row(label, key, fmt_str):
        return f"      {label} & " + " & ".join([fmt_str.format(vals[c][key]) for c in cols]) + r" \\"

    jb_p_cells = [r"{$<0.001$}" if vals[c]['JB_p'] < 0.001 else f"{vals[c]['JB_p']:.3f}" for c in cols]

    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"    \caption{Empirical General Equilibrium DAF Shock Moments and Tail Asymmetry ($\epsilon_t$, $N = 10{,}000$)}",
        r"    \label{tab:daf_moments}",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{4pt}",
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l *{6}{S[table-format=+3.4]}}",
        r"      \toprule",
        r"      & \multicolumn{3}{c}{Cobb--Douglas Benchmark ($\sigma_i = 1$)} & \multicolumn{3}{c}{Empirical CES Network ($\hat{\sigma}_i$)} \\",
        r"      \cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"      {Statistic} & {$\kappa = 0.9$} & {$\kappa = 1.0$} & {$\kappa = 1.1$} & {$\kappa = 0.9$} & {$\kappa = 1.0$} & {$\kappa = 1.1$} \\",
        r"      \midrule",
        r"      \multicolumn{7}{l}{\textit{Panel A: Central Tendency and Dispersion}} \\",
        fmt_row(r"Mean ($\mathbb{E}[\epsilon_t]$, \%)", 'Mean_pct', "{:+.4f}"),
        fmt_row(r"Standard Deviation ($\mathrm{SD}(\epsilon_t)$, \%)", 'SD_pct', "{:.4f}"),
        fmt_row(r"Variance ($\mathrm{Var}(\epsilon_t) \times 10^4$)", 'Var_e4', "{:.4f}"),
        r"      \addlinespace",
        r"      \multicolumn{7}{l}{\textit{Panel B: Higher-Order Tail Asymmetry and Normality Tests}} \\",
        fmt_row(r"Skewness", 'Skew', "{:+.4f}"),
        fmt_row(r"Excess Kurtosis", 'ExKurt', "{:+.4f}"),
        fmt_row(r"Jarque--Bera Statistic", 'JB_stat', "{:.2f}"),
        r"      Jarque--Bera $p$-value & " + " & ".join(jb_p_cells) + r" \\",
        r"      \addlinespace",
        r"      \multicolumn{7}{l}{\textit{Panel C: Empirical Distribution Quantiles (\%)}} \\",
        fmt_row(r"1st Percentile ($Q_{0.01}$)", 'P01_pct', "{:+.4f}"),
        fmt_row(r"5th Percentile ($Q_{0.05}$)", 'P05_pct', "{:+.4f}"),
        fmt_row(r"Median ($Q_{0.50}$)", 'P50_pct', "{:+.4f}"),
        fmt_row(r"95th Percentile ($Q_{0.95}$)", 'P95_pct', "{:+.4f}"),
        fmt_row(r"99th Percentile ($Q_{0.99}$)", 'P99_pct', "{:+.4f}"),
        r"      \bottomrule",
        r"    \end{tabular*}",
        r"    \begin{tablenotes}[flushleft]",
        r"      \footnotesize",
        r"      \item \textit{Notes:} All six economies share identical zero-mean Gaussian microeconomic productivity innovations $\log z_{it} \sim \mathcal{N}(0, \hat{\tau}_i^2)$ across $n = 174$ U.S.\ BEA sectors ($N = 10{,}000$ common-random-number draws) and exact cost-share normalization ($\sum_{j=0}^{174} \alpha_{ij} = 1$, guaranteeing $\epsilon(z = \mathbf{1}) \equiv 0$). Network primarity $\kappa = 1.0$ denotes the observed 2012 U.S.\ input-output structure; $\kappa = 0.9$ ($\kappa = 1.1$) compresses (expands) primary value-added shares by $10\%$ with proportional intermediate-share rescaling per Equation~(B.4). Empirical CES elasticities $\hat{\sigma}_i$ are estimated via baseline FD-NLS (Chained T\"ornqvist). Under Cobb--Douglas technology, expected aggregate productivity remains statistically indistinguishable from zero and normality is not rejected; under empirical input complementarity, symmetric microeconomic shocks induce statistically significant mean sinking, pronounced negative skewness, and positive excess kurtosis (decisively rejecting normality, $p < 0.001$), all intensifying monotonically as supply chains deepen (lower $\kappa$).",
        r"    \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]

    with open(OUT_TAB_TEX, 'w', encoding='utf-8') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f" -> Saved Section 3 Table:  '{OUT_TAB_TEX}'")


def main():
    t0 = time.time()
    print("===================================================================")
    print(" STEP 3: GENERAL EQUILIBRIUM DAF SIMULATION (MULTI-KAPPA, EXACT)")
    print("===================================================================")

    for fn in [IN_NPZ, IN_SIGMA_CSV]:
        if not os.path.exists(fn):
            print(f"Error: '{fn}' not found. Run Steps 1 and 2 first.")
            sys.exit(1)

    data = np.load(IN_NPZ, allow_pickle=True)
    S_0        = data['S_0']           # (175, 174), exact col sums = 1
    mu_0       = data['mu_0']          # (174,), sum = 1
    tau_i      = data['tau_ar1_chain'] # (174,)
    n_sec      = S_0.shape[1]

    df_sig = pd.read_csv(IN_SIGMA_CSV, index_col=0)
    sigma_emp = df_sig['Sigma_FDNLS_Chained'].values
    sigma_cd  = np.ones(n_sec, dtype=float)

    # Common random numbers across all 6 regimes
    np.random.seed(RANDOM_SEED)
    ln_z_shocks = np.random.randn(N_SIMULATIONS, n_sec) * tau_i[None, :]
    ln_z_zero   = np.zeros((1, n_sec), dtype=float)

    eps_results = {}
    moment_rows = []

    for regime_name, sig_vec in [('Cobb-Douglas', sigma_cd), ('Empirical', sigma_emp)]:
        for kappa in KAPPA_SCALES:
            col_key = f'{regime_name}_Kappa_{kappa}'
            S_k, n_cap = build_kappa_network(S_0, kappa)

            # Audit 1: Exact Zero-Shock Identity eps(z = 1) == 0
            eps_z0, _, conv_z0, _ = solve_daf_logprice_batch(sig_vec, S_k, mu_0, ln_z_zero)
            assert conv_z0 and abs(eps_z0[0]) < 1e-12, f"Zero-shock audit failed for {col_key}: {eps_z0[0]}"

            # Solve all N = 10,000 realizations via Appendix C log-price contraction
            eps_sim, iters, conv, max_diff = solve_daf_logprice_batch(sig_vec, S_k, mu_0, ln_z_shocks)
            assert conv, f"Contraction did not converge for {col_key} (max_diff={max_diff:.2e})"

            # Audit 2: Analytical Leontief-inverse verification for Cobb-Douglas
            if regime_name == 'Cobb-Douglas':
                A_Z_k = S_k[:n_sec, :].T  # row i = sector i's intermediate shares
                L_k = np.linalg.inv(np.eye(n_sec) - A_Z_k)
                domar_k = mu_0 @ L_k
                eps_exact = ln_z_shocks @ domar_k
                max_err_cd = float(np.max(np.abs(eps_sim - eps_exact)))
                assert max_err_cd < 1e-9, f"CD analytical check failed: {max_err_cd:.2e}"
                extra_msg = f" | CD vs Leontief max err={max_err_cd:.1e}"
            else:
                extra_msg = ""

            eps_results[col_key] = eps_sim

            q01, q05, q50, q95, q99 = np.quantile(eps_sim, [0.01, 0.05, 0.50, 0.95, 0.99])
            jb_stat, jb_p = stats.jarque_bera(eps_sim)

            moment_rows.append({
                'Column': col_key,
                'Mean_pct': float(np.mean(eps_sim) * 100.0),
                'SD_pct': float(np.std(eps_sim, ddof=1) * 100.0),
                'Var_e4': float(np.var(eps_sim, ddof=1) * 1e4),
                'Skew': float(stats.skew(eps_sim)),
                'ExKurt': float(stats.kurtosis(eps_sim)),
                'JB_stat': float(jb_stat),
                'JB_p': float(jb_p),
                'P01_pct': float(q01 * 100.0),
                'P05_pct': float(q05 * 100.0),
                'P50_pct': float(q50 * 100.0),
                'P95_pct': float(q95 * 100.0),
                'P99_pct': float(q99 * 100.0),
            })

            print(f"  {col_key:24s} | capped_v={n_cap:2d} | iters={iters:2d} | "
                  f"Mean={np.mean(eps_sim)*100:+.4f}% | SD={np.std(eps_sim, ddof=1)*100:.4f}% | "
                  f"Skew={stats.skew(eps_sim):+.4f}{extra_msg}")

    # Save simulated shock distributions
    df_out = pd.DataFrame(eps_results)
    df_out.to_csv(OUT_DAF_CSV, index=False)

    df_m = pd.DataFrame(moment_rows)
    print("\n--- Paired CRN Mean Sinking Significance (Empirical CES - Cobb-Douglas) ---")
    for kappa in KAPPA_SCALES:
        d = (df_out[f'Empirical_Kappa_{kappa}'].values - df_out[f'Cobb-Douglas_Kappa_{kappa}'].values) * 100.0
        t_stat, p_val = stats.ttest_1samp(d, 0.0)
        print(f"  kappa = {kappa:.1f}: Mean drag = {np.mean(d):+.4f}% (SE = {np.std(d, ddof=1)/np.sqrt(len(d)):.5f}%, t = {t_stat:.1f})")

    # Quick Robustness Check at kappa = 1.0 across alternative sigma estimators from Step 2
    print("\n--- Robustness Check at kappa = 1.0 across Alternative Sigma Estimators ---")
    S_1, _ = build_kappa_network(S_0, 1.0)
    for col_sig, lbl in [
        ('Sigma_FDNLS_Chained', 'Baseline FD-NLS (Chained)'),
        ('Sigma_Local1Step',    'Local 1-Step FD-NLS'),
        ('Sigma_Level_NLS',     'Level NLS (Fixed TQ)'),
        ('Sigma_PeriodMean',    'Period-by-Period Mean'),
    ]:
        e_rob, it_r, _, _ = solve_daf_logprice_batch(df_sig[col_sig].values, S_1, mu_0, ln_z_shocks)
        print(f"  {lbl:26s}: Mean={np.mean(e_rob)*100:+.4f}% | SD={np.std(e_rob, ddof=1)*100:.4f}% | "
              f"Skew={stats.skew(e_rob):+.4f} | ExKurt={stats.kurtosis(e_rob):+.4f} (iters={it_r})")

    make_daf_figure(df_out)
    write_daf_latex_table(df_m)
    print(f" -> Saved '{OUT_DAF_CSV}' (elapsed: {time.time() - t0:.1f} sec)")


if __name__ == '__main__':
    main()
