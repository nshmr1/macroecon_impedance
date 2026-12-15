"""
06_Plot_RBC_Welfare_Figures.py
Zenodo Replication Pipeline — Step 6 of 7 (Standalone Instant Figure Script)

Reads 'RBC_EGM_Welfare_Summary.csv' and 'RBC_EGM_Distributions.npz' from Step 5
and generates publication-ready vector figures for Sections 4 and 5:
  - Fig_Sec4_Baseline_Welfare.pdf / .png
      (A) Ergodic Lifetime Utility Distributions (CD vs. Empirical CES, kappa = 1.0)
      (B) Paired CRN Consumption-Equivalent Welfare Shift Distribution (CES vs. CD)
  - Fig_Sec5_Kappa_Sensitivity.pdf / .png
      (A) Welfare Gradient Across Network Primarity kappa in {0.9, 1.0, 1.1}:
          Certainty Equivalence (CD) vs. Convex Impedance Distortion (Empirical CES)
      (B) Paired CRN Welfare Loss Distributions Across Supply-Chain Depth (CES)

Runs in ~1--2 seconds without re-solving the dynamic programming model.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
from matplotlib import cm

warnings.filterwarnings('ignore')

IN_SUM_CSV = 'RBC_EGM_Welfare_Summary.csv'
IN_NPZ     = 'RBC_EGM_Distributions.npz'

OUT_FIG4_PDF = 'Fig_Sec4_Baseline_Welfare.pdf'
OUT_FIG4_PNG = 'Fig_Sec4_Baseline_Welfare.png'
OUT_FIG5_PDF = 'Fig_Sec5_Kappa_Sensitivity.pdf'
OUT_FIG5_PNG = 'Fig_Sec5_Kappa_Sensitivity.png'


def set_pub_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'axes.unicode_minus': True,
        'axes.linewidth': 0.85,
        'xtick.labelsize': 9.0,
        'ytick.labelsize': 9.0,
    })


def make_sec4_figure(df_sum, dist):
    """Section 4 Baseline (kappa = 1.0) 2-panel welfare figure."""
    set_pub_style()
    viridis = cm.get_cmap('viridis')
    col_cd  = '#555555'
    col_ces = viridis(0.28)
    col_acc = '#8c2d04'

    W_cd   = dist['W_erg__Cobb-Douglas_Kappa_1.0']
    W_ces  = dist['W_erg__Empirical_Kappa_1.0']
    cev_pr = dist['CEV_erg_pair__Empirical_Kappa_1.0']

    r_cd  = df_sum.loc['Cobb-Douglas_Kappa_1.0']
    r_ces = df_sum.loc['Empirical_Kappa_1.0']

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # --- Panel (A): Ergodic Lifetime Utility Distributions ---
    ax = axes[0]
    lo = min(W_cd.min(), W_ces.min()) - 0.03
    hi = max(W_cd.max(), W_ces.max()) + 0.03
    bins = np.linspace(lo, hi, 44)

    ax.hist(W_cd, bins=bins, density=True, histtype='stepfilled',
            facecolor='#d0d0d0', edgecolor=col_cd, linewidth=0.85, alpha=0.55,
            label=(f'Cobb\u2013Douglas ($\\sigma_i = 1$)\n'
                   f'Mean $\\mathcal{{V}} = {r_cd["mean_W_erg"]:.4f}$ (SD $= {r_cd["sd_W_erg"]:.4f}$)'))
    ax.hist(W_ces, bins=bins, density=True, histtype='stepfilled',
            facecolor=viridis(0.36), edgecolor=col_ces, linewidth=1.05, alpha=0.42,
            label=(f'Empirical CES ($\\hat{{\\sigma}}_i$)\n'
                   f'Mean $\\mathcal{{V}} = {r_ces["mean_W_erg"]:.4f}$ (SD $= {r_ces["sd_W_erg"]:.4f}$)'))

    xg = np.linspace(lo, hi, 400)
    kde_cd  = stats.gaussian_kde(W_cd)(xg)
    kde_ces = stats.gaussian_kde(W_ces)(xg)
    ax.plot(xg, kde_cd,  color='#222222', linestyle='--', linewidth=1.5)
    ax.plot(xg, kde_ces, color=col_ces,   linestyle='-',  linewidth=1.7)

    ax.axvline(r_cd['mean_W_erg'],  color='#222222', linestyle='--', linewidth=1.2)
    ax.axvline(r_ces['mean_W_erg'], color=col_ces,   linestyle='-',  linewidth=1.3)

    ymax = max(kde_cd.max(), kde_ces.max())
    ax.set_ylim(0, ymax * 1.36)

    ax.set_title('(A) Ergodic Lifetime Utility Distribution ($\\kappa = 1.0$)',
                 fontsize=10.4, fontweight='bold', pad=8)
    ax.set_xlabel('Discounted Lifetime Utility ($\\mathcal{V}$)', fontsize=9.5)
    ax.set_ylabel('Probability Density', fontsize=9.5)
    ax.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.0)

    # --- Panel (B): Paired CRN CEV Shift Distribution (Empirical CES vs. CD) ---
    ax2 = axes[1]
    lo_c = np.quantile(cev_pr, 0.001) - 0.02
    hi_c = max(0.03, np.quantile(cev_pr, 0.999) + 0.02)
    bins_c = np.linspace(lo_c, hi_c, 44)

    ax2.hist(cev_pr, bins=bins_c, density=True, histtype='stepfilled',
             facecolor=viridis(0.36), edgecolor=col_ces, linewidth=0.9, alpha=0.58,
             label='Paired CRN Path CEV ($\\lambda_{\\mathrm{CEV}}^{(p)}$)')
    xg_c = np.linspace(lo_c, hi_c, 400)
    kde_c = stats.gaussian_kde(cev_pr)(xg_c)
    ax2.plot(xg_c, kde_c, color=col_ces, linewidth=1.6)

    ax2.axvline(0.0, color='#222222', linestyle='--', linewidth=1.3,
                label='Cobb\u2013Douglas Benchmark ($0\\%$)')
    ax2.axvline(r_ces['CEV_Erg_vs_CD1_pct'], color=col_acc, linestyle='-', linewidth=1.7,
                label=f'Mean Ergodic CEV $= {r_ces["CEV_Erg_vs_CD1_pct"]:+.3f}\\%$')
    ax2.axvline(r_ces['Css_vs_CD1_pct'], color='#111111', linestyle=':', linewidth=1.6,
                label=f'Deterministic $\\Delta C_{{ss}} = {r_ces["Css_vs_CD1_pct"]:+.3f}\\%$')

    ax2.set_ylim(0, kde_c.max() * 1.38)

    pct_neg = float(np.mean(cev_pr < 0.0) * 100.0)
    ax2.annotate(
        f'Global EGM Welfare Summary\n'
        f'Ergodic CEV $= {r_ces["CEV_Erg_vs_CD1_pct"]:+.4f}\\%$\n'
        f'Cond. CEV $= {r_ces["CEV_Cond_vs_CD1_pct"]:+.4f}\\%$\n'
        f'Determ. $\\Delta C_{{ss}} = {r_ces["Css_vs_CD1_pct"]:+.4f}\\%$\n'
        f'Share $\\lambda_{{\\mathrm{{CEV}}}}^{{(p)}} < 0$: ${pct_neg:.1f}\\%$',
        xy=(0.56, 0.36), xycoords='axes fraction',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#888888', lw=0.8, alpha=0.94),
        fontsize=8.0
    )

    ax2.set_title('(B) Paired Consumption-Equivalent Welfare Loss (CRN)',
                  fontsize=10.4, fontweight='bold', pad=8)
    ax2.set_xlabel('Consumption Equivalent Variation ($\\lambda_{\\mathrm{CEV}}$, %)', fontsize=9.5)
    ax2.set_ylabel('Probability Density', fontsize=9.5)
    ax2.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax2.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.8)

    plt.tight_layout(w_pad=2.4)
    plt.savefig(OUT_FIG4_PDF, bbox_inches='tight', pad_inches=0.04)
    plt.savefig(OUT_FIG4_PNG, dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close()
    print(f" -> Saved Section 4 Figure: '{OUT_FIG4_PDF}' and '{OUT_FIG4_PNG}'")


def make_sec5_figure(df_sum, dist):
    """Section 5 Network Primarity (kappa) sensitivity 2-panel figure."""
    set_pub_style()
    viridis = cm.get_cmap('viridis')
    kappas = np.array([0.9, 1.0, 1.1])

    cd_keys  = [f'Cobb-Douglas_Kappa_{k}' for k in kappas]
    ces_keys = [f'Empirical_Kappa_{k}'    for k in kappas]

    cd_erg   = np.array([df_sum.loc[k, 'CEV_Erg_vs_CD1_pct']  for k in cd_keys])
    cd_cond  = np.array([df_sum.loc[k, 'CEV_Cond_vs_CD1_pct'] for k in cd_keys])
    ces_erg  = np.array([df_sum.loc[k, 'CEV_Erg_vs_CD1_pct']  for k in ces_keys])
    ces_cond = np.array([df_sum.loc[k, 'CEV_Cond_vs_CD1_pct'] for k in ces_keys])
    ces_css  = np.array([df_sum.loc[k, 'Css_vs_CD1_pct']      for k in ces_keys])

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # --- Panel (A): Welfare Gradient vs. Primarity kappa (Certainty Equivalence vs. Impedance) ---
    ax = axes[0]
    ax.axhline(0.0, color='#999999', linestyle=':', linewidth=1.0)

    ax.plot(kappas, cd_erg, color='#444444', marker='s', markersize=6.5, linewidth=1.8, linestyle='--',
            label='Cobb\u2013Douglas: Ergodic CEV (Certainty Equiv.)')
    ax.plot(kappas, cd_cond, color='#777777', marker='^', markersize=5.5, linewidth=1.2, linestyle=':',
            label='Cobb\u2013Douglas: Conditional CEV')

    ax.plot(kappas, ces_erg, color=viridis(0.25), marker='o', markersize=7.0, linewidth=2.1, linestyle='-',
            label='Empirical CES: Ergodic CEV (Global EGM)')
    ax.plot(kappas, ces_cond, color=viridis(0.55), marker='D', markersize=5.5, linewidth=1.5, linestyle='-.',
            label='Empirical CES: Conditional CEV (Global EGM)')
    ax.plot(kappas, ces_css, color='#8c2d04', marker='x', markersize=7.0, linewidth=1.3, linestyle=':',
            label='Empirical CES: Deterministic $\\Delta C_{ss}$')

    # Value labels on Empirical CES Ergodic points
    for k_val, y_val in zip(kappas, ces_erg):
        ax.annotate(f'${y_val:+.3f}\\%$', xy=(k_val, y_val), xytext=(0, -15),
                    textcoords='offset points', ha='center', va='top',
                    fontsize=8.3, fontweight='bold', color=viridis(0.22))

    ax.set_xticks(kappas)
    ax.set_xticklabels(['$0.9$\n(Deepened)', '$1.0$\n(Baseline)', '$1.1$\n(Modular)'])
    y_min = min(ces_erg.min(), ces_cond.min(), ces_css.min())
    ax.set_ylim(y_min * 1.28, 0.12)
    ax.set_xlim(0.85, 1.15)
    ax.set_title('(A) Welfare Gradient Across Network Primarity ($\\kappa$)',
                 fontsize=10.4, fontweight='bold', pad=8)
    ax.set_xlabel('Network Primarity Parameter ($\\kappa$)', fontsize=9.5)
    ax.set_ylabel('CEV vs. Baseline Cobb\u2013Douglas ($\\lambda_{\\mathrm{CEV}}$, %)', fontsize=9.5)
    ax.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax.legend(loc='upper right', bbox_to_anchor=(0.98, 0.77), frameon=True,
              facecolor='white', edgecolor='#cccccc', fontsize=7.6)

    # --- Panel (B): Empirical CES Paired CEV Distributions Across kappa ---
    ax2 = axes[1]
    styles = [
        (0.9, 'Empirical_Kappa_0.9', viridis(0.15), '-',  'Deepened ($\\kappa = 0.9$)'),
        (1.0, 'Empirical_Kappa_1.0', viridis(0.42), '--', 'Baseline ($\\kappa = 1.0$)'),
        (1.1, 'Empirical_Kappa_1.1', viridis(0.72), '-.', 'Modular ($\\kappa = 1.1$)'),
    ]

    all_vals = np.concatenate([dist[f'CEV_erg_pair__{k}'] for _, k, _, _, _ in styles])
    lo_x = np.quantile(all_vals, 0.002) - 0.02
    hi_x = max(0.03, np.quantile(all_vals, 0.998) + 0.02)
    xg = np.linspace(lo_x, hi_x, 450)
    bins_b = np.linspace(lo_x, hi_x, 46)

    ymax = 0.0
    for k_val, key, col, ls, lbl in styles:
        arr = dist[f'CEV_erg_pair__{key}']
        mean_v = df_sum.loc[key, 'CEV_Erg_vs_CD1_pct']
        ax2.hist(arr, bins=bins_b, density=True, histtype='stepfilled',
                 facecolor=col, edgecolor=col, linewidth=0.6, alpha=0.20)
        kde = stats.gaussian_kde(arr)(xg)
        ymax = max(ymax, float(kde.max()))
        ax2.plot(xg, kde, color=col, linestyle=ls, linewidth=1.8,
                 label=f'{lbl}: CEV $= {mean_v:+.3f}\\%$')
        ax2.axvline(mean_v, color=col, linestyle=ls, linewidth=1.25, alpha=0.9)

    ax2.axvline(0.0, color='#222222', linestyle=':', linewidth=1.2, label='Baseline CD ($0\\%$)')
    ax2.set_ylim(0, ymax * 1.32)
    ax2.set_title('(B) Empirical CES Paired Welfare Loss Distributions',
                  fontsize=10.4, fontweight='bold', pad=8)
    ax2.set_xlabel('Paired CEV vs. Baseline Cobb\u2013Douglas ($\\lambda_{\\mathrm{CEV}}^{(p)}$, %)', fontsize=9.5)
    ax2.set_ylabel('Probability Density', fontsize=9.5)
    ax2.grid(True, linestyle=':', color='#bbbbbb', alpha=0.7)
    ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.0)

    plt.tight_layout(w_pad=2.4)
    plt.savefig(OUT_FIG5_PDF, bbox_inches='tight', pad_inches=0.04)
    plt.savefig(OUT_FIG5_PNG, dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close()
    print(f" -> Saved Section 5 Figure: '{OUT_FIG5_PDF}' and '{OUT_FIG5_PNG}'")


def main():
    for fn in [IN_SUM_CSV, IN_NPZ]:
        if not os.path.exists(fn):
            print(f"Error: '{fn}' not found. Run Step 5 first.")
            sys.exit(1)

    df_sum = pd.read_csv(IN_SUM_CSV, index_col=0)
    dist   = np.load(IN_NPZ)

    make_sec4_figure(df_sum, dist)
    make_sec5_figure(df_sum, dist)


if __name__ == '__main__':
    main()
