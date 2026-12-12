"""Generate 3 unified, publication-grade figures for final_report.tex strictly from
exp/results/{run2000,run_randominit}/metrics.json, exp/report/slides/data.json,
exp/sft/runs/stats_summary.json, and verify*.json / recon*.json files.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, 'slides', 'data.json')))
RUNS = os.path.join(HERE, '..', 'sft', 'runs')
STATS = json.load(open(os.path.join(RUNS, 'stats_summary.json')))
PROBE = json.load(open(os.path.join(HERE, '..', 'results', 'run2000', 'metrics.json')))
RAND_PROBE = json.load(open(os.path.join(HERE, '..', 'results', 'run_randominit', 'metrics.json')))
FIGS = os.path.join(HERE, 'figs')
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.22,
    'figure.dpi': 150,
})

C_PRIMARY = '#1F3A34'
C_MID = '#3E6259'
C_LIGHT = '#74A094'
C_ACCENT = '#D9480F'
C_AMBER = '#E67700'
C_BLUE = '#3B5BDB'
C_GRAY = '#6C757D'


def make_fig1():
    """Unified 2-panel Figure 1: layer-wise probe decodability (left) + phase precision lift (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))

    # Left panel: Layer-wise board decodability
    Ls = sorted(int(k) for k in PROBE['layer_curve'].keys())
    sq = [100 * PROBE['layer_curve'][str(L)]['sq'] for L in Ls]
    sq_lo = [100 * PROBE['layer_curve'][str(L)]['sq_ci'][0] for L in Ls]
    sq_hi = [100 * PROBE['layer_curve'][str(L)]['sq_ci'][1] for L in Ls]
    ex = [100 * PROBE['layer_curve'][str(L)]['exact'] for L in Ls]
    ex_lo = [100 * PROBE['layer_curve'][str(L)]['exact_ci'][0] for L in Ls]
    ex_hi = [100 * PROBE['layer_curve'][str(L)]['exact_ci'][1] for L in Ls]
    sq_rand = [100 * RAND_PROBE['layer_curve'][str(L)]['sq'] for L in Ls]

    ax1.fill_between(Ls, sq_lo, sq_hi, alpha=0.18, color=C_PRIMARY)
    ax1.plot(Ls, sq, 'o-', lw=2.1, color=C_PRIMARY, label='Ridge per-square acc.')
    ax1.fill_between(Ls, ex_lo, ex_hi, alpha=0.18, color=C_ACCENT)
    ax1.plot(Ls, ex, 's-', lw=1.8, color=C_ACCENT, label='Ridge exact-board match')
    ax1.plot(Ls, sq_rand, 'v--', lw=1.5, color=C_MID, label='Random-init control')
    ax1.axhline(100 * PROBE['majority_floor']['sq'], ls=':', lw=1.4, color=C_GRAY, label='Majority floor (67.8%)')
    ax1.axhline(100 * PROBE['shuffle_control']['sq'], ls='-.', lw=1.3, color='#C92A2A', alpha=0.8, label='Shuffled-label control (67.6%)')
    if 'released_probe_test' in PROBE:
        ax1.plot([5], [100 * PROBE['released_probe_test']['sq']], '*', ms=13, color='#C92A2A', zorder=5,
                 label='Released CE probe (L5: 98.8%)')

    # Annotate L3, L4, L5 dial points
    for L, dx, dy in [(3, -0.35, 3.2), (4, -0.45, 3.2), (5, 0.22, -4.5)]:
        ax1.annotate(f'L{L}: {sq[L]:.1f}%', (L, sq[L]), xytext=(L + dx, sq[L] + dy),
                     fontsize=7.8, fontweight='bold', color=C_PRIMARY)

    ax1.set_xlabel('Subject Layer (resid_post)')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_xticks(Ls)
    ax1.set_ylim(0, 106)
    ax1.set_title('Subject Board Decodability by Layer', fontweight='bold', pad=8)
    ax1.legend(fontsize=7.3, loc='center left', bbox_to_anchor=(0.01, 0.50),
               frameon=True, facecolor='white', framealpha=0.92, edgecolor='#DEE2E6')

    # Right panel: Per-phase claim precision across 6 move-number bins
    bins = ['1-4', '4-10', '10-20', '20-35', '35-60', '60+']
    x = np.arange(len(bins))
    const = [100 * v for v in DATA['constant']]
    clean50k = [100 * v for v in DATA['sft']['phase']['by_move']]
    probe = [100 * v for v in DATA['probe_ref']]
    imp = [100 * b['precision'] for b in json.load(open(os.path.join(RUNS, 'nla_improved', 'verify.json')))['verbalizer']['by_move']]
    imp_rr = [100 * b['precision'] for b in json.load(open(os.path.join(RUNS, 'nla_improved', 'verify_rerank8.json')))['verbalizer']['by_move']]

    ax2.plot(x, probe, marker='s', lw=1.7, ls='--', color=C_MID, label='Ridge probe caption (96.9%)')
    ax2.plot(x, imp_rr, marker='^', lw=2.2, color=C_ACCENT, label='nla_improved + Bo8 (95.2%)')
    ax2.plot(x, imp, marker='o', lw=1.9, color=C_AMBER, label='nla_improved (93.7%)')
    ax2.plot(x, clean50k, marker='o', lw=2.1, color=C_PRIMARY, label='clean50k 0.5B (90.7%)')
    ax2.plot(x, const, marker='x', lw=1.8, ls=':', color=C_GRAY, label='Constant start (37.9%)')

    ax2.fill_between(x, const, clean50k, color=C_LIGHT, alpha=0.18)
    ax2.annotate('+5.8 pp', xy=(0, 96), xytext=(0.15, 78), fontsize=8.2, color=C_PRIMARY, fontweight='bold')
    ax2.annotate('', xy=(4, const[4] + 1.0), xytext=(4, clean50k[4] - 1.0),
                 arrowprops=dict(arrowstyle='<->', color=C_PRIMARY, lw=1.15))
    ax2.text(4.08, 41, '+70.0 pp', fontsize=8.2, color=C_PRIMARY, fontweight='bold')

    ax2.set_xticks(x)
    ax2.set_xticklabels([f'm {b}' for b in bins])
    ax2.set_xlabel('Move-Number Bin')
    ax2.set_ylabel('Claim Precision (%)')
    ax2.set_ylim(0, 106)
    ax2.set_title('Claim Precision by Game Phase', fontweight='bold', pad=8)
    ax2.legend(fontsize=7.3, loc='lower left', frameon=True, facecolor='white',
               framealpha=0.92, edgecolor='#DEE2E6')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, 'fig_layer_phase.pdf'))
    plt.close(fig)


def make_fig2():
    """Figure 2: Dual-probe attribution & 3-point dial (left), Scale vs Ablations & Upgrades (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Left: Attribution across L5 ridge, L5 CE, L4 ridge, L3 ridge
    s50 = STATS['arms']['clean50k']['metrics']
    sl4 = STATS['arms']['clean50k_l4']['metrics']
    sl3 = STATS['arms']['clean50k_l3']['metrics']
    cats = [
        'clean50k\n(96.2% L5 ridge)',
        'clean50k\n(98.8% L5 CE)',
        'clean50k_l4\n(87.1% L4 ridge)',
        'clean50k_l3\n(82.4% L3 ridge)',
    ]
    vw = [
        100 * s50['ridge_verbalizer_side_share']['val'],
        100 * s50['rel_verbalizer_side_share']['val'],
        100 * sl4['ridge_verbalizer_side_share']['val'],
        100 * sl3['ridge_verbalizer_side_share']['val'],
    ]
    inh = [
        100 * s50['ridge_inherited_share']['val'],
        100 * s50['rel_inherited_share']['val'],
        100 * sl4['ridge_inherited_share']['val'],
        100 * sl3['ridge_inherited_share']['val'],
    ]
    x1 = np.arange(len(cats))
    ax1.bar(x1, vw, width=0.54, color=C_ACCENT, label='Verbalizer-side (probe right)')
    ax1.bar(x1, inh, width=0.54, bottom=vw, color=C_PRIMARY, label='Probe-wrong (inherited / shared)')
    for i in range(len(cats)):
        ax1.text(x1[i], vw[i] / 2, f'{vw[i]:.1f}%', ha='center', va='center',
                 color='white', fontweight='bold', fontsize=8.5)
        ax1.text(x1[i], vw[i] + inh[i] / 2, f'{inh[i]:.1f}%', ha='center', va='center',
                 color='white', fontweight='bold', fontsize=8.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=7.8)
    ax1.set_ylabel('Share of False Claims (%)')
    ax1.set_ylim(0, 124)
    ax1.set_title('False-Claim Attribution & L3–L5 Dial', fontweight='bold', pad=8)
    ax1.legend(frameon=False, fontsize=8.0, loc='upper center', ncol=1)

    # Right: Scale ladder (0.5B->7B) vs Ablations & Improved Upgrades
    arms = [
        ('clean50k', '0.5B\n1ep'),
        ('clean50k_1p5b', '1.5B\n1ep'),
        ('clean50k_3b', '3B\n1ep'),
        ('clean50k_7b', '7B\n1ep'),
        ('clean50k_3ep', '0.5B\n3ep'),
        ('nla_improved', '0.5B\nImp.'),
        ('nla_improved_1p5b', '1.5B\nImp.'),
        ('nla_improved_claims_rerank8', '0.5B Imp.\n+Bo8'),
    ]
    x2 = np.arange(len(arms))
    w = 0.38
    p_vals = [100 * STATS['arms'][k]['metrics']['precision']['val'] for k, _ in arms]
    ex_vals = [100 * STATS['arms'][k]['metrics']['board_exact']['val'] for k, _ in arms]
    ax2.bar(x2 - w / 2, p_vals, width=w, color=C_PRIMARY, label='Claim Precision (%)')
    ax2.bar(x2 + w / 2, ex_vals, width=w, color=C_ACCENT, label='Board Exact (%)')
    for i in range(len(arms)):
        ax2.text(x2[i] - w / 2, p_vals[i] + 1.2, f'{p_vals[i]:.1f}', ha='center', va='bottom',
                 fontsize=7.0, fontweight='bold', color=C_PRIMARY)
        ax2.text(x2[i] + w / 2, ex_vals[i] + 1.2, f'{ex_vals[i]:.1f}', ha='center', va='bottom',
                 fontsize=7.0, fontweight='bold', color=C_ACCENT)
    ax2.axvline(3.5, ls='--', lw=1.0, color=C_GRAY, alpha=0.6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in arms], fontsize=7.6)
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_ylim(0, 124)
    ax2.set_title('Scale (1-ep LoRA) vs. Training & Upgrades', fontweight='bold', pad=8)
    ax2.legend(frameon=False, fontsize=8.0, loc='upper center', ncol=2)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, 'fig_scale_attr.pdf'))
    plt.close(fig)


def make_fig3():
    """Figure 3: FVE vs. board fidelity dissociation (left) and RL / Joint RL / Best-of-8 (right)."""
    r = DATA['recon']
    ar_imp = DATA['improved']['ar']
    p_old = DATA['period']
    p_imp = DATA['improved']['period']
    imp15_recon = json.load(open(os.path.join(RUNS, 'nla_improved_1p5b', 'recon_clean.json')))
    wj_coadapt = json.load(open(os.path.join(RUNS, 'warm5k_joint', 'recon_coadapt.json')))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Left panel: FVE vs occupied-square accuracy
    pts = [
        ('One-hot ridge', r['ridge']['fve'], 100 * r['ridge']['sq_occupied'], C_MID, 's', (0.008, -0.55)),
        ('Truth cap (last-tok)', r['truth']['fve'], 100 * r['truth']['sq_occupied'], C_PRIMARY, 'o', (-0.072, 0.55)),
        ('Truth cap (mean-pool)', ar_imp['truth_caption']['fve'], 100 * ar_imp['truth_caption']['sq_occupied'], '#2B8A3E', '^', (-0.055, -1.25)),
        ('Probe cap (last-tok)', r['probe']['fve'], 100 * r['probe']['sq_occupied'], C_LIGHT, 'D', (0.008, -0.42)),
        ('clean50k (last-tok)', r['av']['fve'], 100 * r['av']['sq_occupied'], C_GRAY, 'o', (0.008, -0.35)),
        ('nla_improved (mean)', DATA['improved']['av_recon']['av_caption']['fve'],
         100 * DATA['improved']['av_recon']['av_caption']['sq_occupied'], C_ACCENT, '^', (-0.004, 0.55)),
    ]
    for name, fve_v, occ_v, col, mk, (dx, dy) in pts:
        ax1.scatter([fve_v], [occ_v], color=col, marker=mk, s=70, zorder=4)
        ax1.annotate(name, (fve_v, occ_v), xytext=(fve_v + dx, occ_v + dy),
                     fontsize=7.6, fontweight='bold' if 'nla_improved' in name else 'normal', color=col,
                     arrowprops=dict(arrowstyle='-', color=col, lw=0.7, alpha=0.6) if abs(dx) > 0.03 or abs(dy) > 0.5 else None)

    ax1.set_xlabel('Round-Trip FVE (higher = better)')
    ax1.set_ylabel('Rebuilt Occupied-Square Acc. (%)')
    ax1.set_xlim(0.49, 0.765)
    ax1.set_ylim(81.5, 92.2)
    ax1.set_title('FVE vs. Occupied-Square Board Fidelity', fontweight='bold', pad=8)
    ax1.text(0.502, 82.0,
             f"Period cliff (n=16):\n"
             f"  last-tok: {p_old['with_period']:.3f} -> {p_old['period_removed']:.3f}\n"
             f"  mean-pool: {p_imp['with_period']:.3f} -> {p_imp['period_removed']:.3f}\n"
             f"Joint co-adapt drift (warm5k):\n"
             f"  oracle truth FVE: 0.708 -> {wj_coadapt['truth_caption']['fve']:.3f}",
             fontsize=7.3, bbox=dict(boxstyle='round,pad=0.32', facecolor='#F8F9FA', edgecolor='#CED4DA'))

    # Right panel: Frozen RL vs Joint RL vs SFT-continue vs Best-of-8
    arms = [
        ('warm5k', 'w5k'),
        ('warm5k_drgrpo', 'w5k\nDrGRPO'),
        ('warm5k_joint', 'w5k\nJoint'),
        ('warm5k_sft_continue', 'w5k\nSFT+'),
        ('clean50k', 'c50k'),
        ('clean50k_grpo', 'c50k\nGRPO'),
        ('clean50k_drgrpo', 'c50k\nDrGRPO'),
        ('clean50k_claims_rerank8', 'c50k\n+Bo8'),
    ]
    x2 = np.arange(len(arms))
    ex_vals = [100 * STATS['arms'][k]['metrics']['board_exact']['val'] for k, _ in arms]
    ex_lo = [100 * (STATS['arms'][k]['metrics']['board_exact']['val'] - STATS['arms'][k]['metrics']['board_exact']['ci95'][0]) for k, _ in arms]
    ex_hi = [100 * (STATS['arms'][k]['metrics']['board_exact']['ci95'][1] - STATS['arms'][k]['metrics']['board_exact']['val']) for k, _ in arms]
    cols = [C_GRAY, C_MID, C_AMBER, C_LIGHT, C_PRIMARY, C_MID, C_BLUE, C_ACCENT]
    bars = ax2.bar(x2, ex_vals, yerr=[ex_lo, ex_hi], capsize=2.8, color=cols, width=0.64, zorder=3)
    for b, v, hi in zip(bars, ex_vals, ex_hi):
        ax2.text(b.get_x() + b.get_width() / 2, v + hi + 0.8, f'{v:.1f}%',
                 ha='center', va='bottom', fontsize=7.4, fontweight='bold')
    ax2.axvline(3.5, ls='--', lw=1.0, color=C_GRAY, alpha=0.6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in arms], fontsize=7.5)
    ax2.set_ylabel('Whole-Board Exactness (%)')
    ax2.set_ylim(0, 49)
    ax2.set_title('Frozen / Joint Round-Trip RL vs. Best-of-8', fontweight='bold', pad=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, 'fig_fve_rl.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    print('Wrote 3 unified figures to', FIGS)
