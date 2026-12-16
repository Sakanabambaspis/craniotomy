<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img alt="Craniotomy — Auditing Supervised Activation Verbalizers and Round-Trip Consistency in chess-GPT" src="assets/hero-light.svg" width="100%">
</picture>

<p align="center">
  <a href="exp/report/final.pdf"><strong>Final Report (PDF)</strong></a> &nbsp;·&nbsp;
  <a href="#key-findings">Findings</a> &nbsp;·&nbsp;
  <a href="#qualitative-readout">Board Readouts</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#scope-controls--related-work">Limitations &amp; Related Work</a> &nbsp;·&nbsp;
  <a href="#engineering-audit">5-Bug Audit</a> &nbsp;·&nbsp;
  <a href="#reproduce">Reproduce</a> &nbsp;·&nbsp;
  <a href="proposal/">Proposal</a> &nbsp;·&nbsp;
  <a href="docs/adr/0001-verification-scope-and-capacity-gates.md">ADR</a>
</p>

<br>

> [!IMPORTANT]
> **Core result:** In a single 512-d Layer-5 residual vector of Karvonen's 25.7M `chess-GPT` (zero move tokens in context), **round-trip consistency works as a test-time selector rather than an RL training signal**: optimizing it via GRPO or alternating joint RL drops exact boards (`35.0% → 31.1%` on `clean50k`) or induces private-code drift (`warm5k_joint`), whereas Best-of-8 reranking against the same frozen reconstructor adds `+5.8` to `+7.8 pp` exact board match — bringing our supervised **0.5B** activation verbalizer to **95.2%** `[94.8, 95.6]` claim precision and **51.2%** `[48.6, 54.0]` exact boards (still below Karvonen's Layer-5 CE probe: `60.9%` exact on the full 10,483-position test split, `58.7%` on the `seed=0` 2k draw, and our `96.9%` ridge caption). Controlled on the same 8 candidates (`seed=0`), Best-of-8 beats `random-of-8` by `+8.8` to `+10.3 pp` exact and per-square `majority-vote-of-8` by `+7.3` to `+8.1 pp` (capturing **79.5%–83.1%** of `oracle-of-8` exact headroom above `random-of-8`, or `68.6%–80.1%` above greedy), and replicates on a disjoint fresh 2,000-position draw (**95.4%** precision / **52.7%** exact; `+6.6 pp` over `majority-of-8` at `46.1%`). Whether these findings generalize beyond this closed-grammar chess testbed or to unsupervised NLA recipes remains open.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/kpis-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/kpis-light.svg">
  <img alt="Headline metrics: 95.2% claim precision, 51.2% exact board, 92.3% verbalizer-side misses, +7.8 pp Best-of-8 test-time selection lift" src="assets/kpis-light.svg" width="100%">
</picture>

---

## Key Findings

Evaluated on **2,000 unseen test positions** drawn from a strict 70/15/15 game-level split of 71,495 White-to-move activations (2,000 Lichess games; 1,000-resample game-clustered 95% bootstrap CIs). Every position is cross-examined across three channels: exact `python-chess` / Stockfish 17.1 ground truth, calibrated linear probes, and the supervised activation verbalizer (plus round-trip reconstructor).

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Use round-trip consistency to select, not optimize</strong><br><br>
      GRPO, Dr. GRPO, and alternating joint RL all trail continuing SFT (<code>clean50k_grpo</code> drops exact boards <code>35.0% → 31.1%</code>), and weak-start joint RL induces <strong>private-code drift</strong> (oracle-truth FVE <code>0.708 → 0.473</code>). By contrast, test-time Best-of-8 against the same frozen reconstructor beats <code>random-of-8</code> by <strong>+8.8 to +10.3 pp</strong> exact and per-square <code>majority-of-8</code> by <strong>+7.3 to +8.1 pp</strong> on <code>seed=0</code> (capturing <strong>79.5%–83.1%</strong> of <code>oracle-of-8</code> exact headroom above <code>random-of-8</code>; <strong>68.6%–80.1%</strong> above greedy), and replicates on a disjoint fresh 2k draw (<code>95.4%</code> / <code>52.7%</code>; <strong>+6.6 pp</strong> over <code>majority-of-8</code>).
    </td>
    <td width="50%" valign="top">
      <strong>02 · Supervised verbalizer accuracy &amp; probe ceiling</strong><br><br>
      Upgraded 0.5B + Best-of-8 reaches <code>95.2%</code> precision / <code>51.2%</code> exact boards, yet still trails Karvonen's <code>60.9%</code> CE probe and our <code>96.9%</code> ridge caption. On baseline errors, <strong>95.6%</strong> name an existing piece near its true square (mean Chebyshev <code>1.78</code> vs. <code>2.92</code> random), and <strong>92.3%</strong> occur where the <code>98.8%</code> CE probe is right; stepping L5 → L4 → L3 raises ridge-wrong error share <code>18.9% → 25.5% → 30.0%</code>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Training recipe vs. confounded scale comparisons</strong><br><br>
      Under 1-epoch LoRA (0.5B → 7B), precision plateaus at 3B (<code>91.9%</code>). Training <strong>0.5B for 3 epochs</strong> (<code>92.9%</code> / <code>41.1%</code>) beats <strong>7B at 1 epoch</strong> (<code>91.9%</code> / <code>39.5%</code>), and upgraded 0.5B matches 1.5B (<code>95.2%</code> / <code>51.2%</code> vs. <code>95.2%</code> / <code>51.1%</code>). Because 3B and 7B were only trained for 1 epoch, this shows 1-epoch LoRA undertrained smaller models rather than establishing scale invariance.
    </td>
    <td width="50%" valign="top">
      <strong>04 · Round-trip FVE is misaligned and pool-sensitive</strong><br><br>
      Even on 100% oracle captions, FVE ranks <code>ar_sft</code> captions (<code>0.671</code> FVE, 95.0% sq acc) above a one-hot linear board ridge (<code>0.531</code> FVE, 96.5% sq acc). An earlier <strong>−0.966</strong> drop upon deleting the trailing period (<code>0.700 → −0.266</code>) traced to last-token pooling fragility in <code>ar_sft</code> and disappeared under masked mean pooling (<code>0.741 → 0.740</code>).
    </td>
  </tr>
</table>

---

## Qualitative Readout

Two unseen late-game test positions decoded by `nla_improved` (**0.5B**) from a single Layer-5 residual vector alone:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readout-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/readout-light.svg">
  <img alt="Qualitative Layer-5 board readouts: G144112 spatial near-miss and G74427 Best-of-8 rescue" src="assets/readout-light.svg" width="100%">
</picture>

---

## Benchmarks

![Subject board decodability by layer and claim precision by game phase](exp/report/figs/fig_layer_phase.png)
![False-claim attribution across L3-L5 dial and backbone scale vs. training upgrades](exp/report/figs/fig_scale_attr.png)
![Round-trip FVE vs. occupied-square fidelity and frozen/joint RL vs. Best-of-8](exp/report/figs/fig_fve_rl.png)

### Headline Summary

| Arm / Instrument | Claim Prec. ↑ | Moved-Piece F1 ↑ | Board Exact ↑ | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Linear probe (L5 ridge / CE) | 96.9% *(ridge cap)* | — | 29.0% / 60.9% | 96.2% / 98.8% per-sq · controls: 67.8% maj, 67.6% shuf, 77.9% rand |
| `clean50k` (0.5B LoRA, 1 ep) | 90.7% `[90.0, 91.4]` | 83.5% | 35.0% | 98.3% token acc · clean post-audit baseline |
| `clean50k_7b` (7B LoRA, 1 ep) | 91.9% `[91.3, 92.6]` | 85.8% | 39.5% | 14× parameters · precision plateaus at 3B (91.9%) |
| `clean50k_3ep` (0.5B LoRA, 3 ep) | 92.9% | 87.4% | 41.1% | Single-factor training length beats 7B at 1 ep |
| `nla_improved` (0.5B MLP, $K=32$, FT, 3 ep) | 93.7% `[93.2, 94.2]` | 88.8% | 43.5% | `1.5B` matches at 93.6% / 43.6% |
| **`nla_improved` + Best-of-8** | **95.2%** `[94.8, 95.6]` | **91.5%** | **51.2%** | **+70.0 pp** vs. constant start on moves 35–60 · `1.5B`: 95.2% / 51.1% |

Full machine-generated metrics: `exp/results/run2000/metrics.json`, `exp/sft/runs/stats_summary.json` *(metrics kept in git; binaries excluded)*.

<details>
<summary><strong>Expand full tables: scale ladder, L3–L4 dial, ablations, RL / drift, FVE, and multi-question readout</strong></summary>

#### 1. Scale Ladder, L3–L4 Dial & Best-of-8 (`2,000` test positions)

| Arm / Reference | Precision ↑ | Recall | Moved-Piece F1 ↑ | Board Exact ↑ | Mat. Acc. ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Constant start position | 37.9% | 52.2% | — | 3.4% | 39.7% |
| Ridge probe caption (96.2% sq) | 96.9% | 90.0% | — | 29.0% | 36.7% |
| `clean50k` (0.5B LoRA, 1 ep) | 90.7% `[90.0, 91.4]` | 90.3% | 83.5% `[82.5, 84.6]` | 35.0% `[32.4, 37.5]` | 65.7% |
| `clean50k_1p5b` (1.5B LoRA, 1 ep) | 90.9% `[90.3, 91.6]` | 90.4% | 83.8% `[83.0, 84.8]` | 34.4% `[32.0, 36.7]` | 69.8% |
| `clean50k_3b` (3B LoRA, 1 ep) | 91.9% `[91.3, 92.5]` | 91.6% | 85.5% `[84.6, 86.5]` | 37.0% `[34.4, 39.7]` | 72.3% |
| `clean50k_7b` (7B LoRA, 1 ep) | 91.9% `[91.3, 92.6]` | 91.8% | 85.8% `[84.8, 86.8]` | 39.5% `[36.7, 42.1]` | 73.4% |
| `clean50k_l4` (0.5B, Layer-4 dial) | 72.2% `[71.0, 73.5]` | 71.6% | 53.6% `[52.5, 54.8]` | 8.5% `[7.4, 9.7]` | 65.0% |
| `clean50k_l3` (0.5B, Layer-3 dial) | 64.7% `[63.2, 66.2]` | 64.6% | 42.3% `[41.1, 43.6]` | 9.8% `[8.6, 11.3]` | 50.9% |
| `clean50k` + Best-of-8 RT rerank | 92.8% `[92.3, 93.4]` | 92.5% | 87.4% `[86.5, 88.3]` | 40.8% `[38.1, 43.4]` | 65.6% |
| `nla_improved` (0.5B MLP, $K=32$, FT, 3 ep) | 93.7% `[93.2, 94.2]` | 93.3% | 88.8% `[88.0, 89.6]` | 43.5% `[40.8, 46.0]` | 75.7% |
| `nla_improved_1p5b` (1.5B MLP, $K=32$, FT, 3 ep) | 93.6% `[93.1, 94.2]` | 93.1% | 88.4% `[87.6, 89.2]` | 43.6% `[40.8, 46.2]` | 75.0% |
| **`nla_improved` + Best-of-8 RT rerank** | **95.2%** `[94.8, 95.6]` | **94.9%** | **91.5%** `[90.8, 92.2]` | **51.2%** `[48.6, 54.0]` | 78.1% |
| **`nla_improved_1p5b` + Best-of-8 RT rerank** | **95.2%** `[94.7, 95.6]` | 94.7% | 91.4% `[90.6, 92.1]` | 51.1% `[48.3, 54.0]` | **78.4%** |

#### 2. Single-Factor Ablations (`0.5B`, 50,205 train rows)

| Arm (change vs. `clean50k`) | Precision | Δ Prec. (95% CI) | Moved-Piece F1 | Board Exact | Mat. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean50k` (Lin $P$, $K=16$, LoRA, 1 ep) | 90.7% | — | 83.5% | 35.0% | 65.7% |
| `clean50k_fullft_1ep` (+Full FT, 1 ep) | 89.3% | −1.36 `[-1.70, -1.05]` | 81.5% | 30.7% | 66.0% |
| `clean50k_mlp_k32` (+MLP+RMSNorm, $K=32$, 1 ep) | 91.3% | +0.58 `[+0.19, +0.94]` | 84.5% | 36.0% | 65.0% |
| `clean50k_3ep` (+3 epochs, Lin $P$, $K=16$, LoRA) | 92.9% | +2.15 `[+1.78, +2.51]` | 87.4% | 41.1% | 72.0% |
| `nla_improved` (0.5B, all combined) | **93.7%** | **+2.98** `[+2.59, +3.40]` | **88.8%** | **43.5%** | **75.7%** |

#### 3. Frozen & Joint Round-Trip RL (800 steps) vs. SFT Continuation & Best-of-8

| Arm | Precision | Recall | Moved-Piece F1 | Board Exact | RT FVE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean50k` (SFT start) | 90.7% | 90.3% | 83.5% | 35.0% | 0.618 |
| `clean50k_grpo` | 90.9% | 90.2% | 83.8% | 31.1% | 0.622 |
| `clean50k_drgrpo` (no std norm) | 90.9% | 90.2% | 84.0% | 31.4% | 0.620 |
| `clean50k_joint` (selects step 0 on val FVE) | 90.7% | 90.3% | 83.5% | 35.0% | 0.647 |
| `clean50k` + Best-of-8 RT rerank | **92.8%** | **92.5%** | **87.4%** | **40.8%** | — |
| `warm5k` (weak SFT start) | 57.3% | 58.7% | 33.6% | 5.3% | 0.052 |
| `warm5k_drgrpo` (frozen recon) | 57.9% | 53.5% | 36.2% | 2.2% | 0.090 |
| `warm5k_joint` (alternating recon) | 58.6% | 56.9% | 34.9% | 4.2% | 0.119 / 0.345* |
| `warm5k_sft_continue` | **59.8%** | **60.1%** | **35.9%** | **6.1%** | 0.110 |

<sub>*Fixed `ar_improved` FVE / co-adapted reconstructor FVE. Under `warm5k_joint`, oracle-truth FVE on the co-adapted reconstructor collapses `0.708 → 0.473` (rebuilt square accuracy `94.9% → 84.3%`).</sub>

#### 4. Multi-Question Readout (Clean 24k: Board, Next Move & Stockfish Eval)

| Arm / Probe Gate | Board Prec. | Board Exact | Move Exact (Dest / Piece) | Eval Acc. |
| :--- | :---: | :---: | :---: | :---: |
| Constant / majority baseline | 37.9% | 3.4% | 3.8% (— / —) | 36.8% |
| Linear probe gate (L5 / L7) | 96.2% / 94.1% | — | 38.3% / 49.0% (64.6% / 78.0% piece) | 64.6% / 62.7% |
| `clean_q_v2_ctrl` (L5, board only) | 86.7% | 23.1% | — | — |
| `clean_q_v2_treat` (L5, all Qs) | 73.4% | 11.2% | 14.6% (18.1% / 53.2%) | 61.9% |
| `clean_q_v2_treat_l7` (L7, fixed norm) | 58.5% | 5.7% | 21.6% (23.2% / 84.7%) | 57.2% |

#### 5. Best-of-8 Controls (`seed=0`) & Disjoint Fresh 2,000-Position Draw (`seed=1`, zero overlap)

| Arm / Split | Selector ($N=8$, $T=0.7$) | Precision ↑ | Moved-Piece F1 ↑ | Board Exact ↑ | Mat. Acc. ↑ | Oracle Ex. Cap. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `clean50k` (`seed=0`) | Greedy / `random-of-8` | 90.7% / 89.4% | 83.5% / 81.3% | 35.0% / 30.6% | 65.7% / 62.4% | — |
| `clean50k` (`seed=0`) | Per-square `majority-of-8` | 92.4% | 85.0% | 33.5% | 57.2% | 22.9% |
| `clean50k` (`seed=0`) | **Best-of-8 (RT recon)** | **92.8%** | **87.4%** | **40.8%** | **65.6%** | **79.5%** |
| `clean50k` (`seed=0`) | `oracle-of-8` (upper bound) | 94.0% | 89.2% | 43.5% | 69.9% | 100% |
| `nla_improved` 0.5B (`seed=0`) | Greedy / `random-of-8` | 93.7% / 93.4% | 88.8% / 88.3% | 43.5% / 42.5% | 75.7% / 73.9% | — |
| `nla_improved` 0.5B (`seed=0`) | Per-square `majority-of-8` | 94.2% | 89.3% | 43.2% | 69.1% | 6.4% |
| `nla_improved` 0.5B (`seed=0`) | **Best-of-8 (RT recon)** | **95.2%** | **91.5%** | **51.2%** | **78.1%** | **80.4%** |
| `nla_improved` 0.5B (`seed=0`) | `oracle-of-8` (upper bound) | 95.9% | 92.4% | 53.4% | 80.4% | 100% |
| `nla_improved_1p5b` (`seed=0`) | Greedy / `random-of-8` / `majority-of-8` | 93.6% / 93.2% / 94.2% | 88.4% / 87.6% / 89.0% | 43.6% / 42.0% / 43.5% | 75.1% / 74.6% / 67.6% | 13.2% (maj) |
| `nla_improved_1p5b` (`seed=0`) | **Best-of-8** / `oracle-of-8` | **95.2%** / 95.9% | **91.4%** / 92.4% | **51.1%** / 53.0% | **78.4%** / 80.6% | **83.1%** |
| `clean50k` (fresh 2k) | Greedy | 91.1% `[90.4, 91.8]` | 84.4% | 35.5% `[32.8, 38.2]` | 67.3% | — |
| `nla_improved` 0.5B (fresh 2k) | Greedy | 94.0% `[93.4, 94.4]` | 89.3% | 46.1% `[43.3, 49.0]` | 77.8% | — |
| **`nla_improved` 0.5B (fresh 2k)** | **Best-of-8** *(rand / maj / oracle)* | **95.4%** *(93.5 / 94.5 / 96.1)* | **91.9%** | **52.7%** *(44.5 / 46.1 / 55.6)* | **79.7%** | **74.0%** |
| `nla_improved_1p5b` (fresh 2k) | **Best-of-8** *(rand / maj / oracle)* | **95.3%** *(93.4 / 94.5 / 96.0)* | **91.5%** | **51.1%** *(43.0 / 45.0 / 53.4)* | **79.5%** | **77.5%** |

</details>

---

## Scope, Controls & Related Work

- **Supervised verbalizer vs. unsupervised NLA:** Unlike an unsupervised Natural Language Autoencoder trained solely through the round trip, our SFT and upgraded verbalizer arms are **supervised activation verbalizers** trained on deterministic `python-chess` captions; only our GRPO, Dr. GRPO, and alternating joint runs optimize the round-trip objective directly.
- **No improvement over linear probes in this grammar:** The closed 64-square template shows where activation verbalizers fail and where test-time search helps, rather than beating linear probes directly on accuracy (`51.2%–52.7%` exact vs. Karvonen's CE probe at `60.9%` on the full 10,483-position test split, `58.7%` on `seed=0`, and `60.0%` on `fresh2k`; `95.2%–95.4%` precision vs. `96.9%–97.2%` ridge caption).
- **Best-of-8 controls, disjoint re-score & remaining variance:** `job9_bo8_controls_fresh.sbatch` confirmed that Best-of-8 outperforms both `random-of-8` (`+8.8` to `+10.3 pp` exact on `seed=0`) and per-square `majority-vote-of-8` (`+7.3` to `+8.1 pp` exact on `seed=0`, `+6.6 pp` on `fresh2k` `52.7%` vs. `46.1%`; per-square voting drops displaced pieces to `BLANK`, lowering material accuracy `−6.7` to `−8.5 pp`), capturing `79.5%–83.1%` of `oracle-of-8` exact headroom above `random-of-8` (`68.6%–80.1%` above greedy) without labels. Re-evaluating on 2,000 strictly disjoint held-out test positions (`seed=1`, zero position overlap with `seed=0`) confirms every headline gain (`95.4%` prec / `52.7%` exact on 0.5B + Bo8), ruling out `seed=0` position overfitting; those positions still come from the same 300 held-out test games, and single training-seed variance remains unmeasured (1–3 pp margins across close arms should be read cautiously).
- **Related work:** Concurrent work investigates exact-ground-truth NLA sandboxes and co-adapted private codes ([Dingeto, arXiv:2607.20379](https://arxiv.org/abs/2607.20379)), sufficiency vs. descriptive faithfulness ([Šekrst & Geld, arXiv:2610.32691](https://arxiv.org/abs/2610.32691)), and generative-vs-discriminative identification gaps ([Denamganaï, arXiv:2610.18727](https://arxiv.org/abs/2610.18727)). Within that context, Craniotomy's distinct elements are auditing `chess-GPT` with dual exact/probe instrumentation, the L3–L5 intervention dial, spatial near-miss characterization, and contrasting RL vs. test-time Best-of-8 round-trip consistency.

---

## Engineering Audit

> [!WARNING]
> **Midterm results withdrawn:** A pre-December audit uncovered five bugs that invalidated earlier runs (including the 67.0%–67.5% midterm headline). All affected arms were withdrawn and re-run cleanly.

| Withdrawn Result | Root Cause (`file`) | Clean Replacement |
| :--- | :--- | :--- |
| Original 50k headline (`67.0%–67.5%`) | 0.48 ep, `EOS` placed after right-pad causing repeat loops, union-of-loops scoring (`exp/sft/train.py`) | `clean50k`: **90.7%** `[90.0, 91.4]` |
| Early 0.5B–7B scale ladder | `OneCycleLR` sized in micro-batches while stepped per optimizer step, leaving `accum=4` runs unannealed (`train.py`, `recon.py`) | `clean50k_{0.5,1.5,3,7}b`: **90.7–91.9%** |
| Early GRPO (`FVE −1.164`) | Period-stripped reward on last-token pooling (`rl.py`, `recon.py`) + frozen LoRA default in `PeftModel.from_pretrained` (`model.py`, `rl.py`) | `clean50k_{grpo,drgrpo,joint}` / `warm5k_*` |
| Early Layer-7 question arm (`38.8%`) | Loaded Layer-5 `norm_stats.npz` (mean `0.235` vs. L7 `0.610`) and L5 `test_eval.npz` (`make_captions_v2.py`, `verify_v2.py`) | `clean_q_v2_treat_l7`: **58.5%** board, **21.6%** move |

---

## Reproduce

### 1. Environment & external assets

```bash
pip install -r requirements.txt
python exp/download_assets.py
```

`exp/download_assets.py` fetches Karvonen's subject artifacts into gitignored locations:
- [`adamkarvonen/chess_llm_interpretability`](https://github.com/adamkarvonen/chess_llm_interpretability) → `repo/` (`models/meta.pkl` character vocabulary and the released Layer-5 CE probe `linear_probes/saved_probes/tf_lens_lichess_8layers_ckpt_no_optimizer_chess_piece_probe_layer_5.pth`)
- [`adamkarvonen/chess_llms`](https://huggingface.co/adamkarvonen/chess_llms) → `exp/data/ckpt8.pt` (`lichess_8layers_ckpt_no_optimizer.pt`) and `exp/data/randominit8.pt`
- [`adamkarvonen/chess_games`](https://huggingface.co/datasets/adamkarvonen/chess_games) → `exp/data/raw/lichess_100mb.csv` (`lichess_100mb.zip`)

All scripts resolve paths via [`exp/paths.py`](exp/paths.py) (overridable with `CRANIOTOMY_DATA_DIR`, `CRANIOTOMY_RESULTS_DIR`, `KARVONEN_REPO_DIR`, and `STOCKFISH_BIN`). Verbalizer/reconstructor runs fetch `Qwen/Qwen2.5-{0.5,1.5,3,7}B-Instruct` from HuggingFace on first use; `exp/harvest_labels.py --part sf` expects a Stockfish binary on `PATH` or `STOCKFISH_BIN`.

### 2. Pipeline

| Stage | Command |
| :--- | :--- |
| Subject harvest (2,000 games, CPU ~15 min) | `python exp/run_experiment.py --n 2000` |
| Probe analysis (single test pass, asserts) | `python exp/analyze.py` |
| Random-init control | `python exp/run_experiment.py --n 2000 --out exp/results/run_randominit --ckpt exp/data/randominit8.pt` + `python exp/analyze.py --run exp/results/run_randominit --no-released` |
| Board captions (Layer 5, SFT dataset) | `cd exp/sft && python make_captions.py` |
| Multi-question captions (board / move / Stockfish) | `python exp/harvest_labels.py --part subject` + `--part sf` then `cd exp/sft && python make_captions_v2.py` |
| Verbalizer SFT / Reconstructor / RL (GPU) | `train.py`, `recon.py`, `rl.py` — full Slurm matrix in `exp/sft/cluster/job{1..9}_*.sbatch` |
| Ground-truth verification & attribution | `cd exp/sft && python gen_verify.py --ckpt runs/clean50k/best --out runs/clean50k/verify.json --save_claims runs/clean50k/claims.jsonl` *(and `verify_v2.py` for multi-question runs)* |
| Best-of-8 controls & fresh disjoint draw | `cd exp/sft && python gen_verify.py --ckpt runs/nla_improved/best --recon_ckpt runs/ar_improved/best --rerank_n 8 --out runs/nla_improved/verify_rerank8_controls.json --save_controls_claims_dir runs/nla_improved --n 2000 --seed 0` and `--exclude_seed 0 --exclude_n 2000 --seed 1 --n 2000` *(see `job9_bo8_controls_fresh.sbatch`)* |
| Game-clustered 95% CIs & paired diffs | `python exp/sft/stats_eval.py` *(writes `exp/sft/runs/stats_summary.json`)* |
| Figures, README assets, & report | `python exp/report/make_final_figs.py`; `python exp/report/make_readme_assets.py`; `cd exp/report && tectonic -X compile final.tex` |

Binaries (checkpoints, activations, raw datasets, probes, venvs) are gitignored — only lightweight JSON metrics, curves, figures, and reports are tracked, and the commands above regenerate all binaries from Karvonen's released subject and the Lichess corpus. [`exp/report/final.pdf`](exp/report/final.pdf) (source: [`exp/report/final.tex`](exp/report/final.tex)) is the final report; [`exp/report/midreport.pdf`](exp/report/midreport.pdf) is the earlier milestone submission; [`proposal/`](proposal/) holds the accepted proposal and glossary; [`docs/adr/`](docs/adr/0001-verification-scope-and-capacity-gates.md) holds the ADR.

---

<p align="center">
  <sub><em>Reported metrics, figures, and README assets are generated by script from <code>metrics.json</code> and <code>stats_summary.json</code> — no hand-typed numbers. Licensed under the <a href="LICENSE">MIT License</a>.</em></sub>
</p>
