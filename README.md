<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img alt="Craniotomy — Validating the Faithfulness of Natural Language Autoencoders under Known Ground Truth" src="assets/hero-light.svg" width="100%">
</picture>

<p align="center">
  <a href="exp/report/final.pdf"><strong>Final Report (PDF)</strong></a> &nbsp;·&nbsp;
  <a href="#key-findings">Findings</a> &nbsp;·&nbsp;
  <a href="#qualitative-readout">Board Readouts</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#engineering-audit">5-Bug Audit</a> &nbsp;·&nbsp;
  <a href="#pipeline">Reproduce</a> &nbsp;·&nbsp;
  <a href="proposal/">Proposal &amp; ADR</a>
</p>

<br>

> [!IMPORTANT]
> **Core result:** A properly trained **0.5B** Natural Language Autoencoder reads **95.2%** `[94.8, 95.6]` accurate board claims and **51.2%** `[48.6, 54.0]` exact full boards from a single 512-d Layer-5 residual vector of Karvonen's 25.7M `chess-GPT` — with zero move tokens in context. Small-model NLA failures in prior replications (and our own withdrawn 67.5% midterm baseline) trace to training recipes and pooling bugs, not backbone size.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/kpis-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/kpis-light.svg">
  <img alt="Headline metrics: 95.2% claim precision, 51.2% exact board, 92.3% verbalizer-side misses, -0.966 FVE period cliff" src="assets/kpis-light.svg" width="100%">
</picture>

---

## Key Findings

Evaluated on **2,000 unseen test positions** drawn from a strict 70/15/15 game-level split of 71,495 White-to-move activations (2,000 Lichess games; 1,000-resample game-clustered 95% bootstrap CIs). Every position is cross-examined across three channels: exact `python-chess` / Stockfish 17.1 ground truth, calibrated linear probes, and the NLA verbalizer.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Training recipe beats 14× backbone scale</strong><br><br>
      Under 1-epoch LoRA (0.5B → 7B), precision plateaus at 3B (<code>91.9%</code>). Training <strong>0.5B for 3 epochs</strong> (<code>92.9%</code> prec / <code>41.1%</code> exact) beats <strong>7B at 1 epoch</strong> (<code>91.9%</code> / <code>39.5%</code>). Upgrading to an MLP+RMSNorm projector (<i>K</i>=32, 3-ep full FT) + Best-of-8 pushes 0.5B to <code>95.2%</code> / <code>51.2%</code> — identical to upgraded 1.5B (<code>95.2%</code> / <code>51.1%</code>).
    </td>
    <td width="50%" valign="top">
      <strong>02 · Errors are spatial near-misses, tracked by L3–L5</strong><br><br>
      <strong>95.6%</strong> of baseline errors name an existing piece near its true square (mean Chebyshev distance <code>1.78</code> vs. <code>2.92</code> random; 57.9% within 1 square), and <strong>92.3%</strong> occur where Karvonen's 98.8% CE probe is correct. Stepping down the <strong>L5 → L4 → L3</strong> dial raises ridge probe-wrong error share monotonically: <code>18.9% → 25.5% → 30.0%</code>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Round-trip FVE is misaligned and brittle</strong><br><br>
      Even on 100% oracle captions, FVE ranks <code>ar_sft</code> captions (<code>0.671</code> FVE, 95.0% sq acc) above a one-hot linear board ridge (<code>0.531</code> FVE, 96.5% sq acc). Deleting the trailing period collapses last-token FVE by <strong>−0.966</strong> (<code>0.700 → −0.266</code>); masked mean pooling fixes the cliff (<code>0.741 → 0.740</code>).
    </td>
    <td width="50%" valign="top">
      <strong>04 · Best-of-8 search beats frozen &amp; joint RL</strong><br><br>
      GRPO, Dr. GRPO, and alternating joint RL all trail continuing SFT. Weak-start joint RL (<code>warm5k_joint</code>) induces <strong>private-code drift</strong>: self-FVE climbs to <code>0.345</code> while oracle-truth FVE collapses <code>0.708 → 0.473</code>. Test-time Best-of-8 against a frozen reconstructor adds <strong>+5.8 to +7.8 pp</strong> exact board match without an oracle.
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

</details>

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

## Pipeline

| Stage | Command (under `exp/` or `exp/sft/`) |
| :--- | :--- |
| Subject harvest (2,000 games, CPU ~15 min) | `python run_experiment.py --n 2000 --out results/run2000` |
| Probe analysis (single test pass, asserts) | `python analyze.py --run results/run2000` |
| Random-init control | `... --ckpt data/randominit8.pt` + `analyze.py --no-released` |
| Closed-register captions (board / move / Stockfish) | `cd exp/sft && python make_captions_v2.py` |
| Verbalizer SFT / Reconstructor / RL (GPU) | `train.py`, `recon.py`, `rl.py` — full Slurm matrix in `exp/sft/cluster/job{1..8}_*.sbatch` |
| Ground-truth verification & attribution | `python exp/sft/verify_v2.py` |
| Game-clustered 95% CIs & paired diffs | `python exp/sft/stats_eval.py` *(writes `exp/sft/runs/stats_summary.json`)* |
| Figures, README assets, & report | `python exp/report/make_final_figs.py`; `python exp/report/make_readme_assets.py`; `tectonic` |

Binaries (checkpoints, activations, datasets, venvs) are gitignored — everything above regenerates them from the Karvonen-released subject and the Lichess corpus. `exp/report/final.pdf` is the final report; `exp/report/midreport.pdf` is the earlier milestone submission; `proposal/` holds the accepted proposal and ADR.

---

<p align="center">
  <sub><em>Reported metrics, figures, and README assets are generated by script from <code>metrics.json</code> and <code>stats_summary.json</code> — no hand-typed numbers.</em></sub>
</p>
