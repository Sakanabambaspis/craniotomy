# Computing resources and measured training speed

Timings below are measured on this project's own runs (Dec 2026), not vendor numbers.
The short version: one RTX 3090 trains the whole experiment in hours, so compute is not
the constraint — review and writing are.

## What we have

| Resource | Spec | Used for |
|---|---|---|
| Research cluster node | 1 × RTX 3090 (24 GB), 4 CPU cores, partition `gpu_8h`/`gpu_24h`/`gpu_72h`, `--mem=0` (nodes misreport RAM) | all model training, generation and evaluation |
| Storage `/research/d7` | 140 TB volume, ~53 TB free | datasets, activations, checkpoints, HF cache |
| Local laptop | Ryzen 5 PRO 5650U (6C/12T), 13 GB RAM, no CUDA GPU (torch CPU build) | scoring, plotting, deck construction; no training |

The cluster charges one GPU per job, even for CPU-only work, and gives four cores per
job. Several jobs can run at once on different nodes, which is how the arms were
parallelised. Code goes up with `tar cf - … | ssh … 'tar xf - -C …'` (rsync fails on this
host); the HF cache lives under `/research/d7/…/craniotomy/hf`, so model loads do not
touch the network.

## Measured throughput (0.5B verbalizer, LoRA r32, RTX 3090)

| Task | Config | Wall time | Rate |
|---|---|---|---|
| SFT, one full epoch of 50,205 rows | bs 8, accum 1, 6,276 steps | **17 min** | 0.16 s/step ≈ 49 sequences/s |
| SFT, 24k-row arm | bs 8, accum 4, 3,000 steps | 9.4 min | 0.19 s/step |
| Reconstructor SFT | bs 16, 3,000 steps | 16 min | 0.32 s/step |
| GRPO, round-trip reward | bs 4 × 8 samples, 800 steps, eval 512 rows every 100 | **79 min** | 5.9 s/step ≈ 5.4 sampled captions/s |
| Matched SFT-continue control | bs 4, 800 steps | 12.6 min | 0.95 s/step |
| Verification or round-trip evaluation, 2,000 positions | greedy, ≤140 new tokens; 3 text sources for the round trip | ~7 min per pass (six passes in the cycle averaged 423 s) | ~0.2 s/position |
| **Full clean cycle** (SFT + verify + gate + GRPO + control + 3 verifies + 3 round trips) | — | **2 h 31 min** | cluster job 35371 |

Larger verbalizers, same 3,000-step budget, same 24 GB card: 1.5B 17 min, 3B 27 min,
7B 35 min. Those wall times are not comparable per sample — the bigger rungs used smaller
micro-batches with gradient accumulation, which is one reason the scale ladder was
withdrawn from the results.

## Rules of thumb

- **Supervised training** is cheap: one epoch over 50k positions is a coffee break.
- **Sampling dominates RL.** A GRPO step costs about 5.9 s, of which most is generating
  32 captions and decoding them through the reconstructor; a supervised step on the same
  data costs 0.95 s. Budget RL as `steps × bs × group × 0.18 s` per caption.
- **Every evaluation is itself a generation pass.** 2,000 positions ≈ 7 min; the RL
  checkpoint sweep (512 rows every 100 steps, 8 times) is a visible fraction of an hour.
- **A full experiment is 2–3 GPU-hours.** Three arms in parallel fit inside one `gpu_8h`
  allocation; `gpu_24h` is only needed for multi-seed sweeps or 3B+ verbalizers.

## Limits worth remembering

- 24 GB fits 0.5B LoRA at batch 8 comfortably; 3B and 7B need gradient checkpointing and
  small micro-batches with accumulation, which is why their steps look deceptively cheap.
- `--mem=0` is mandatory — the nodes report 1 MB of RAM to Slurm and any explicit request
  is rejected.
- Jobs are killed at the partition wall time with no checkpoint resume in the trainers;
  the pipeline is therefore split into chained stages rather than one long job.
- Generation is the throughput ceiling: 140 tokens per caption at ~600 tokens/s. Longer
  captions or free-form registers would cost proportionally more.
