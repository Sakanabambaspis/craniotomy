# ADR 0001: Verification scope and capacity gates

**Status**: Accepted 2026-10-15 (project proposal day).

## Context

Solo AIST4010 project: toy-scale faithfulness study of Natural Language
Autoencoders (NLA) on a chess-GPT subject. Three design pressures shaped
this decision: (1) a full claim-taxonomy evaluation (world-state +
belief/prediction + causal process claims) is too much for one student in
six weeks; (2) community evidence says small-model activation readout is
unreliable — a 2B LoRA verbalizer retrieves source documents at 0.081 vs
0.025 chance (DeLeeuw 2026), and the 0.5B nla-kth reimplementation reports
FVE ≈ 3% — so verbalizer capacity can confound any hallucination
measurement; (3) the instructor's guidance rewards a clear question and
sound analysis over performance, with negative or mixed results acceptable.

## Decision

1. **Verification scope = the mechanically referee-able claims, in two
   families.** Core: (a) world-state claims (occupancy, side to move,
   material), verified against python-chess ground truth with the linear
   probe as instrument and stratifier; (b) prediction claims, verified
   against the subject's own next-move distribution (no probe involved).
   Stretch: engine (Stockfish) labels for tactical/evaluation claims.
   Strategy and intent commentary is counted as an unverified fraction,
   never graded. Causal/process claims are out of scope (future work).
2. **Capacity is a measured variable, not an assumption.** Two gates
   precede any RL: a channel test (reconstruction from probe-written
   captions) and a warm-start test (supervised caption accuracy). The
   verbalizer is two-arm: a from-scratch narrow-register caption decoder
   (capacity guaranteed by construction; carries the verification analysis
   regardless) and the general-LM NLA proper (Qwen 0.5B → 1.5B → 3B → 7B,
   escalating only on gate evidence). Verbalization targets are restricted
   to probe-rich positions.
3. **Error reporting uses the full confusion apparatus.** Fabrications
   (false positives) and omissions (false negatives) are reported
   separately: precision is the hallucination metric, recall the capacity
   metric. Free-form descriptions are scored for assertion precision only
   (silence is not a denial); a forced-choice interrogative mode defines
   the complete TP/FP/FN/TN table. All tables are stratified by probe
   correctness. Hallucination claims are conditional on the gates passing;
   otherwise the diagnosis is "readout-limited at this scale" — a finding,
   not a failure.

## Alternatives rejected

- **Probe-only scope** — weaker headline; collapses into "we verified what
  the probe already reads."
- **Full taxonomy (T1+T2+T3 first-class)** — too much for solo; the
  taxonomy survives as analysis vocabulary, not workload.
- **T2-first ordering** — depends on the NLA working before anything is
  measurable; loses the probe-guaranteed mid-report.
- **Assume 0.5B suffices** (nla-kth precedent at face value) — the
  precedent demonstrates mechanics, not readout; confounds capacity with
  hallucination.

## Consequences

The mid-term report (Nov 5) is probe-guaranteed and independent of NLA
success. A partial or under-converged NLA still yields a reportable
methodology proof with measured fidelity. Headline claims are conditional
on gates, which is more honest and more defensible under the course's
results-honesty lens. Cost: the headline is narrower than the full
taxonomy would have been.

## Revisit trigger

If both capacity gates pass early with schedule remaining, promote
engine-label (T2) verification to core. If subject probes saturate
trivially, consider a richer subject or an SAE-expanded caption register.
