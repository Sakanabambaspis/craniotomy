# GLOSSARY — Toy NLA project

Canonical vocabulary for the proposal, mid-report, and final report. Use
these terms; don't drift to synonyms.

| Term | Meaning |
|---|---|
| **subject model** | The network being verbalized: the chess-GPT (Karvonen-released checkpoint, plus our own from-scratch arm). Never called "the model" unqualified — the verbalizer is also a model. |
| **verbalizer (AV)** | Activation → text. Arm 1: from-scratch caption decoder (narrow register). Arm 2: general LM (Qwen2.5, LoRA) with soft-token conditioning. |
| **reconstructor (AR)** | Text → activation, with a linear readout back to the activation dimension. |
| **probe reading** | What a linear probe decodes from an activation. An *instrument with a reported error bar*, never an oracle. |
| **board truth** | Ground state from the game record via python-chess. The only oracle in the project. |
| **inherited error** | Description wrong AND probe reading wrong: the verbalizer faithfully reported the subject's wrong internal belief. |
| **verbalizer hallucination** | Description wrong while the probe reading is right: the verbalizer misread a correct representation. |
| **fabrication** | A false positive: asserting what is not so. The hallucination proper. |
| **omission** | A false negative: failing to state what is so. The signature of limited readout. |
| **assertion precision** | Trustworthiness of asserted claims in free-form descriptions. The hallucination metric. |
| **forced-choice interrogative mode** | Fixed-question evaluation where "empty" answers are denials; the only mode defining the full TP/FP/FN/TN table. |
| **readout-limited** | The diagnosis when capacity gates fail: recall collapses while precision holds. A finding, not a failure. |
| **channel test** | Gate A: reconstruct activations from probe-written captions alone. Tests whether the caption register can carry the information, before any verbalizer training. |
| **warm-start test** | Gate B: supervised caption accuracy of the verbalizer on probe captions. Measures whether this LM can read this vector. |
| **claim-verified square** | A square where the probe's prediction is correct *and* its confidence ≥ τ, with τ calibrated on held-out validation games to a target precision (99%, 99.9%). The primary verification unit; a verbalizer claim about one square is checkable here. Coverage = share of square-claims verifiable at the target precision. |
| **board-verified position** | A position where all 64 squares are predicted correctly (secondary, stricter unit; no confidence gate). Verbalizer error attribution is one-sided and valid only on verified units. |
| **unverified fraction** | Share of description content that is not a world-state claim (strategy, intent, commentary). Counted, never graded. |
| **probe-rich position** | Positions at the best-probed layer whose relevant square-claims are claim-verified — the only positions we verbalize. |
| **dial** | The controlled variation of subject representation quality (layer, training checkpoint) used to plot description accuracy against probe accuracy. |
