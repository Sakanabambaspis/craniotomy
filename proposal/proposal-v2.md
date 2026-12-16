# Craniotomy: Validating the Faithfulness of Natural Language Autoencoders under Known Ground Truth

AIST4010/ESTR4140 Foundation of Applied Deep Learning — Project Proposal
[Fall 2026] · [YANG Wenyu] · Solo project

## Summary

Natural Language Autoencoders (NLAs) recently surfaced as a new interpretability method for deep learning models. The method takes direct input from a neural network's hidden layer activation and converts it into natural-language description and back. This is achieved by using the activation vector directly as an input vector for a transformer auto-encoder. However, their outputs have only been evaluated using round-trip reconstruction fidelity: by converting the language output back into an activation vector, meaning they have never been tested against any ground truth. This project aims to validate this method, at a small scale, on a chess-playing transformer with strictly verifiable board states, by comparing the NLA output with ground truth. False claims can be deconstructed into errors inherited from the subject model, and NLA hallucinations. We can distinguish the two using linear probes and subject-model decisions; engine evaluation may verify further claim types if time permits. 

## 1. Problem and motivation 

Deployed neural networks are growing in scale. Their internal computations are still opaque. The tools used to audit their inner worlds matter just as much as the ones used in their training. NLA provides a natural language medium that is human-readable, which motivates the development of this interpretability method.

Relevant studies have developed a ladder of instruments, each answering more than the last. Linear probes (Alain and Bengio 2016) produce classifiers that read hypothesized features from the activation, but they are limited to answering questions that we actively probe — a limitation detailed by Belinkov (2022). Sparse autoencoders (Bricken et al. 2023) tackle this by decomposing activations down to learned feature directions using unsupervised learning. Yet, the result is purely numerical. Attribution graphs (Ameisen et al. 2025) trace the interaction of features across layers. Natural Language Autoencoders (Fraser-Taliente et al. 2026) is the first end-to-end method to translate intermediate activations into human-readable natural language, with the language itself as the bottleneck. It has 2 parts. The verbalizer translates activations into text, and the reconstructor rebuilds the activation using text. They are jointly trained. The generated text is deemed good if the round-trip is closed, meaning the reconstructor faithfully reproduces the input activation. The training code and weights of NLA models are released, and other reimplementations exist (e.g., nla-kth). At the same time, game-playing models such as chess transformers are established to produce decodable internal worlds, such as board state in Othello (Li et al. 2023), and linearly decodable board state and even player skill in chess (Karvonen 2024).

However, NLAs have only been trained on language models that have no ground truths to compare to their internal states. Existing evaluations only use round-trip fidelity. The original paper acknowledges this problem, and whether the generated descriptions are faithful has never been verified. 

This project experiments with the assumptions that are verifiable. We take a chess-GPT that naturally operates with verifiable features, such as board state, the next move output token, and engine-verifiable strategy, and compare them with the NLA-generated descriptions to verify their truthfulness. Through cross-comparison, we can learn whether the error belongs to the chess-GPT model or the NLA.

I expect the project to produce: 
1. A measurement of the NLA description's truthfulness by comparing to ground truth, distinguishing between the model inventing things and missing things.
2. Distinguishing subject model failure vs NLA failure
3. Measures how big the NLA model has to be, compared to the subject model, before it can output trustworthy descriptions
4. A step-by-step recipe for reproducing the study

## 2. Method

### Subject model

A chess-playing transformer model, taken from MIT-licensed checkpoints released with Karvonen (2024). An 8-layer model trained on real chess games. We then train our own chess models using the same training data to observe how the internal board picture develops during the training phase. This is useful as a well-trained chess model is almost correct all the time, which starves us of subject model failure cases.

### Linear probes

A small classifier learns to read how the model interprets each square of the board directly from its internal activations. This gives us a reading of the model's internal state, which can itself be checked against the board from the game record.

### The NLA, and the required parameter size

Evidence already suggests small models cannot reliably translate internal signals: a 2B model is around 8% correct, compared to a 2.5% baseline (DeLeeuw 2026). We treat it as a hyperparameter we need to figure out. We train models of various sizes. A small model that guarantees the study can be completed, and a larger one that is the real workhorse. Trained from a general-purpose language model (Qwen 0.5B, upgradeable to 1.5B/3B/7B if necessary), using the same round-trip method. 

Because the verbalizer begins in a state that does not know what to say, a phase of supervised warm-up training comes before the round-trip. The correct text is generated mechanically from the game record, and the verbalizer is trained to produce this text from the activation. This will be used as a test to verify whether a parameter size is enough to complete the verbalization task.

## 3. Resources

Game data will be collected from Lichess records — free, with comprehensive information on the game. Verification will be done through the open chess library python-chess. A chess engine (Stockfish) is only used at a later stage, if we get to verifying the reasoning. The verbalizer will be trained from an open-source 0.5B model, increased to up to 7B if necessary. Should the training reach the course cluster's limit, free Kaggle GPUs will be used as a fallback. 

## 4. Evaluation plan

To figure out "when a description is wrong, whose fault is it?" The probe will tell us what the internal signal contained. Wrong description plus wrong probe means the model made the mistake and the verbalizer faithfully reproduced it, while if only the description is wrong then it probably hallucinated. This way we can track whether the descriptions are faithful or they invented something that never existed. The comparison is three-way: the game record gives the true board, the probe reads the model's internal state, and the description is the NLA's claim.

There are different kinds of errors. Inventing is when the verbalizer describes something that never existed. Silence is when the verbalizer fails to catch something that happened. We also measure how often the verbalizer lies, and how much of the board information survives into the verbalizer.

Verbalizer claims can also be checked against the actual subject-model output. The verbalizer may make a statement about the subject model's next move, and it can be checked against the actual output to verify its correctness.

However, there are areas that are not verifiable. For example, the verbalizer might output "black is winning", and the statement is false. Yet we will have no way of knowing whether this is a subject-model or verbalizer hallucination. These forms of statement are out of the scope of this project. 

## 5. Milestones

1. Subject models and probes (by Nov 5 mid-report)
2. Verification of required NLA model size
3. NLA training (by Dec 2–3 presentations)
4. Final verification (by Dec 10 final report)

## 6. Risks and problems

Verbalizer capacity is the risk. Existing studies have demonstrated this. A 2B model sits above pure chance but is far from being useful (DeLeeuw 2026). The chess models are significantly smaller than conventional language models, so verification is still needed.

The round-trip training might simply fail to converge to anything useful. However, the aim of the study is proving a method to verify the truthfulness of a given NLA, and not producing an effective NLA. So a low fidelity, though not desired, is acceptable.

Also, the field moves fast. NLA was proposed only 5 months ago, and new studies that might completely change our understanding of NLAs might come out at any time.

## References

- Fraser-Taliente, K., Kantamneni, S., Ong, E., et al. *Natural Language
  Autoencoders Produce Unsupervised Explanations of LLM Activations.*
  Transformer Circuits Thread, May 2026.
  https://transformer-circuits.pub/2026/nla/index.html (training code and
  open-weight NLA models released).
- DeLeeuw, C. *Activation Verbalizer for Gemma-4-E2B (Natural Language
  Autoencoder, layer-23 residual)* — small-scale readout evaluation:
  2B base, 4-bit, LoRA rank 80; document retrieval 0.081 vs 0.025 chance.
  HuggingFace model card Solshine/gemma-4-e2b-nla-L23-av-priordev-wd3-20k,
  2026.
- Karvonen, A. *Emergent World Models and Latent Variable Estimation in
  Chess-Playing Language Models.* COLM 2024, arXiv:2403.15498. Code:
  github.com/adamkarvonen/chess_llm_interpretability; checkpoints
  huggingface.co/adamkarvonen/chess_llms; data
  huggingface.co/datasets/adamkarvonen/chess_games.
- Li, K., Hopkins, A.K., Bau, D., Viégas, F., Pfister, H., and Wattenberg,
  M. *Emergent World Representations: Exploring a Sequence Model Trained on
  a Synthetic Task.* ICLR 2023, arXiv:2210.13382.
- Ameisen, E., et al. *Circuit Tracing: Revealing Computational Graphs in
  Language Models.* Transformer Circuits Thread, 2025.
  https://transformer-circuits.pub/2025/attribution-graphs/methods.html
  (companion: Lindsey, J., et al., *On the Biology of a Large Language
  Model*, same thread).
- Bricken, T., et al. *Towards Monosemanticity: Decomposing Language Models
  with Dictionary Learning.* Transformer Circuits Thread, 2023.
  https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Alain, G., and Bengio, Y. *Understanding Intermediate Layers Using Linear
  Classifier Probes.* ICLR 2017 workshop track, arXiv:1610.01644.
- Belinkov, Y. *Probing Classifiers: Promises, Shortcomings, and Advances.*
  Computational Linguistics 48(1):207–219, 2022.
- mohamedibrahim26. *Natural Language Autoencoders on a Small Open Model*
  (nla-kth). github.com/mohamedibrahim26/nla-kth, 2026 (mechanics
  precedent; its reported fidelity is low — verbalizer capacity is exactly
  what the supervised warm-up test in §2 measures).

