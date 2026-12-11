# Baseline architecture and controlled protocol

Checked against [SETransformer, Sections 3.3–3.7 and Table 1](https://arxiv.org/html/2505.19369v1). No author implementation was located in the paper links and searched repositories.

The baseline uses projection width 128, two standard post-LN encoder layers, four attention heads, SE reduction 16 (128 → 8 → 128), and tanh attention pooling hidden width 64. It has no CNN or explicit positional encoding. Standard encoder residual connections remain.

FFN width 512 and encoder dropout 0.1 are documented choices because they are not specified in the source. Its head has 18 outputs for this study. The source describes 18 activities while listing six classifier outputs; we do not claim exact reproduction of the published score.

The new WISDM controlled comparison uses the original **full-v2 training recipe** and the same corrected within-person raw-block dataset for every architecture. It is an architecture comparison under a common pipeline, not a claim to replicate the source paper’s separate optimizer/split configuration. The proposed full model and five component removals retain the original architecture.

Version 2 restores the user’s original known-participant experiment while excluding shared raw samples across evaluation partitions. All nine notebooks now share one runner and write to a fresh `HAR_original_scope_v2` study. Older unseen-person and mixed-source checkpoints remain preserved, but cannot initialize or count as results of this new split.
