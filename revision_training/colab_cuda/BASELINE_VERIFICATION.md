# Baseline verification and correction

Checked the primary [SETransformer paper, Sections 3.3–3.7 and Table 1](https://arxiv.org/html/2505.19369v1). An author implementation was not located in its links or the searched GitHub repositories. The unrelated SeTransformer code-comment-generation repositories are not this HAR model.

| Component | Previous notebook 01 | Corrected notebook 01 |
|---|---|---|
| Projection width | 64 | 128 |
| Transformer layers / heads | 2 / 4 | 2 / 4 |
| SE reduction | 4 | 16 (128 → 8 → 128) |
| Attention pooling | Single linear scorer | 128 → 64 → 1, tanh, softmax weights |
| Encoder residuals / norm | Standard internal residuals, post-LN | Retained |
| Positional encoding / CNN | None | None |

The corrected choices match the stated architectural dimensions. FFN width 512 and encoder dropout 0.1 are explicit implementation assumptions because the paper does not specify them. The head has 18 outputs for this WISDM study; the source describes 18 activities but lists six outputs, so copying its reported score is not reproducible from that description alone.

This is an architecture adaptation under our common evaluation protocol, **not an exact reproduction of 84.68%**. Source training uses Adam, 65 epochs, batch 64, and an 80/20 split; our matched study retains AdamW, up to 100 epochs, batch 32, augmentation, and isolated train/validation/test subjects. These deliberate protocol differences apply to comparisons and must be disclosed.

## Existing work

Only baseline training needs to restart. The corrected notebook uses `baseline_corrected_v2` in its result directory so old baseline checkpoints cannot be resumed or overwritten. The other eight notebooks retain their original embedded source and can continue/resume. The approved hash policy explicitly accepts their old source and the corrected source for unchanged variants, while rejecting the old baseline. The collector does not accept arbitrary different versions.

If old baseline result folders already exist, keep them outside the final combined-study root as an archive. The collector rejects them rather than silently treating them as corrected results.

CPU checks compare identical initialization, training-mode outputs, and gradients for all seven unchanged WISDM configurations. The UCI full6 implementation is the same unchanged model with a six-class head. Prepared data, subjects, scaler statistics, seeds, epochs, and training operations are unchanged. Full CUDA training still needs to be run; architecture verification does not establish accuracy or significance.
