# Method

MVCLEEA v2 combines three complementary protein representations.

1. ESM-2 embeddings are mean-pooled over real residues only. BOS, EOS and
   batch padding are excluded.
2. PSSM and OneHot arrays are encoded along the sequence axis with residual
   one-dimensional convolutions.
3. A OneHot-derived mask removes padded positions from PSSM, convolution,
   attention pooling and max pooling.
4. A global-token cross-attention module aggregates the three views.
5. A per-protein gate weights ESM-2, PSSM, OneHot and cross-attention
   features, and the weighted sum is layer-normalized without an ESM
   passthrough residual.
6. Multi-label hierarchical supervised contrastive learning treats proteins
   sharing any EC prefix as positives. L1-L4 weights are 0.1, 0.2, 0.3 and
   0.4.
7. PSSM and OneHot views are weakly aligned to a detached ESM-2 teacher.
8. Inference uses KNN-HPM. Cosine Top-K retrieval (`K = 10`) retains only
   neighbors with positive similarity and known EC annotations.
9. For every complete candidate EC label `e`, deduplicated L1-L4 prefixes
   aggregate similarity-weighted votes `V_l(e)`. Normalized support is
   `p_l(e) = V_l(e) / sum_j s_j`, and the path score is
   `S(e) = ln(p_4(e)) + lambda * sum_{l=1..3} gamma_l * ln(p_l(e))`,
   with `lambda = 0.1`, `(gamma_1, gamma_2, gamma_3) = (0.1, 0.2, 0.3)`,
   and a support floor of `1e-8`.
10. Gate 1 retains candidates with `V_4(e) >= tau` (`tau = 0.3`). Gate 2
    retains candidates whose relative path score
    `exp(S(e) - max_d S(d))` is at least `0.1`. If no candidate passes
    Gate 1, the candidate with the highest raw `V_4(e)` is returned; an
    empty candidate set yields an empty prediction.
11. The main configuration starts with five epochs of uniform fusion weights
   (0.25 per view) and then optimizes the gating network at 0.1x the backbone
   learning rate (5e-5 for the gate and 5e-4 for the backbone under the
   default schedule).

The training objective is:

```text
loss = 0.9 * hierarchical_multi_label_contrastive_loss
     + 0.1 * teacher_alignment_loss
```
