# Covariance probe design and ablations

This note specifies the exact cross-moment and Newton-Schulz transform implemented in [notebooks/demo_probe_inference.ipynb](../notebooks/demo_probe_inference.ipynb) and summarizes the pooling ablations that motivated the design.

## Architecture and Newton-Schulz transform

For each reading direction $d \in \{\text{fwd}, \text{bwd}\}$, the probe takes variant-minus-reference activation differences $X_d \in \mathbb{R}^{K \times d_{\text{model}}}$, projects them through two untied linear maps to $d_{\text{hidden}} = 64$, contracts across positions, applies three coupled Newton-Schulz steps, and classifies with a factored bilinear head:

```python
l_d = W_left_d @ x_d + b_left_d                 # [B, K, d_hidden]
r_d = W_right_d @ x_d + b_right_d               # [B, K, d_hidden]
M = sum_d (l_d.T @ r_d / K) + eps * I           # [B, d_hidden, d_hidden]
M = newton_schulz_sqrtm(M, n_iters=3)           # [B, d_hidden, d_hidden]
h = einsum("bij,hi,hj->bh", M, W_head_l, W_head_r)
logits = W_out @ h + b_out
```

The coupled Newton-Schulz step normalizes by the Frobenius norm, runs three iterations, and rescales by $\sqrt{\|M\|_F}$:

$$Y_0 = \frac{M}{\|M\|_F}, \qquad Z_0 = I,$$

$$Y_{k+1} = \frac{1}{2} Y_k (3I - Z_k Y_k), \qquad Z_{k+1} = \frac{1}{2} (3I - Z_k Y_k) Z_k, \qquad \tilde{M} = \sqrt{\|M\|_F}\, Y_3.$$

**Asymmetry and convergence.** Because $W_{\text{left}} \neq W_{\text{right}}$, $M$ is an uncentered bilinear cross-moment rather than a symmetric positive semidefinite (PSD) covariance matrix, and adding $\varepsilon I$ does not guarantee positive definiteness. We do not symmetrize $M$ or form $M^\top M$. On symmetric PSD inputs (such as the tied probe below), Frobenius normalization bounds eigenvalues to $(0, 1]$ and the iteration converges to $M^{1/2}$ after rescaling, compressing the squared singular-value spectrum $\sigma_i^2 / T$ back toward $\sigma_i / \sqrt{T}$. On asymmetric $M$, the three normalized steps act as a differentiable nonlinear matrix transform whose gradients flow back into both projections. Training was stable across all runs, and untying the projections outperforms the symmetric PSD variant.

The released checkpoint in [artifacts/samples/probe.safetensors](../artifacts/samples/probe.safetensors) uses $d_{\text{model}} = 4096$, $K = 256$ positions per direction, $d_{\text{hidden}} = 64$, $d_{\text{probe}} = 128$, $\varepsilon = 10^{-3}$, and 3 Newton-Schulz iterations.

## Pooling ablations

All variants were trained on the deconfounded ClinVar benchmark and evaluated on a single gene-holdout test split with identical optimization settings:

| Setting | Value |
| --- | --- |
| Representations | Evo 2-7B block 27 bidirectional diffs |
| Dataset | Deconfounded ClinVar (171,550 variants, 13,032 genes) |
| Test split | 80/20 gene holdout (32,437 variants, 2,606 held-out genes; seed 42) |
| Training | 1 epoch, EMuon ($\text{lr} = 0.01$), batch size 256, cooldown 0.5, $d_{\text{hidden}} = 64$, $d_{\text{probe}} = 256$ |

| Variant | Test AUROC | Design |
| --- | --- | --- |
| Untied bilinear + NS (EVEE) | 0.9765 | $L(X)^\top R(X)/T + \varepsilon I$, 3-step Newton-Schulz |
| Untied bilinear, $\varepsilon = 0$ | 0.9763 | Same without diagonal loading |
| Tied second moment + sqrt | 0.9749 | $Z^\top Z / T$, symmetric PSD Newton-Schulz |
| Augmented covariance (centered) | 0.9740 | $\Sigma^{1/2}$ and mean $\mu$ in homogeneous block matrix |
| Deep moment (no sqrt + GLU head) | 0.9716 | $Z^\top Z / T$ + bilinear gated residual head |
| Tied second moment, no sqrt | 0.9708 | Raw $Z^\top Z / T$ |
| Gram probe (projection outside NS) | 0.9691 | $L^\top (X^\top X / T)^{1/2} R$ via Gram identity |
| Paired moment (pool before diff) | 0.9372 | $M_{\text{var}}^{1/2} - M_{\text{ref}}^{1/2}$ |
| Sequence-space Gram only | 0.8311 | $G^\top (X X^\top / T) F$, position-position Gram matrix |

### Takeaways

- **Project inside the nonlinearity (+0.74% AUROC):** Projecting $X$ before the quadratic contraction and Newton-Schulz beats applying projections outside the square root via the Gram identity.
- **Spectral compression helps (+0.41% AUROC):** On the symmetric tied probe, three Newton-Schulz steps beat both the raw second moment and a deeper GLU residual head.
- **Untied projections beat symmetric PSD (+0.16% AUROC):** Allowing asymmetric interactions ($W_{\text{left}} \neq W_{\text{right}}$) gives a small, consistent gain over tied $Z^\top Z / T$.
- **Diagonal loading and centering are minor:** $\varepsilon \in [0, 10^{-2}]$ gives essentially identical AUROC ($\varepsilon = 0.1$ over-regularizes). Explicitly centering $\Sigma^{1/2}$ with a separate mean block slightly trails the uncentered probe.
- **Diff before pooling (+3.9% AUROC):** Computing the cross-moment on per-position variant-minus-reference differences far outperforms subtracting separate variant and reference moments, because per-position differencing localizes the mutation before pooling.
