# Covariance probe design and ablations

This note documents the mathematical motivation behind the EVEE covariance probe, clarifies the exact asymmetric cross-moment and Newton-Schulz transform implemented in [notebooks/demo_probe_inference.ipynb](../notebooks/demo_probe_inference.ipynb), and reports a 17-architecture development ablation on the deconfounded ClinVar benchmark.

## Why second-order pooling

Foundation models produce per-position activation differences $X \in \mathbb{R}^{T \times d}$ across $T$ retained positions. Compressing $X$ into a fixed-size vector by mean pooling ($\mu = \frac{1}{T}\sum_t x_t$) discards all second-order structure: how features co-activate across positions, the spectral shape of the token cloud, and directional interactions between subspaces.

The uncentered second moment $C = \frac{1}{T} X^\top X$ keeps that structure. Writing the singular value decomposition $X = U \Sigma V^\top$ gives

$$C = V \frac{\Sigma^2}{T} V^\top.$$

The left singular vectors $U$ (which position maps to which direction) drop out, while $V$ (which feature directions the positions span) and $\Sigma$ (the energy per direction) survive.

A factored bilinear head $h_i = w_{\ell,i}^\top C w_{r,i}$ reads from $C$ by pairing two directions and measuring their cross-moment. With $d_{\text{probe}} \ge d_{\text{hidden}}$ such pairs followed by a linear output layer, the head can represent any linear functional of $C$.

## Why apply a spectral square root

The eigenvalues of $C$ are $\sigma_i^2 / T$, which squares the dynamic range of the singular values. A linear readout trained on $C$ allocates gradient signal in proportion to eigenvalue magnitude, so dominant directions dominate optimization while smaller components starve. Taking the matrix square root $C^{1/2}$ restores the eigenvalues to $\sigma_i / \sqrt{T}$.

Geometrically, the cone of symmetric positive definite (SPD) matrices carries the Bures-Wasserstein Riemannian metric. Near the identity, the logarithmic map is proportional to $C^{1/2} - I$, so a linear classifier on $C^{1/2}$ operates in the tangent space at the identity. In our setting ($T \gg d_{\text{hidden}}$ with $d_{\text{hidden}} = 64$), the projected second moment is full-rank with a wide spectrum, so spectral compression matters.

## Separating the mean

The uncentered second moment $C = \Sigma + \mu \mu^\top$ mixes the mean activation $\mu$ with the centered covariance $\Sigma$. Appending a column of ones to form homogeneous coordinates $\tilde{X} = [X, \mathbf{1}] \in \mathbb{R}^{T \times (d+1)}$ gives

$$\tilde{C} = \frac{1}{T}\tilde{X}^\top \tilde{X} = \begin{pmatrix} C & \mu \\ \mu^\top & 1 \end{pmatrix}.$$

A bilinear readout $a^\top \tilde{C} b$ decomposes into a bilinear term on $C$, linear terms on $\mu$, and a bias. Because taking $\tilde{C}^{1/2}$ directly would re-entangle the blocks, the clean geometric variant applies the square root only to the centered covariance block:

$$C^* = \begin{pmatrix} \Sigma^{1/2} & \mu \\ \mu^\top & 1 \end{pmatrix}.$$

This applies the Bures transform to the covariance, keeps the mean Euclidean, and preserves the cross-terms. We compare this augmented covariance directly against the uncentered cross-moment in the ablation below.

## Connection to linear recurrences

The projected cross-moment

$$M = \frac{1}{T} L(X)^\top R(X) = \frac{1}{T} \sum_{t=1}^{T} \ell_t r_t^\top$$

accumulates rank-1 updates $\ell_t r_t^\top$ linearly across positions, with the left and right projections acting as input-to-state maps. Without the spectral nonlinearity, a factored bilinear head on $M$ is equivalent to linear attention over the sequence, with the attention weights determined by the probe rather than the encoder.

## Practical architecture and Newton-Schulz transform

Computing a full $d_{\text{model}} \times d_{\text{model}}$ covariance matrix is impractical for large foundation models ($d_{\text{model}} = 4096$ in Evo 2-7B, or $8192$ in larger backbones). We therefore project to $d_{\text{hidden}} = 64$ before forming the bilinear contraction.

The winning architecture (implemented in [notebooks/demo_probe_inference.ipynb](../notebooks/demo_probe_inference.ipynb)) runs as follows for each reading direction $d \in \{\text{fwd}, \text{bwd}\}$ on the variant-minus-reference differences $x_{d,t}$:

```python
l_d = W_left_d @ x_d + b_left_d                 # [B, K, d_hidden]
r_d = W_right_d @ x_d + b_right_d               # [B, K, d_hidden]
M = sum_d (l_d.T @ r_d / K) + eps * I           # [B, d_hidden, d_hidden]
M = newton_schulz_sqrtm(M, n_iters=3)           # [B, d_hidden, d_hidden]
h = einsum("bij,hi,hj->bh", M, W_head_l, W_head_r)
logits = W_out @ h + b_out
```

The coupled Newton-Schulz iteration normalizes by the Frobenius norm, runs $K = 3$ steps, and rescales by $\sqrt{\|M\|_F}$:

$$Y_0 = \frac{M}{\|M\|_F}, \qquad Z_0 = I,$$

$$Y_{k+1} = \frac{1}{2} Y_k (3I - Z_k Y_k), \qquad Z_{k+1} = \frac{1}{2} (3I - Z_k Y_k) Z_k,$$

$$\tilde{M} = \sqrt{\|M\|_F}\, Y_3.$$

Three iterations on $64 \times 64$ matrices require about 10 small matrix multiplications.

### Note on asymmetry and stability

Because the left and right projections have separate weights ($W_{\text{left}} \neq W_{\text{right}}$), $M$ is an uncentered bilinear cross-moment rather than a symmetric positive semidefinite (PSD) covariance matrix. Adding $\varepsilon I$ to the diagonal does not guarantee positive definiteness. We do not symmetrize $M$ or form $M^\top M$.

For symmetric PSD inputs (such as the tied second-moment variant in the ablation below), Frobenius normalization places all eigenvalues in $(0, 1]$, where the coupled iteration converges to $Y_k \to M^{1/2} / \sqrt{\|M\|_F}$ and $Z_k \to \sqrt{\|M\|_F}\, M^{-1/2}$, so rescaling recovers $M^{1/2}$. For the asymmetric matrix $M$, the three normalized Newton-Schulz steps do not compute a classical matrix square root; they act as a differentiable spectral-like nonlinear matrix transform whose gradients flow back into both projection matrices. Training was stable across all runs, and the ablation below shows that untying the projections outperforms the symmetric PSD version.

The released pathogenicity checkpoint in [artifacts/samples/probe.safetensors](../artifacts/samples/probe.safetensors) uses $d_{\text{model}} = 4096$, $K = 256$ positions per direction, $d_{\text{hidden}} = 64$, $d_{\text{probe}} = 128$, $\varepsilon = 10^{-3}$, and 3 Newton-Schulz steps. The ablation sweep below used the same pooling stage with $d_{\text{hidden}} = 64$ and $d_{\text{probe}} = 256$.

## Architecture ablation

We tested 17 pooling architectures on the deconfounded ClinVar pathogenicity benchmark, evaluated on a gene-holdout test split. All runs shared the same representations and training recipe:

| Setting | Value |
| --- | --- |
| Representations | Evo 2-7B block 27 bidirectional diffs |
| Dataset | Deconfounded ClinVar (171,550 variants, 13,032 genes) |
| Test split | 80/20 gene holdout (32,437 variants, 2,606 held-out genes; seed 42) |
| Optimization | 1 epoch, EMuon ($\text{lr} = 0.01$), batch size 256, cooldown 0.5 |
| Probe dimensions | $d_{\text{hidden}} = 64$, $d_{\text{probe}} = 256$ |

| Rank | Architecture | Test AUROC | Design |
| --- | --- | --- | --- |
| 1 | Untied bilinear + NS | 0.9765 | $L(X)^\top R(X)/T + \varepsilon I$, 3-step Newton-Schulz |
| 2 | Combined (feature + Gram) | 0.9764 | Feature + sequence-space branches, summed |
| 3-4 | Untied bilinear, $\varepsilon = 0$ | 0.9763 | Same as Rank 1 without diagonal loading |
| 5 | Tied second moment + sqrt | 0.9749 | $Z^\top Z / T$, symmetric PSD Newton-Schulz |
| 6 | Augmented covariance | 0.9740 | Mean-subtracted $\Sigma^{1/2}$ and $\mu$ in $C^*$ |
| 7 | Deep moment (no sqrt + GLU head) | 0.9716 | $Z^\top Z / T$ + bilinear gated residual in head |
| 8 | Tied second moment, no sqrt | 0.9708 | Raw $Z^\top Z / T$ |
| 9 | Gram probe (untied, outside NS) | 0.9691 | $L^\top (X^\top X / T)^{1/2} R$ via Gram identity |
| 10 | Gram probe (10 iter, bias) | 0.9658 | Same as Rank 9, 10 iterations + biased projections |
| 11 | Hadamard of two sqrts | 0.9629 | $(P^\top P)^{1/2} \odot (G^\top G)^{1/2}$ |
| 12 | Hadamard, no sqrt | 0.9561 | $(P^\top P) \odot (G^\top G)$, element-wise |
| 13 | Joint, no sqrt (feature + Gram) | 0.9505 | $L^\top(X^\top X/T)R + G^\top(XX^\top/T)F$ |
| 14 | Paired moment | 0.9372 | $M_{\text{var}}^{1/2} - M_{\text{ref}}^{1/2}$ |
| 15 | Sequence-space only | 0.8311 | $G^\top (X X^\top / T) F$, Gram matrix alone |

Ranks 3-4 tie across the diagonal-loading sweep for $\varepsilon \in [0, 10^{-2}]$; a stronger $\varepsilon = 0.1$ setting (the remaining run in the 17-architecture sweep) degraded performance by over-regularizing.

### What the ablation shows

- **Learned projection inside the nonlinearity (+0.74% AUROC):** Every top architecture projects $X \to Z$ (or $L, R$) before forming the quadratic contraction and applying Newton-Schulz. Placing the projections outside the square root via the Gram identity (Rank 9) drops AUROC because the projection can no longer shape the spectrum entering the nonlinearity.
- **Spectral compression via Newton-Schulz (+0.41% AUROC):** On the symmetric tied probe, adding the three-step square root consistently improves held-out AUROC over the raw second moment.
- **Untied projections (+0.16% AUROC):** Allowing $W_{\text{left}} \neq W_{\text{right}}$ improves over the symmetric PSD version by capturing asymmetric feature interactions across positions.
- **Diagonal loading ($\varepsilon$):** Values from $0$ to $10^{-2}$ produce nearly identical AUROC. Only $\varepsilon = 0.1$ hurts by over-regularizing.
- **Centering and mean separation:** The augmented covariance probe $C^*$ sits slightly below the tied uncentered second moment. Because $C^*$ also changes how the mean enters the readout, the gap reflects both centering and readout structure.
- **Sequence-space Gram matrix:** Position-position similarity $X X^\top / T$ alone trails badly (0.8311 AUROC) and adds nothing when summed with the feature cross-moment.
- **Diff before covariance (+3.9% AUROC):** Computing the cross-moment on per-position variant-minus-reference differences outperforms subtracting separate variant and reference moments ($M_{\text{var}}^{1/2} - M_{\text{ref}}^{1/2}$, Rank 14). Per-position differencing localizes the mutation before pooling across positions.
- **Head depth vs. spectral compression:** Replacing the spectral transform with a GLU residual head on raw second moments (Rank 7) falls short of the simple bilinear head after Newton-Schulz (Rank 5).

## Per-position attribution

Because the top probes place the learned projections inside Newton-Schulz, exact per-position attribution requires differentiating through the spectral transform. For the symmetric PSD case, $C^{1/2}$ satisfies the Lyapunov equation

$$C^{1/2}\, dC^{1/2} + dC^{1/2}\, C^{1/2} = dC.$$

For a single position's rank-1 contribution $dC = z_t z_t^\top / T$, this is a $64 \times 64$ linear system solvable via Bartels-Stewart (not implemented in the inference demo). Skipping the spectral transform altogether (tied second moment without square root, 0.9708 AUROC) makes per-position contributions directly separable as $(w_\ell^\top z_t)(w_r^\top z_t) / T$, equivalent to linear attention, at a 0.57% AUROC cost relative to the untied Newton-Schulz probe.
