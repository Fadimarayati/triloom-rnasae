# Triloom RNASAE — Mechanistic Interpretability Methodology

## 1. Overcomplete Sparse Autoencoders (TopK & JumpReLU)

Given post-RMSNorm residual-stream activations $h \in \mathbb{R}^{d_{\text{in}}}$ harvested via PyTorch forward hooks, an overcomplete Sparse Autoencoder ($d_{\text{sae}} = 4\,d_{\text{in}}$) decomposes $h$ into a sparse linear combination of unit-norm dictionary vectors $W_{\text{dec}} \in \mathbb{R}^{d_{\text{sae}} \times d_{\text{in}}}$:

$$z = \sigma\!\big((h - b_{\text{dec}}) W_{\text{enc}} + b_{\text{enc}}\big), \qquad \hat{h} = z W_{\text{dec}} + b_{\text{dec}}, \qquad \|W_{\text{dec}}[j]\|_2 = 1$$

* **TopK SAE (Gao et al., 2024):** Enforces exact per-token sparsity $\|z\|_0 \le k$ via $\sigma(u) = \text{TopK}(\text{ReLU}(u), k)$ and revives inactive latents via the **AuxK** residual reconstruction loss over dead features:
  $$\mathcal{L}_{\text{TopK}} = \|h - \hat{h}\|_2^2 + \alpha_{\text{aux}}\,\big\|(h - \hat{h})_{\text{sg}} - \text{TopK}_{\text{dead}}(u) W_{\text{dec}}\big\|_2^2$$
* **JumpReLU SAE (Rajamanoharan et al., 2024):** Learns per-latent thresholds $\theta_j = \exp(\log \theta_j)$ with rectangular-kernel Straight-Through Estimator (STE) gradients through both $\text{JumpReLU}_\theta(u) = u \cdot \mathbb{I}[u > \theta]$ and the differentiable $L_0$ penalty $\lambda_0 \sum_j \mathbb{I}[u_j > \theta_j]$.
* **Decoder Geometry (Bricken et al., 2023):** Before each optimizer step, radial gradient components parallel to unit-norm rows of $W_{\text{dec}}$ are removed ($g_j \leftarrow g_j - (g_j \cdot W_{\text{dec}}[j]) W_{\text{dec}}[j]$), followed by unit-sphere re-projection.

## 2. Automated Monosemantic Feature Discovery & Direct Fitness Attribution

For every active latent $j$, we compute Pearson correlation $r_{j,c}$ and AUROC across 8 ground-truth biophysical and shortcut concepts ($c \in \{\text{paired\_stem}, \text{unpaired\_loop}, \text{gc\_shortcut}, \text{au\_tract}, \text{uAUG}, \text{stop}, \text{purine\_kozak}, \text{CpG}\}$) together with exact **Direct Fitness Attribution (DFA)**:

$$\text{DFA}_j = W_{\text{dec}}[j] \cdot w_{\text{fitness}}$$

## 3. Error-Preserving Causal Activation Steering

To isolate the pure causal effect of edited latents without introducing SAE reconstruction noise, `apply_sae_steering_hook` applies residual-preserving patching inside the live transformer forward pass:

$$h_{\text{patched}} = h_{\text{orig}} + \big(\text{decode}(z_{\text{steered}}) - \text{decode}(z_{\text{orig}})\big)$$

When $z_{\text{steered}} = z_{\text{orig}}$, $h_{\text{patched}} \equiv h_{\text{orig}}$ identically (verified to $< 10^{-5}$ in `tests/test_rnasae.py`).
