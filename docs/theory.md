# Theoretical Foundations

## Information-Optimal MRI Encoding: Mathematical Framework

This document provides the mathematical foundations for information-theoretically optimal MRI encoding schemes.

---

## 1. MRI Signal Equation

### 1.1 Fundamental Signal Equation

The MRI signal in k-space is given by:

$$S(\mathbf{k}, t) = \int_V \rho(\mathbf{r}) e^{-i 2\pi \mathbf{k}(t) \cdot \mathbf{r}} d\mathbf{r}$$

where:
- $\rho(\mathbf{r})$: proton density at position $\mathbf{r}$
- $\mathbf{k}(t)$: k-space trajectory at time $t$
- $V$: imaging volume

### 1.2 K-Space Trajectory

The k-space trajectory is determined by the applied magnetic field gradients:

$$\mathbf{k}(t) = \frac{\gamma}{2\pi} \int_0^t \mathbf{G}(\tau) d\tau$$

where:
- $\gamma$: gyromagnetic ratio (42.58 MHz/T for protons)
- $\mathbf{G}(t)$: magnetic field gradient vector

### 1.3 Why Fourier Emerges

With **linear** gradients $\mathbf{G}(t) = \text{constant}$, the k-space trajectory is linear, leading to:

$$S(\mathbf{k}) = \mathcal{F}\{\rho(\mathbf{r})\}$$

This is the Fourier transform - **a consequence of hardware constraints, not optimality**.

---

## 2. Information Theory Framework

### 2.1 Fisher Information Matrix

For a measurement model $\mathbf{y} = f(\mathbf{x}) + \boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \sigma^2 \mathbf{I})$:

$$\mathbf{F} = \frac{1}{\sigma^2} \mathbf{J}^T \mathbf{J}$$

where $\mathbf{J}$ is the Jacobian matrix:

$$J_{ij} = \frac{\partial f_i(\mathbf{x})}{\partial x_j}$$

**Interpretation**: $F_{ij}$ quantifies how much information measurement $i$ provides about parameter $j$.

### 2.2 Cramér-Rao Lower Bound

For any unbiased estimator $\hat{\mathbf{x}}$:

$$\text{Cov}(\hat{\mathbf{x}}) \succeq \mathbf{F}^{-1}$$

where $\mathbf{A} \succeq \mathbf{B}$ means $\mathbf{A} - \mathbf{B}$ is positive semidefinite.

**Implication**: Fisher Information sets a fundamental limit on estimation accuracy.

### 2.3 D-Optimality and A-Optimality

Different optimality criteria:

- **D-optimality**: Maximize $\det(\mathbf{F})$ (minimize volume of confidence ellipsoid)
- **A-optimality**: Maximize $\text{tr}(\mathbf{F})$ (minimize average variance)
- **E-optimality**: Maximize $\lambda_{\min}(\mathbf{F})$ (minimize worst-case variance)

---

## 3. Karhunen-Loève Transform

### 3.1 Covariance Matrix

For a random image $\mathbf{x}$ with mean $\boldsymbol{\mu}$:

$$\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x} - \boldsymbol{\mu})(\mathbf{x} - \boldsymbol{\mu})^T]$$

### 3.2 Eigendecomposition

$$\boldsymbol{\Sigma} = \boldsymbol{\Phi} \boldsymbol{\Lambda} \boldsymbol{\Phi}^T$$

where:
- $\boldsymbol{\Phi} = [\boldsymbol{\phi}_1, \ldots, \boldsymbol{\phi}_N]$: orthonormal eigenvectors (KL basis)
- $\boldsymbol{\Lambda} = \text{diag}(\lambda_1, \ldots, \lambda_N)$: eigenvalues (variances)
- Ordered: $\lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_N \geq 0$

### 3.3 KL Encoding

Encode image as:

$$\boldsymbol{\alpha} = \boldsymbol{\Phi}^T (\mathbf{x} - \boldsymbol{\mu})$$

Reconstruct as:

$$\hat{\mathbf{x}} = \boldsymbol{\mu} + \boldsymbol{\Phi} \boldsymbol{\alpha}$$

### 3.4 Optimality Properties

**Theorem 1 (Variance Maximization)**: The KL basis maximizes the variance captured by any $K$-dimensional linear subspace.

**Proof**: For any orthonormal basis $\boldsymbol{\Psi}$, the variance captured by the first $K$ components is:

$$\sum_{k=1}^K \text{Var}(\boldsymbol{\psi}_k^T \mathbf{x}) = \sum_{k=1}^K \boldsymbol{\psi}_k^T \boldsymbol{\Sigma} \boldsymbol{\psi}_k$$

By the Courant-Fischer theorem, this is maximized when $\boldsymbol{\Psi} = \boldsymbol{\Phi}$ (the eigenvectors), giving:

$$\max \sum_{k=1}^K \text{Var}(\boldsymbol{\psi}_k^T \mathbf{x}) = \sum_{k=1}^K \lambda_k$$

**Theorem 2 (Mean Squared Error Minimization)**: Among all $K$-term linear approximations, KL minimizes expected MSE.

$$\min_{\boldsymbol{\Psi}, \boldsymbol{\alpha}} \mathbb{E}[\|\mathbf{x} - \boldsymbol{\mu} - \sum_{k=1}^K \alpha_k \boldsymbol{\psi}_k\|^2] = \sum_{k=K+1}^N \lambda_k$$

achieved by KL basis.

---

## 4. Why Fourier is Suboptimal

### 4.1 Fourier Basis Properties

The Fourier basis is **universal** and **data-independent**:

$$\boldsymbol{\phi}_k^{\text{Fourier}} = \frac{1}{\sqrt{N}} e^{i 2\pi k n / N}$$

**All Fourier basis functions have equal "importance"** - they don't adapt to image statistics.

### 4.2 Brain Image Statistics

Brain images have:

1. **Spatial correlation**: Nearby pixels are correlated (tissue homogeneity)
2. **Anisotropy**: Different correlation structure in different directions
3. **Non-stationarity**: Statistics vary spatially (cortex vs ventricles)
4. **Heavy-tailed spectra**: Power law decay in frequency domain

### 4.3 The Fourier Gap

Define the **information efficiency ratio**:

$$\text{IER}(\boldsymbol{\Phi}) = \frac{\sum_{k=1}^K \lambda_k(\boldsymbol{\Phi})}{\sum_{k=1}^N \lambda_k}$$

This is the fraction of total variance captured by $K$ basis functions.

**Empirical Finding**: For brain images with $K = 0.1N$:
- Fourier basis: IER ≈ 60-70%
- KL basis: IER ≈ 95-98%

**The Fourier Gap**: KL captures ~30-40% more variance with same number of coefficients.

### 4.4 Fisher Information Comparison

For Gaussian noise with variance $\sigma^2$:

$$\text{tr}(\mathbf{F}_{\text{KL}}) = \frac{1}{\sigma^2} \sum_{k=1}^K \|\boldsymbol{\phi}_k\|^2 = \frac{K}{\sigma^2}$$

$$\text{tr}(\mathbf{F}_{\text{Fourier}}) = \frac{1}{\sigma^2} \sum_{k=1}^K \|\boldsymbol{\psi}_k\|^2 = \frac{K}{\sigma^2}$$

Both have same trace! **However**, the *distribution* of information is different.

The effective rank (number of well-determined components) is:

$$r_{\text{eff}} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}$$

For KL: $r_{\text{eff}} \approx K$ (well-conditioned)
For Fourier: $r_{\text{eff}} < K$ (some components have low SNR)

---

## 5. Optimal Measurement Design

### 5.1 Sequential Design

For sequential measurements, the optimal next measurement $\mathbf{h}_{k+1}$ maximizes:

$$\mathbf{h}_{k+1} = \arg\max_{\|\mathbf{h}\|=1} \mathbf{h}^T \mathbf{F}_k^{-1} \mathbf{h}$$

where $\mathbf{F}_k$ is the Fisher matrix after $k$ measurements.

**Intuition**: Measure in the direction of maximum remaining uncertainty.

### 5.2 Optimal Batch Design

For $M$ measurements, maximize:

$$\det(\mathbf{H}^T \mathbf{H})$$

where $\mathbf{H} \in \mathbb{R}^{M \times N}$ is the measurement matrix.

**Solution**: Choose $\mathbf{H}$ to be the top $M$ eigenvectors of $\boldsymbol{\Sigma}$.

This is exactly the KL basis!

---

## 6. Reconstruction Theory

### 6.1 Linear Minimum MSE Estimator

For linear measurements $\mathbf{y} = \mathbf{H}\mathbf{x} + \boldsymbol{\epsilon}$:

$$\hat{\mathbf{x}}_{\text{LMMSE}} = \boldsymbol{\Sigma} \mathbf{H}^T (\mathbf{H} \boldsymbol{\Sigma} \mathbf{H}^T + \sigma^2 \mathbf{I})^{-1} \mathbf{y}$$

For KL basis with $\mathbf{H} = \boldsymbol{\Phi}_K^T$:

$$\hat{\mathbf{x}}_{\text{LMMSE}} = \boldsymbol{\mu} + \sum_{k=1}^K \frac{\lambda_k}{\lambda_k + \sigma^2} \alpha_k \boldsymbol{\phi}_k$$

This is **Wiener filtering** in the KL domain!

### 6.2 MAP Estimation

With Gaussian prior $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$:

$$\hat{\mathbf{x}}_{\text{MAP}} = \arg\min_{\mathbf{x}} \left[\frac{1}{2\sigma^2}\|\mathbf{y} - \mathbf{H}\mathbf{x}\|^2 + \frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right]$$

**Closed form**:

$$\hat{\mathbf{x}}_{\text{MAP}} = (\mathbf{H}^T\mathbf{H}/\sigma^2 + \boldsymbol{\Sigma}^{-1})^{-1}(\mathbf{H}^T\mathbf{y}/\sigma^2 + \boldsymbol{\Sigma}^{-1}\boldsymbol{\mu})$$

---

## 7. Hardware Realizability

### 7.1 Gradient Waveform Constraints

Physical gradients must satisfy:
1. **Maximum amplitude**: $|\mathbf{G}(t)| \leq G_{\max}$ (typically 40 mT/m)
2. **Maximum slew rate**: $|d\mathbf{G}/dt| \leq S_{\max}$ (typically 200 T/m/s)
3. **Energy constraints**: $\int |\mathbf{G}(t)|^2 dt \leq E_{\max}$

### 7.2 Optimal Trajectory Design

Find gradient waveform $\mathbf{G}(t)$ that:
- Implements KL encoding (approximately)
- Satisfies hardware constraints
- Minimizes scan time

**Formulation**:

$$\min_{\mathbf{G}(t)} T \quad \text{s.t.} \quad \|\mathbf{k}(T) - \mathbf{k}_{\text{target}}\| \leq \epsilon$$

$$|\mathbf{G}(t)| \leq G_{\max}, \quad |d\mathbf{G}/dt| \leq S_{\max}$$

This is a **challenging nonconvex optimization problem** - active research area!

---

## 8. Connection to Compressed Sensing

### 8.1 Compressed Sensing Framework

CS exploits **sparsity**: If $\mathbf{x} = \boldsymbol{\Psi}\boldsymbol{\alpha}$ with $\|\boldsymbol{\alpha}\|_0 \ll N$, then:

$$\min_{\boldsymbol{\alpha}} \|\boldsymbol{\alpha}\|_1 \quad \text{s.t.} \quad \|\mathbf{y} - \mathbf{H}\boldsymbol{\Psi}\boldsymbol{\alpha}\| \leq \epsilon$$

**Key requirement**: Measurement matrix $\mathbf{H}$ must be **incoherent** with sparsity basis $\boldsymbol{\Psi}$.

### 8.2 KL Basis and Sparsity

KL basis provides:
- **Natural sparsity**: Coefficients decay rapidly (eigenvalue decay)
- **Optimal compression**: Best linear approximation
- **Coherence reduction**: Can be combined with random sampling

**Advantage over Fourier**: More coefficients are truly sparse in KL basis.

---

## 9. Theoretical Guarantees

### 9.1 Sample Complexity

**Theorem** (Johnson-Lindenstrauss): For $\epsilon$-accurate reconstruction with probability $1-\delta$:

$$M \geq \frac{K}{\epsilon^2} \log(1/\delta)$$

measurements suffice, where $K$ is the intrinsic dimensionality.

For KL: $K$ is **effective rank** ≈ number of significant eigenvalues
For Fourier: $K$ is **nominal dimension** = image size

**KL wins**: Lower intrinsic dimensionality → fewer measurements needed.

---

## 10. Open Questions

1. **Optimal non-linear encodings**: Can we do better than linear bases?
2. **Task-specific encoding**: Optimize for detection/diagnosis rather than reconstruction
3. **Dynamic imaging**: Temporal KL bases for video MRI
4. **Multi-contrast encoding**: Joint encoding of T1, T2, diffusion
5. **Hardware co-design**: Design new gradient coils for optimal encoding

---

## References

1. Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory*. Wiley.
2. Kay, S. M. (1993). *Fundamentals of Statistical Signal Processing*. Prentice Hall.
3. Lustig, M., Donoho, D., & Pauly, J. M. (2007). Sparse MRI. *Magnetic Resonance in Medicine*.
4. Pruessmann, K. P., et al. (1999). SENSE: Sensitivity encoding for fast MRI. *Magnetic Resonance in Medicine*.

---

*Last updated: 2025*
