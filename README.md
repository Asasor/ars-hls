# ARS-HLS: Real-Time Pitch Estimation via Augmented Random Search

**Author:** Asaf Soreq

**Affiliation:** Independent Researcher (Tel Aviv, Israel)

**Correspondence:** asaf.soreq@gmail.com

**Target Venue:** IEEE MLSP / Interspeech / ICASSP

## Overview

```mermaid
flowchart TD
    subgraph HPS["(a) Standard Harmonic Product Spectrum (Classical)"]
        direction LR
        IN_A["Frame x[n]"] --> STFT_A["STFT Mag |X(k)|"]
        STFT_A --> DS["Integer Harmonic Probing<br/>r · k (r = 1...R)"]
        DS --> SUM_A["Unweighted Log Sum<br/>∑ ln |X(rk)|"]
        SUM_A --> ARG_A["Discrete argmax"]
        ARG_A --> FAIL["❌ Octave-Halving Trap<br/>k_sub ≈ k₀/2"]
    end

    subgraph ARS["(b) Proposed ARS-HLS with Inter-Harmonic Penalization"]
        direction LR
        IN_B["Frame x[n]"] --> STFT_B["STFT Log-Power<br/>Y(k) = ln(|X(k)|² + ε)"]
        
        STFT_B --> H_BRANCH["Harmonic Branch<br/>wᵣ · Y(rk) (r = 2...5)"]
        STFT_B --> IHP_BRANCH["Inter-Harmonic Branch (IHP)<br/>βₘ · Y_mid(k) (m = 0...4)"]
        
        H_BRANCH --> SAL["Salience Kernel S(k)<br/>Y(k) + ∑ wᵣY - ∑ βₘ Y_mid"]
        IHP_BRANCH --> SAL
        
        SAL --> ARG_B["Discrete argmax"]
        ARG_B --> PARAB["Sub-Bin Parabolic<br/>Interpolation (δ)"]
        PARAB --> SUCCESS["✅ Instantaneous True f₀<br/>(3.55% OctErr, RTF < 10⁻⁴)"]
    end

    style HPS fill:#fff5f5,stroke:#feb2b2,stroke-width:1.5px
    style ARS fill:#f0fff4,stroke:#9ae6b4,stroke-width:1.5px
    style FAIL fill:#fed7d7,stroke:#e53e3e,stroke-width:1.5px,color:#9b2c2c
    style SUCCESS fill:#c6f6d5,stroke:#38a169,stroke-width:1.5px,color:#22543d
```

**ARS-HLS** (*Augmented Random Search Harmonic Log Spectrum*) is an instantaneous, ultra-low-latency fundamental frequency ($f_0$) estimator engineered for resource-constrained edge microcontrollers (e.g., ESP32, ARM Cortex-M) and real-time audio systems (DAWs, game engines, telecommunications).

Classical frequency-domain algorithms like Noll's Harmonic Product Spectrum (HPS) offer $\mathcal{O}(R \cdot \vert{}\mathcal{K}\vert{})$ speed, but suffer from chronic **octave-halving errors** caused by subharmonic ghost ridges. Traditional speech tools mitigate this via multi-period time-domain correlation (YIN, Praat) or backward-pass Viterbi path decoding (WORLD, pYIN), which introduce state dependencies, buffer delays, and high memory footprints.

ARS-HLS eliminates subharmonic bifurcation within individual STFT frames via **Inter-Harmonic Penalization (IHP)**. By evaluating fractional harmonic midpoints, the kernel actively carves out spurious subharmonics without multi-frame temporal lattices. Because discrete spectral peak selection is non-differentiable, the continuous 9-parameter kernel is optimized offline directly on laryngograph ground truth using **Augmented Random Search (ARS)**.

## Core Architectural Innovations

1. **Inter-Harmonic Penalization (IHP):** Probes spectral valleys at fractional half-harmonic offsets ($k_m^{(-)} = m \cdot k + \lfloor k/2 \rfloor$). When candidate $k$ evaluates at a subharmonic ($f_0/2$), probe multiples land in true spectral valleys, penalizing the candidate salience before peak extraction.

2. **Stateless** $\mathcal{O}(1)$ **Temporal Inference:** Evaluates pitch entirely within a single STFT frame. Eliminates dynamic programming lattices (Viterbi decoding), historical buffers, and tracking lags across voiced/unvoiced boundaries.

3. **Log-Power Spatial Evaluation:** Replaces transcendental multiplications with contiguous, branchless SIMD fused multiply-add (FMA) operations.

4. **Sub-Bin Parabolic Apex Refinement:** Recovers continuous frequency resolution via analytical 3-point quadratic interpolation around the winning candidate, eliminating the need for time-domain zero-padding.

5. **Derivative-Free ARS Optimization:** Bypasses the non-differentiability of $\arg\max$ by training continuous weights directly against a composite scalar metric:

$$
\mathcal{J}(\bm{\theta}) = \text{RPA} - 2.0 \cdot \text{OctErr} - 0.05 \cdot \text{MAE}
$$

## Empirical Benchmarks (PTDB-TUG Corpus)

Benchmarked on the full **PTDB-TUG** dataset ($N = 807{,}676$ frames across 20 English speakers) using an **inverted 5-fold speaker-disjoint cross-validation protocol** (trained on 4 speakers / 20%, evaluated out-of-sample on 16 unseen speakers / 80%).

### 1. Cross-Validation & Architecture Ablation

| Model Architecture | Parameters | RPA ($<50\text{c}$) $\uparrow$ | Exact ($<25\text{c}$) $\uparrow$ | MAE (cents) $\downarrow$ | OctErr ($>600\text{c}$) $\downarrow$ | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Standard HPS (Noll, 1967)** | 0 | $72.54 \pm 0.48\%$ | $51.52 \pm 0.52\%$ | $162.47 \pm 2.64\text{ c}$ | $10.37 \pm 0.22\%$ | 
| 2-Param ($w_2, w_3$ clamp) | 2 | $67.71 \pm 0.39\%$ | $48.67 \pm 0.47\%$ | $243.80 \pm 15.4\text{ c}$ | $16.86 \pm 1.29\%$ | 
| 2-Param ($a \cdot b^k$ decay) | 2 | $74.43 \pm 0.45\%$ | $53.29 \pm 0.71\%$ | $137.60 \pm 5.90\text{ c}$ | $8.40 \pm 0.54\%$ | 
| **ARS-HLS (Ours)** | **9** | $78.77 \pm 0.86\%$ | $56.37 \pm 0.94\%$ | $80.16 \pm 4.77\text{ c}$ | $3.55 \pm 0.35\%$ | 

*Statistical significance vs. Standard HPS:* $p = 1.84 \times 10^{-5}$*, Cohen's* $d = 1.94$*.*

### 2. Runtime Latency Comparison (Speaker F05, 8.41 s Utterance)

| Algorithm | Method Class | Latency | Real-Time Factor (RTF) | RPA | Octave Error | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **PyWorld (Harvest)** | Multi-channel vocoder | $18{,}130.1\text{ ms}$ | $2.15$ | $22.22\%$ | $9.88\%$ | 
| **librosa (pYIN)** | Probabilistic HMM + Viterbi | $7{,}247.0\text{ ms}$ | $0.86$ | $53.91\%$ | $11.93\%$ | 
| **Praat (Boersma)** | Acoustic Autocorrelation | $202.8\text{ ms}$ | $0.024$ | $67.90\%$ | $1.23\%$ | 
| **Standard HPS** | Unweighted HPS | $7.3\text{ ms}$ | $8.6 \times 10^{-4}$ | $66.26\%$ | $13.99\%$ | 
| **ARS-HLS (Ours)** | **Learned IHP Log-Spectrum** | $0.1\text{ ms}$ | $< 1.2 \times 10^{-5}$ | $77.78\%$ | $0.41\%$ | 

*ARS-HLS executes over* $2{,}000\times$ ***faster than Praat** and* $70{,}000\times$ ***faster than pYIN** while maintaining state-of-the-art octave disambiguation.*

### 3. Noise Robustness (Additive White Gaussian Noise)

Under severe AWGN ($-5$,dB to $20$,dB SNR), ARS-HLS maintains $68.5\%$ **RPA at** $-5$**,dB**, consistently outperforming **SwiftF0** (a 95,000-parameter deep convolutional neural network) across the entire SNR curve while using only 9 static parameters.

## Learned Weight Profiling

The learned weight vectors show acoustic consistency across all cross-validation folds:

```
Harmonic Weights (w):
w = [1.000, 0.610 ± 0.126, 0.394 ± 0.198, 0.115 ± 0.082, 0.326 ± 0.046]

Inharmonic Suppression Penalties (beta):
β = [0.452 ± 0.163, 0.363 ± 0.103, 0.206 ± 0.113, 0.076 ± 0.115, 0.044 ± 0.040]

```

The optimizer automatically concentrates maximum attenuation on $\beta_0$ ($f_0/4$) and $\beta_1$ ($3f_0/4$), suppressing subharmonic ridges while naturally decaying to zero by the 5th valley.

## Repository Structure

```
├── arshls_ptdb_tug_full_evaluation.ipynb  # Primary reproducible Colab/Jupyter notebook
├── conference_101719.tex                 # IEEE conference manuscript (clean, warning-free)
├── references.bib                         # Complete BibTeX bibliography
├── figures/
│   ├── fig_salience_surface_contrast.pdf  # 2D salience landscape comparison
│   ├── fig_noise_robustness.pdf           # AWGN SNR benchmark vs. SwiftF0 & Praat
│   └── fig_ablation_curves.pdf            # Parameter sensitivity analysis
└── README.md

```

## Quickstart & Notebook Execution

### 1. Requirements

Install standard scientific audio dependencies:

```
pip install numpy scipy librosa numba datasets matplotlib soundfile

```

### 2. Running the Complete Benchmark Notebook

Open and run `arshls_ptdb_tug_full_evaluation.ipynb` in Google Colab or your local Jupyter environment:

1. **Preprocessing (Cell 5):** Streams PTDB-TUG directly from Hugging Face (`gilkeyio/ptdb-tug`), downsamples to $16\text{ kHz}$, extracts STFT slices, and creates a local `.npz` cache.

2. **ARS Optimization (Cell 6):** Runs Numba-accelerated Augmented Random Search across the 5 speaker-disjoint folds.

3. **Figures & Tables (Cells 8–12):** Automatically generates the publication-ready LaTeX tables, AWGN noise curves, and 2D salience energy landscapes.

### 3. Minimal Python Inference Implementation

```
import numpy as np
from numba import njit

# Learned universal weights (PTDB-TUG 5-fold mean)
W = np.array([0.610, 0.394, 0.115, 0.326], dtype=np.float32)
B = np.array([0.452, 0.363, 0.206, 0.076, 0.044], dtype=np.float32)

@njit(fastmath=True)
def estimate_f0_frame(log_spec, fs=16000.0, n_fft=2048, min_bin=6, max_bin=64):
    freq_res = fs / n_fft
    best_salience = -1e9
    best_k = min_bin
    
    # Evaluate candidate fundamental bins
    for k in range(min_bin, max_bin + 1):
        val = log_spec[k]
        val += W[0] * log_spec[k * 2] + W[1] * log_spec[k * 3]
        val += W[2] * log_spec[k * 4] + W[3] * log_spec[k * 5]
        
        half_k = k >> 1
        is_odd = k & 1
        for m in range(5):
            idx = m * k + half_k
            inter = 0.5 * (log_spec[idx] + log_spec[idx + 1]) if is_odd else log_spec[idx]
            val -= B[m] * inter
            
        if val > best_salience:
            best_salience = val
            best_k = k
            
    # Sub-bin parabolic refinement
    left = log_spec[best_k - 1]
    center = log_spec[best_k]
    right = log_spec[best_k + 1]
    denom = left - 2.0 * center + right
    delta = 0.5 * (left - right) / denom if denom < -1e-7 else 0.0
    
    return (best_k + delta) * freq_res

```

## 📖 Citation

If you use ARS-HLS in your research or edge DSP pipeline, please cite:

```
@inproceedings{soreq2026arshls,
  author    = {Asaf Soreq},
  title     = {{ARS-HLS}: Real-Time Pitch Estimation via Augmented Random Search},
  booktitle = {IEEE International Workshop on Machine Learning for Signal Processing (MLSP)},
  year      = {2026}
}

```

## Licensing

This project and its reference implementations are dual-licensed:

1. **Academic and Open-Source Use:** Licensed under the [GNU General Public License v3.0 (GPLv3)](LICENSE). Free for research, education, and open-source projects conforming to copyleft terms.
2. **Commercial and Proprietary Licensing:** For integration into proprietary software, closed-source game engines, commercial audio plugins (VST/AU), or embedded firmware without GPLv3 copyleft obligations, commercial licenses and customized C++/fixed-point implementations are available upon request.

For commercial licensing inquiries, contact `asaf.soreq@gmail.com`.
