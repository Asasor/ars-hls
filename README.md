# ARS-HPS: Universal O(1) Harmonic Pitch Tracking for Real-Time and Edge DSP

**Author:** Asaf Soreq
**Date Established:** November 18, 2026
**Target Venue:** IEEE MLSP 

## Intellectual Property Precedence Claim
This repository establishes prior art and academic precedence for a novel, stateless, $O(1)$ memory complexity fundamental frequency ($F_0$) estimator. The architecture is designed to unlock true sub-10ms real-time processing on standard CPUs while scaling natively to bare-metal edge microcontrollers (e.g., ESP32) without modification.

### Core Architectural Novelties:
1. **Stateless O(1) Inference:** Complete elimination of $O(N)$ historical state tracking (e.g., Viterbi decoding). On standard hardware, this reduces inference from offline timescales (~3-4 seconds for pYIN) to true real-time timescales (~0.01s), preserving maximal CPU headroom for concurrent applications like DAWs and game engines.
2. **Log-Domain Spatial HPS:** Evaluation of the Harmonic Product Spectrum strictly in the log-domain to map transcendental multiplication to ultra-low-latency SIMD addition.
3. **The Anchor Rule Formulation:** Constraining the optimization search space by strictly locking the fundamental weight ($W_1 = 1.0$) and bounding upper harmonics ($W_2 \dots W_5 \in [0.0, 1.0]$). This mathematical constraint prevents the memoryless algorithm from collapsing onto dominant human formants.
4. **Offline ARS Generalization:** Utilizing offline Augmented Random Search (Stochastic Hill Climbing) across pooled male and female datasets (LibriSpeech) to discover a universal, static harmonic weight vector, proving temporal smoothing is unnecessary for robust pitch tracking.

### Verified Empirical Benchmarks (vs. librosa.pyin):
* **Latency & Computational Speedup:** Achieved a ~1,440x speedup over pYIN on training splits and ~936x on unseen test splits (executing in ~0.01 seconds vs. pYIN's multi-second latency).
* **Unseen Test Data Generalization (libri2):** Reduced octave errors to 1.9% on unseen female speech profiles with zero dynamic heap allocation.
