# Gaussian Audio Denoising Prototype

## Abstract

This repository hosts a rigorous implementation of a Gaussian Low-Pass Filter for 1D audio signal processing, developed in Julia. The project serves as a prototype to demonstrate the impact of kernel smoothing width ($\sigma$) on signal integrity and noise suppression.

The core algorithm implements a discrete convolution with a normalized Gaussian kernel and performs a parameter sweep to identify the optimal $\sigma$ that maximizes the Adjusted Signal-to-Noise Ratio (SNR), accounting for the inherent phase delay of Linear Time-Invariant (LTI) filters.

## 1. Theoretical Framework

### 1.1 Signal Model

We consider a discrete temporal domain $\mathcal{T} = \{t_n\}_{n=0}^{L-1}$ with a uniform sampling interval $\Delta t = 1/f_s$. The observed signal vector $\vec{x}$ is modeled as the superposition of a deterministic harmonic source and stochastic noise:

$$x[n] = s[n] + \eta[n]$$

Where:
- $s[n] = A \sin(2\pi f_0 n \Delta t)$ is the ground truth signal ($f_0 = 440$ Hz).
- $\eta[n] \sim \mathcal{N}(0, \nu^2)$ is Additive White Gaussian Noise (AWGN).

### 1.2 The Discrete Gaussian Kernel

The smoothing operation is defined by the convolution kernel $\vec{h}$. While derived from the continuous Gaussian PDF, the discrete implementation requires strict energy conservation.

The kernel coefficients are defined over a finite support $k \in \{-K, \dots, K\}$, where the half-width is determined by the truncation criterion $K = \lceil 3\sigma \rceil$. This truncation captures $\approx 99.7\%$ of the spectral energy.

**Normalization Condition:**

To ensure the filter has a Unity Gain at DC (0 Hz), we enforce the partition of unity. This prevents the filter from artificially attenuating the signal amplitude:

$$h[k] = \frac{\exp\left(-\frac{k^2}{2\sigma^2}\right)}{\sum_{j=-K}^{K} \exp\left(-\frac{j^2}{2\sigma^2}\right)}$$

### 1.3 Convolution and Phase Delay

The filtered output vector $\vec{y}$ is computed via discrete convolution:

$$y[n] = (\vec{x} * \vec{h})[n] = \sum_{k=-K}^{K} x[n-k] \cdot h[k]$$

Because the Gaussian kernel is symmetric ($h[k] = h[-k]$), the filter exhibits Linear Phase behavior. The resulting group delay $\tau$ is deterministic and strictly equal to the kernel half-width:

$$\tau = K = \lceil 3\sigma \rceil$$

To compute the SNR accurately, the filtered output is time-shifted by $-\tau$ to align strictly with the ground truth signal $\vec{s}$.

## 2. Algorithm & Optimization Logic

The script does not rely on arbitrary parameter selection. Instead, it performs a Sensitivity Analysis by sweeping the smoothing parameter $\sigma$.

### 2.1 The Objective Function (Adjusted SNR)

We define the Adjusted SNR as the metric for optimization. Unlike standard SNR, this metric compensates for the filter's delay, isolating the denoising performance from the phase shift error.

$$\text{SNR}_{adj}(\sigma) = 10 \log_{10} \left( \frac{\text{Var}(\vec{s})}{\text{Var}(\vec{s} - \vec{y}_{aligned})} \right)$$

### 2.2 The Bias-Variance Trade-off

The optimization curve reveals the physical trade-off inherent in diffusion-based filtering:

- **Low $\sigma$ (Under-smoothing)**: High variance error. The kernel is too narrow to average out the high-frequency $\eta[n]$.
- **High $\sigma$ (Over-smoothing)**: High bias error. The kernel is so wide that it begins to attenuate the derivatives of the signal $s[n]$ (numerical dissipation).
- **Optimum $\sigma^*$**: The stationary point where the rate of noise suppression equals the rate of signal distortion.

## 3. Code Structure (audio_filter.jl)

The implementation is self-contained and leverages Julia's native performance for vector operations.

### 3.1 Dependencies

- **Plots.jl**: Visualisation pipeline for time-domain signals and SNR curves.
- **FFTW.jl**: Fast Fourier Transform library for Power Spectral Density (PSD) analysis.
- **Statistics**: Standard library for variance and mean computations.

### 3.2 Key Functions

**`apply_gaussian(input_vec::Vector, σ::Float64)`**

- **Input**: Noisy signal vector and smoothing length.
- **Process**:
  - Computes kernel width $K = \lceil 3\sigma \rceil$.
  - Generates normalized weights.
  - Performs $O(N \cdot K)$ convolution.
- **Output**: Filtered vector $\vec{y}$ and the integer delay $\tau$.

**`get_adjusted_snr(ref, filt, delay)`**

- **Input**: Ground truth, filtered signal, and calculated delay.
- **Process**:
  - Truncates the start/end of vectors to remove boundary artifacts.
  - Aligns vectors: `ref[1:end-delay]` vs `filt[delay+1:end]`.
  - Computes log-scale power ratio.
- **Output**: Scalar SNR value (dB).

**`get_psd(sig, fs)`**

- **Input**: Signal vector and sampling rate.
- **Process**: Computes the one-sided magnitude squared of the FFT.
- **Output**: Frequency axis and Power vector.

## 4. Visualisation Output

The script generates a composite diagnostic image `gaussian_audio_prototype.png` containing three panels:

- **SNR Optimization Curve**: Displays the convex optimization landscape, highlighting the optimal $\sigma^*$.
- **Power Spectral Density**: Log-scale frequency analysis showing the cut-off frequency behavior and noise floor suppression.
- **Time Domain Alignment**: Verification plot overlapping the Noisy, Pure, and Filtered signals (corrected for phase lag).

## 5. Usage

Clone the repository and execute the script in a standard Julia environment.
```git
git clone https://github.com/bastien-bodin/gaussian-audio-filter.git
cd gaussian-audio-filter
julia audio_filter.jl
```

**Requirements:**
```julia
using Pkg
Pkg.add(["Plots", "FFTW", "Statistics"])
```

## Author

**Bastien Bodin**  
PhD in Physics (Astrophysics & Computational Fluid Dynamics)  
Specialization: SPH modeling of cryolava flows on Europa.  
GitHub: [bastien-bodin](https://github.com/bastien-bodin)  
Contact: bastien.bodin@univ-reims.fr