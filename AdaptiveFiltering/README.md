# Advanced Audio Filtering Suite

## Overview

This project provides a rigorous numerical framework for denoising 1D acoustic signals using a variety of filtering kernels. Developed in Julia, the suite compares linear diffusion-based methods (Gaussian), spectral-domain surgical methods (Butterworth), and non-linear rank-order statistics (Median) to evaluate their performance against stochastic and impulsive noise profiles.

The suite includes **automatic parameter optimization** via SNR maximization, ensuring optimal denoising for your specific signal characteristics.

## 1. Mathematical Background

### 1.1 Signal Model

We consider a discretised temporal signal $\vec{s} \in \mathbb{R}^L$ (the ground truth). The observed noisy signal $\vec{x}$ is modelled as:

$$\vec{x}[n] = \vec{s}[n] + \vec{\eta}[n] + \vec{\zeta}[n]$$

Where:
- $\vec{\eta} \sim \mathcal{N}(0, \nu^2)$ is Additive White Gaussian Noise (AWGN).
- $\vec{\zeta}$ represents impulsive noise (clicks), modelled as a sparse vector of high-amplitude Dirac-like spikes.

### 1.2 The Filtering Kernels

**A. Gaussian Filter (Diffusion)**

A linear convolution operator providing smooth noise reduction. The discrete kernel $\vec{h}$ is defined by:

$$h[k] = \frac{\exp\left(-\frac{k^2}{2\sigma^2}\right)}{\sum_{j=-K}^{K} \exp\left(-\frac{j^2}{2\sigma^2}\right)}, \quad |k| \le K = \lceil 3\sigma \rceil$$

This ensures unity gain at DC and zero-phase delay due to kernel symmetry. Symmetric padding is used to avoid edge discontinuities.

**B. Butterworth Filter (Spectral Cut-off)**

A 4th-order ($n=4$) IIR filter designed for a maximally flat response in the pass-band:

$$|H(f)|^2 = \frac{1}{1 + \left(\frac{f}{f_c}\right)^{2n}}$$

where $n=4$, yielding an 8th-power roll-off. Implemented via a forward-backward pass (`filtfilt`) to ensure zero-phase distortion.

**C. Median Filter (Non-linear Rejection)**

A rank-order operator that replaces each sample with the median of its neighbourhood:

$$y_{filt}[n] = \text{median}\left( \{x[n-k], \dots, x[n+k]\} \right)$$

Exceptional at rejecting impulsive outliers ($\vec{\zeta}$) without diffusing the error into neighbouring samples.

## 2. Technical Specifications

### 2.1 Parameter Optimization

This suite performs **automatic parameter optimization** by sweeping each filter's parameter space and maximizing the Signal-to-Noise Ratio (SNR). The optimization ranges are:

| Filter      | Parameter | Search Range       | Step Size |
|-------------|-----------|-------------------|-----------|
| Gaussian    | $\sigma$  | 0.5 - 3.0 samples | 0.1       |
| Butterworth | $f_c$     | 500 - 3500 Hz     | 100 Hz    |
| Median      | Window    | 3 - 15 samples    | 2 (odd)   |

### 2.2 Typical Optimized Parameters

On the default test signal (speech sample from Free Spoken Digit Dataset):

| Method      | Parameter | Optimized Value | Physical Significance                |
|-------------|-----------|-----------------|--------------------------------------|
| Gaussian    | $\sigma$  | ~1.3 samples    | Smoothing width (time-domain)        |
| Butterworth | $f_c$     | ~700 Hz         | Cut-off frequency (signal-dependent) |
| Median      | Window    | 5 samples       | Neighbourhood radius (must be odd)   |

**Important Notes:**
- **Sampling Rate** ($f_s$): Automatically detected from source (typically 8 kHz for speech).
- **Signal Duration**: ~3 seconds (speech digit sample).
- **Butterworth $f_c$**: Highly signal-dependent. Speech samples may optimize to 700-1500 Hz depending on content. Music or broadband signals typically optimize to 2000-4000 Hz.

### 2.3 Performance Metric (SNR)

We quantify denoising efficiency using the Signal-to-Noise Ratio (SNR):

$$\text{SNR}_{dB} = 10 \log_{10} \left( \frac{\sum \vec{s}[n]^2}{\sum (\vec{s}[n] - \vec{y}[n])^2} \right)$$

## 3. Usage & Implementation

### 3.1 Prerequisites

```julia
using Pkg
Pkg.add(["WAV", "Downloads", "Plots", "FFTW", "DSP"])
```

### 3.2 Execution

```bash
git clone https://github.com/bastien-bodin/advanced-audio-filters.git
cd advanced-audio-filters
julia advanced_filters_optimized.jl
```

The script will:
1. Download the test audio sample (if not present)
2. Synthesize noisy input (AWGN + impulsive clicks)
3. **Optimize all filter parameters automatically**
4. Apply optimized filters
5. Export audio files and diagnostic plots

## 4. Expected Outputs & Performance

### 4.1 Audio Files (.wav)

- `0_pure_reference.wav`: Original clean speech.
- `1_noisy_input.wav`: Input with AWGN and impulsive clicks.
- `2_filtered_gaussian.wav`: Result of diffusion-based smoothing.
- `3_filtered_butterworth.wav`: Result of sharp spectral cut-off.
- `4_filtered_median.wav`: Result of non-linear outlier rejection.

### 4.2 Diagnostic Plots

**`optimization_curves.png`** (1500×450, 300 DPI):
- Three panels showing SNR vs. parameter for each filter
- Red markers indicate optimal parameter values
- Validates convex optimization landscapes

**`advanced_comparison_highres.png`** (1000×1000, 300 DPI, 2×1 layout):
- **Top Panel (PSD)**: Power Spectral Density comparison (log scale).
- **Bottom Panel (Time)**: 25 ms excerpt (adaptive high-noise region) showing impulse rejection.

### 4.3 Typical SNR Performance

On the provided test signal (speech + AWGN + clicks):

| Method      | SNR (dB) | Typical Gain |
|-------------|----------|--------------|
| Noisy Input | ~5-6     | —            |
| Gaussian    | ~10-11   | +5 dB        |
| Butterworth | ~10-11   | +5 dB        |
| Median      | ~10      | +4-5 dB      |

*Note: Exact values depend on stochastic noise realisation. All three methods achieve similar performance (~+5 dB gain) on this balanced noise profile.*

## 5. Interpretation of Results

### 5.1 Optimization Curves

**Gaussian Curve:**
- Should exhibit clear convex shape with single maximum
- Optimal $\sigma$ balances noise suppression vs. signal preservation
- Under-smoothing (low $\sigma$): residual high-frequency noise
- Over-smoothing (high $\sigma$): attenuation of transients

**Butterworth Curve:**
- Typically shows monotonic decrease after optimal $f_c$
- Optimal $f_c$ depends on signal spectral content:
  - Narrowband speech: 700-1200 Hz
  - Broadband speech: 1200-1800 Hz
  - Music: 2000-4000 Hz
- If $f_c$ too low: signal distortion (muffled)
- If $f_c$ too high: residual high-frequency noise

**Median Curve:**
- Convex with maximum at small window sizes (5-7 samples)
- Window too small: insufficient outlier rejection
- Window too large: harmonic distortion

### 5.2 Comparative Performance

All three filters achieve similar SNR gains (~+5 dB) on the test signal because the noise profile (moderate AWGN + sparse clicks) does not strongly favor any single approach. Selection criteria:

- **Gaussian**: Best all-around choice for balanced noise. Smooth frequency roll-off, no ringing artifacts.
- **Butterworth**: Best for preserving specific frequency bands. Sharp cut-off allows maximal noise rejection above $f_c$.
- **Median**: Best for impulsive-dominated noise. Non-linear operation excels at click removal but less effective on continuous noise.

## 6. Summary of Applications

- **Gaussian**: Best for stationary background hiss (ventilation, thermal noise, tape hiss).
- **Butterworth**: Best for maintaining vocal brilliance and harmonic content while removing high-frequency noise.
- **Median**: Essential for impulsive artifacts (vinyl pops, sensor glitches, transmission errors, digital clicks).

## 7. Known Limitations

- **Gaussian**: Tends to over-smooth sharp transients (plosives, consonants). Slow spectral roll-off.
- **Butterworth**: Potential ringing artifacts near discontinuities (Gibbs phenomenon). Requires careful $f_c$ selection.
- **Median**: May distort harmonic structures if window size is too large (> 7 samples at 8 kHz). Computationally expensive for large windows.
- **All methods**: Assume stationary noise statistics. Performance degrades on non-stationary or time-varying noise.

## 8. Customization

### 8.1 Using Your Own Audio

Replace the `load_audio()` function with your own file path:

```julia
function load_audio()
    y, fs = wavread("your_audio_file.wav")
    y_vec = size(y, 2) > 1 ? vec(mean(y, dims=2)) : vec(y)
    max_val = maximum(abs.(y_vec))
    y_normalized = max_val > 0 ? Float64.(y_vec) / max_val : Float64.(y_vec)
    return y_normalized, Float64(fs)
end
```

### 8.2 Adjusting Noise Levels

Modify the constants at the top of the script:

```julia
const AWGN_AMPLITUDE = 0.08      # Increase for more Gaussian noise
const NUM_CLICKS = 25            # Increase for more impulsive spikes
const CLICK_AMPLITUDE = 0.8      # Increase spike intensity
```

### 8.3 Refining Optimization Ranges

For finer optimization or different signal types:

```julia
sigma_range = 0.5:0.05:3.0       # Finer Gaussian search (step 0.05)
fc_range = 500.0:50.0:3500.0     # Finer Butterworth search (step 50 Hz)
window_range = 3:2:21            # Extend Median search to window 21
```

## 9. Algorithm Complexity

| Filter      | Time Complexity | Space Complexity | Notes                          |
|-------------|-----------------|------------------|--------------------------------|
| Gaussian    | $O(N \cdot K)$  | $O(N + K)$       | $K = \lceil 3\sigma \rceil$    |
| Butterworth | $O(N)$          | $O(N)$           | IIR recursive implementation   |
| Median      | $O(N \cdot W \log W)$ | $O(W)$     | $W$ = window size              |

Where $N$ is the signal length.

## 10. References

- Butterworth, S. (1930). "On the Theory of Filter Amplifiers". *Wireless Engineer*, 7: 536–541.
- Gonzalez, R. C. & Woods, R. E. (2008). *Digital Image Processing* (3rd ed.). Prentice Hall. (Median filtering theory)
- Oppenheim, A. V. & Schafer, R. W. (2009). *Discrete-Time Signal Processing* (3rd ed.). Prentice Hall.

## Author: Bastien Bodin

Specialisation: Physics, CFD, and Numerical Analysis  
GitHub: [bastien-bodin](https://github.com/bastien-bodin)  
Contact: bastien.bodin@univ-reims.fr
