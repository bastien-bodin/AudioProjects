using WAV
using Downloads
using Statistics
using Plots
using FFTW
using DSP 
using LinearAlgebra

# Use the GR backend for high-quality scientific plotting
gr()

# === CONFIGURATION PARAMETERS ===
const AWGN_AMPLITUDE = 0.08      # Gaussian noise std dev
const NUM_CLICKS = 25            # Number of impulsive spikes
const CLICK_AMPLITUDE = 0.8      # Spike amplitude

# === AUDIO LOADING ===

function load_audio()
    url = "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/0_jackson_0.wav"
    local_file = "speech_sample.wav"
    
    if !isfile(local_file)
        println("Downloading sample audio...")
        Downloads.download(url, local_file)
    end
    
    y, fs = wavread(local_file)
    y_vec = size(y, 2) > 1 ? vec(mean(y, dims=2)) : vec(y)
    
    # Normalize if signal is non-zero
    max_val = maximum(abs.(y_vec))
    y_normalized = max_val > 0 ? Float64.(y_vec) / max_val : Float64.(y_vec)
    
    return y_normalized, Float64(fs)
end

# === FILTER IMPLEMENTATIONS ===

function gaussian_filter(x::Vector{Float64}, σ::Float64)
    hw = Int(ceil(3 * σ))
    kernel = [exp(-k^2 / (2 * σ^2)) for k in -hw:hw]
    kernel ./= sum(kernel)
    
    # Symmetric padding to avoid edge discontinuities
    padded = [reverse(x[2:hw+1]); x; reverse(x[end-hw:end-1])]
    out = zeros(length(padded))
    
    for n in (hw + 1):(length(padded) - hw)
        out[n] = dot(padded[(n - hw):(n + hw)], kernel)
    end
    
    return out[(hw + 1):(end - hw)]
end

function butterworth_filter(x::Vector{Float64}, fs::Float64, fc::Float64)
    Wn = clamp(fc / (fs / 2), 0.001, 0.999)
    responsetype = Lowpass(Wn)
    designmethod = Butterworth(4)
    return filtfilt(digitalfilter(responsetype, designmethod), x)
end

function median_filter(x::Vector{Float64}, window_size::Int)
    n = length(x)
    out = copy(x)
    half_w = div(window_size, 2)
    
    for i in (half_w + 1):(n - half_w)
        out[i] = median(x[(i - half_w):(i + half_w)])
    end
    
    return out
end

function get_snr(ref::Vector{Float64}, test::Vector{Float64})
    res = ref - test
    signal_power = mean(ref.^2)
    noise_power = mean(res.^2)
    return 10 * log10((signal_power + 1e-12) / (noise_power + 1e-12))
end

# === PROCESSING PIPELINE ===

println("\n" * "="^60)
println("  ADVANCED AUDIO FILTERING SUITE - WITH OPTIMIZATION")
println("="^60 * "\n")

clean, fs = load_audio()
println("Audio loaded: $(length(clean)) samples at $(Int(fs)) Hz\n")

# Synthesize noisy input
println("Synthesizing noisy signal...")
noisy = clean + AWGN_AMPLITUDE * randn(length(clean))
for _ in 1:NUM_CLICKS
    noisy[rand(1:length(noisy))] += (rand() > 0.5 ? CLICK_AMPLITUDE : -CLICK_AMPLITUDE)
end

snr_input = get_snr(clean, noisy)
println("Input SNR: $(round(snr_input, digits=2)) dB\n")

# === PARAMETER OPTIMIZATION ===

println("="^60)
println("  PARAMETER OPTIMIZATION")
println("="^60 * "\n")

# --- Gaussian σ optimization ---
println("Optimizing Gaussian σ...")
sigma_range = 0.5:0.1:3.0
snr_gaussian_history = Float64[]

for σ in sigma_range
    y_gauss = gaussian_filter(noisy, σ)
    push!(snr_gaussian_history, get_snr(clean, y_gauss))
end

optimal_sigma_idx = argmax(snr_gaussian_history)
optimal_sigma = sigma_range[optimal_sigma_idx]
optimal_snr_gauss = snr_gaussian_history[optimal_sigma_idx]

println("  ✓ Optimal σ: $(round(optimal_sigma, digits=2)) samples")
println("    SNR: $(round(optimal_snr_gauss, digits=2)) dB")
println("    Gain: +$(round(optimal_snr_gauss - snr_input, digits=2)) dB\n")

# --- Butterworth fc optimization ---
println("Optimizing Butterworth fc...")
fc_range = 500.0:100.0:3500.0
snr_butterworth_history = Float64[]

for fc in fc_range
    y_butter = butterworth_filter(noisy, fs, fc)
    push!(snr_butterworth_history, get_snr(clean, y_butter))
end

optimal_fc_idx = argmax(snr_butterworth_history)
optimal_fc = fc_range[optimal_fc_idx]
optimal_snr_butter = snr_butterworth_history[optimal_fc_idx]

println("  ✓ Optimal fc: $(round(optimal_fc, digits=1)) Hz")
println("    SNR: $(round(optimal_snr_butter, digits=2)) dB")
println("    Gain: +$(round(optimal_snr_butter - snr_input, digits=2)) dB\n")

# --- Median window optimization ---
println("Optimizing Median window...")
window_range = 3:2:15  # Must be odd
snr_median_history = Float64[]

for w in window_range
    y_med = median_filter(noisy, w)
    push!(snr_median_history, get_snr(clean, y_med))
end

optimal_window_idx = argmax(snr_median_history)
optimal_window = window_range[optimal_window_idx]
optimal_snr_median = snr_median_history[optimal_window_idx]

println("  ✓ Optimal window: $(optimal_window) samples")
println("    SNR: $(round(optimal_snr_median, digits=2)) dB")
println("    Gain: +$(round(optimal_snr_median - snr_input, digits=2)) dB\n")

# === APPLY OPTIMAL FILTERS ===

println("="^60)
println("  APPLYING OPTIMAL FILTERS")
println("="^60 * "\n")

y_gauss  = gaussian_filter(noisy, optimal_sigma)
y_butter = butterworth_filter(noisy, fs, optimal_fc)
y_median = median_filter(noisy, optimal_window)

# === AUDIO EXPORT ===

println("Exporting audio files...")
fs_int = Int(fs)

wavwrite(clean,    "0_pure_reference.wav",       Fs=fs_int)
wavwrite(noisy,    "1_noisy_input.wav",          Fs=fs_int)
wavwrite(y_gauss,  "2_filtered_gaussian.wav",    Fs=fs_int)
wavwrite(y_butter, "3_filtered_butterworth.wav", Fs=fs_int)
wavwrite(y_median, "4_filtered_median.wav",      Fs=fs_int)

println("✓ Audio files exported\n")

# === PERFORMANCE SUMMARY ===

println("="^60)
println("  PERFORMANCE SUMMARY")
println("="^60 * "\n")

println("┌─────────────────┬──────────┬────────────────┬──────────┐")
println("│ Method          │ SNR (dB) │ Parameter      │ Value    │")
println("├─────────────────┼──────────┼────────────────┼──────────┤")
println("│ Noisy Input     │ $(rpad(round(snr_input, digits=2), 8)) │ -              │ -        │")
println("│ Gaussian        │ $(rpad(round(optimal_snr_gauss, digits=2), 8)) │ σ              │ $(rpad(round(optimal_sigma, digits=2), 8)) │")
println("│ Butterworth     │ $(rpad(round(optimal_snr_butter, digits=2), 8)) │ fc             │ $(rpad(round(optimal_fc, digits=1), 8)) │")
println("│ Median          │ $(rpad(round(optimal_snr_median, digits=2), 8)) │ window         │ $(rpad(optimal_window, 8)) │")
println("└─────────────────┴──────────┴────────────────┴──────────┘")
println()

# === VISUALIZATION ===

println("="^60)
println("  GENERATING PLOTS")
println("="^60 * "\n")

function get_psd(sig, fs)
    n = length(sig)
    freqs = fftfreq(n, fs)
    P = 10 * log10.(abs.(fft(sig)).^2 .+ 1e-10)
    return freqs, P
end

# Compute PSDs
f_full, p_pure   = get_psd(clean, fs)
_,      p_noisy  = get_psd(noisy, fs)
_,      p_gauss  = get_psd(y_gauss, fs)
_,      p_butter = get_psd(y_butter, fs)
_,      p_median = get_psd(y_median, fs)

# Filter to display range
idx = (f_full .> 0) .& (f_full .< 6000)
f_ax = f_full[idx]
p_pure, p_noisy, p_gauss, p_butter, p_median = 
    p_pure[idx], p_noisy[idx], p_gauss[idx], p_butter[idx], p_median[idx]

# Plotting defaults
default(
    titlefont = (14, "Arial"),
    guidefont = (12, "Arial"),
    tickfont = (10, "Arial"),
    legendfontsize = 9,
    grid = true,
    frame = :box,
    lw = 1.2
)

# === OPTIMIZATION CURVES PLOT ===

println("Creating optimization curves...")

p_optim = plot(layout=(1, 3), size=(1500, 450), margin=6Plots.mm)

# Gaussian optimization curve
plot!(p_optim[1], collect(sigma_range), snr_gaussian_history, 
      lw=2.5, color=:blue, label="SNR(σ)")
scatter!(p_optim[1], [optimal_sigma], [optimal_snr_gauss],
         markersize=10, color=:red, markerstrokewidth=2, 
         markerstrokecolor=:white, label="Optimal")
title!(p_optim[1], "Gaussian σ Optimization")
xlabel!(p_optim[1], "σ (samples)")
ylabel!(p_optim[1], "SNR (dB)")
vline!(p_optim[1], [optimal_sigma], ls=:dash, lw=1.5, color=:red, alpha=0.5, label="")

# Butterworth fc optimization curve
plot!(p_optim[2], collect(fc_range), snr_butterworth_history,
      lw=2.5, color=:green, label="SNR(fc)")
scatter!(p_optim[2], [optimal_fc], [optimal_snr_butter],
         markersize=10, color=:red, markerstrokewidth=2,
         markerstrokecolor=:white, label="Optimal")
title!(p_optim[2], "Butterworth fc Optimization")
xlabel!(p_optim[2], "Cutoff Frequency (Hz)")
ylabel!(p_optim[2], "SNR (dB)")
vline!(p_optim[2], [optimal_fc], ls=:dash, lw=1.5, color=:red, alpha=0.5, label="")

# Median window optimization curve
plot!(p_optim[3], collect(window_range), snr_median_history,
      lw=2.5, color=:orange, label="SNR(window)")
scatter!(p_optim[3], [optimal_window], [optimal_snr_median],
         markersize=10, color=:red, markerstrokewidth=2,
         markerstrokecolor=:white, label="Optimal")
title!(p_optim[3], "Median Window Optimization")
xlabel!(p_optim[3], "Window Size (samples)")
ylabel!(p_optim[3], "SNR (dB)")
vline!(p_optim[3], [optimal_window], ls=:dash, lw=1.5, color=:red, alpha=0.5, label="")

savefig(p_optim, "optimization_curves.png")
println("✓ optimization_curves.png saved")

# === SPECTRAL AND TEMPORAL COMPARISON ===

println("Creating spectral and temporal comparison...")

# Spectral comparison
p1 = plot(f_ax, p_noisy, label="Noisy", color=:red, alpha=0.15, lw=1.5)
plot!(p1, f_ax, p_pure, label="Pure", color=:black, alpha=0.7, lw=1.8)
plot!(p1, f_ax, p_gauss,  
      label="Gaussian ($(round(optimal_snr_gauss, digits=1)) dB, σ=$(round(optimal_sigma, digits=1)))", 
      color=:blue, lw=1.3)
plot!(p1, f_ax, p_butter, 
      label="Butterworth ($(round(optimal_snr_butter, digits=1)) dB, fc=$(round(optimal_fc, digits=0))Hz)", 
      color=:green, lw=1.3)
plot!(p1, f_ax, p_median, 
      label="Median ($(round(optimal_snr_median, digits=1)) dB, w=$(optimal_window))", 
      color=:orange, ls=:dash, lw=1.3)
title!(p1, "Spectral Analysis with Optimized Parameters")
ylabel!(p1, "Power (dB)")

# Time-domain zoom (adaptive: find high-activity region)
spike_activity = abs.(diff(noisy))
window_size = min(600, div(length(spike_activity), 2))
window_sums = [sum(spike_activity[i:i+window_size]) for i in 1:(length(spike_activity)-window_size)]
zoom_start = argmax(window_sums)
zoom_idx = zoom_start:(zoom_start + window_size)

t_z = (0:length(zoom_idx)-1) ./ fs .* 1000  # ms

p2 = plot(t_z, clean[zoom_idx], label="Pure", color=:black, lw=2.5)
plot!(p2, t_z, noisy[zoom_idx], label="Noisy", color=:red, alpha=0.25, lw=1.5)
plot!(p2, t_z, y_gauss[zoom_idx], label="Gaussian", color=:blue, lw=1.3)
plot!(p2, t_z, y_butter[zoom_idx], label="Butterworth", color=:green, lw=1.3)
plot!(p2, t_z, y_median[zoom_idx], label="Median", color=:orange, ls=:dash, lw=1.3)
title!(p2, "Time Domain Fidelity: Impulse Rejection")
ylims!(p2, -0.3, 0.3)
xlabel!(p2, "Time (ms)")
ylabel!(p2, "Amplitude")

# Save combined plot
final_plot = plot(p1, p2, layout=(2,1), size=(1000, 1000), margin=8Plots.mm, dpi=300)
savefig(final_plot, "advanced_comparison_highres.png")
savefig(final_plot, "advanced_comparison_highres.pdf")

println("✓ advanced_comparison_highres.png saved")
println("✓ advanced_comparison_highres.pdf saved")

# === COMPLETION ===

println("\n" * "="^60)
println("  ALL OUTPUTS SUCCESSFULLY GENERATED")
println("="^60)
println("\nGenerated files:")
println("  • 5 audio files (0_pure_reference.wav → 4_filtered_median.wav)")
println("  • optimization_curves.png")
println("  • advanced_comparison_highres.png")
println("  • advanced_comparison_highres.pdf")
println("\n" * "="^60 * "\n")