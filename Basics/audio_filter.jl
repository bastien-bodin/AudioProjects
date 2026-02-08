using Plots
using Statistics
using FFTW

# --- 1. Signal Generation ---
const FS = 44100
const DURATION = 0.05 
const FREQ = 440.0
const TIME = 0:(1/FS):(DURATION - 1/FS)

pure_signal = sin.(2 * π * FREQ .* TIME)
noisy_signal = pure_signal + 0.4 * randn(length(pure_signal))

# --- 2. Filter Implementations ---

# Recursive Moving Average (O(L))
function apply_recursive_ma(input_vec::Vector{Float64}, n::Int)
    len = length(input_vec)
    out = zeros(len)
    current_sum = sum(input_vec[1:n])
    out[n] = current_sum / n
    for i in (n + 1):len
        current_sum += input_vec[i] - input_vec[i - n]
        out[i] = current_sum / n
    end
    return out, div(n, 2) # Return signal and phase delay
end

# Gaussian Filter (O(L*M))
function apply_gaussian(input_vec::Vector{Float64}, σ::Float64)
    half_w = Int(ceil(3 * σ))
    kernel = [exp(-k^2 / (2 * σ^2)) for k in -half_w:half_w]
    kernel ./= sum(kernel)
    
    len = length(input_vec)
    out = zeros(len)
    for n in (half_w + 1):(len - half_w)
        for k in 1:length(kernel)
            out[n] += input_vec[n - half_w + k - 1] * kernel[k]
        end
    end
    return out, half_w
end

# --- 3. Metrics ---

function get_adjusted_snr(ref, filt, delay)
    r = ref[1:(end - delay)]
    f = filt[(delay + 1):end]
    return 10 * log10(var(r) / var(r - f))
end

# --- 4. Parameter Sweep ---

sigmas = 0.5:0.5:30.0
snr_history = Float64[]

for σ in sigmas
    f, d = apply_gaussian(noisy_signal, σ)
    push!(snr_history, get_adjusted_snr(pure_signal, f, d))
end

best_σ = sigmas[argmax(snr_history)]
best_filtered, best_d = apply_gaussian(noisy_signal, best_σ)


# --- 5. Frequency Domain Calculation ---
function get_psd(sig, fs)
    n = length(sig)
    # Magnitude squared of the FFT
    freqs = fftfreq(n, fs)
    power = abs.(fft(sig)).^2
    # Return only positive frequencies
    idx = freqs .>= 0
    return freqs[idx], power[idx]
end

f_axis, p_noisy = get_psd(noisy_signal, FS)
_, p_filtered = get_psd(best_filtered, FS)

# --- 6. Visualisation (PNG Export) ---

# Top plot: SNR Optimization
p1 = plot(sigmas, snr_history, title="SNR vs Sigma", 
          xlabel="Sigma", ylabel="SNR (dB)", label="Adjusted SNR", lw=2)
vline!([best_σ], label="Optimum", ls=:dash)

# Plot 2: Frequency Domain (PSD)
# We use log scale (dB) for power to see the noise floor clearly
p2 = plot(f_axis, 10*log10.(p_noisy), label="Noisy PSD", color=:red, alpha=0.5)
plot!(p2, f_axis, 10*log10.(p_filtered), label="Filtered PSD", color=:blue, lw=1.5)
xlims!(p2, (0, 10000)) # Zoom on 0-10kHz to see the 440Hz peak
title!(p2, "Frequency Space (Power Spectral Density)")
xlabel!(p2, "Frequency (Hz)")
ylabel!(p2, "Power (dB)")

# Bottom plot: Aligned Waveforms
# We shift the filtered signal index to align visually with pure_signal
p3 = plot(TIME[1:400], pure_signal[1:400], label="Pure", color=:black)
plot!(p3, TIME[1:400], noisy_signal[1:400], label="Noisy", alpha=0.3, color=:red)
plot!(p3, TIME[1:400], best_filtered[(best_d+1):(best_d+400)], 
      label="Optimised Gaussian", color=:blue, lw=2)
title!(p3, "Time Domain (Aligned)")

final_plt = plot(p1, p2, p3, layout=(3,1), size=(800, 700))
savefig(final_plt, "gaussian_audio_prototype.png")

println("Processing complete.")
println("Best Sigma: $best_σ")
println("Max SNR: $(round(maximum(snr_history), digits=2)) dB")