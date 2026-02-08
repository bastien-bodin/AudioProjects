using WAV
using Downloads
using Statistics
using Plots
using FFTW
using LinearAlgebra # For dot product

# --- 1. Configuration & Loading ---

const FILENAME = "speech_sample.wav"
const OUTPUT_FILENAME = "denoised_output.wav"
const SAMPLE_URL = "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/0_jackson_0.wav"

function load_or_download_audio(filename)
    if !isfile(filename)
        println("Downloading sample audio...")
        try
            Downloads.download(SAMPLE_URL, filename)
        catch
            println("Error downloading audio sample.")
            return nothing, nothing
        end
    end
    y, fs = wavread(filename)
    # Convert to mono and ensure Float64 vector
    y_vec = size(y, 2) > 1 ? vec(mean(y, dims=2)) : vec(y)
    y_vec = Float64.(y_vec)
    # Normalize amplitude to [1, -1]
    return y_vec ./ (maximum(abs.(y_vec)) + 1e-9), Float64(fs)
end

# --- 2. Filter & Metrics ---

function apply_gaussian_filter(input_vec::Vector{Float64}, σ::Float64)
    # Physical radius of the kernel (truncation at 3 sigma)
    half_w = Int(ceil(3 * σ))
    k_range = -half_w:half_w
    
    # Generate and normalise the discrete Gaussian kernel
    kernel = [exp(-x^2 / (2 * σ^2)) for x in k_range]
    kernel ./= sum(kernel) # Strictly enforce Unit Gain
    
    len = length(input_vec)
    output = zeros(len)
    
    # Convolution: y[n] = sum(x[n-k] * h[k])
    # Reverse kernel for strict convolution (though symmetric)
    rev_kernel = reverse(kernel)
    for n in (half_w + 1):(len - half_w)
        output[n] = dot(input_vec[(n - half_w):(n + half_w)], rev_kernel)
    end
    return output, half_w
end

function calculate_metrics(ref::Vector{Float64}, test::Vector{Float64})
    # Error vector (residuals)
    res = ref - test
    
    # Root Mean Square Error
    rmse = sqrt(mean(res.^2))
    
    # Signal-to-Noise Ratio: 10 * log10(P_signal / P_noise)
    p_signal = mean(ref.^2)
    p_noise = mean(res.^2)
    snr = 10 * log10(p_signal / (p_noise + 1e-12))
    
    return snr, rmse
end

# --- 3. Optimization & Execution ---

clean_signal, fs = load_or_download_audio(FILENAME)

if clean_signal !== nothing
    # Simulation of noisy recording conditions (AWGN)
    noise_level = 0.1
    noisy_signal = clean_signal + noise_level * randn(length(clean_signal))

    # Define the range for the regularisation sweep
    sigma_range = 0.5:0.25:6.0
    snr_history = Float64[]
    
    println("Starting optimisation sweep for σ...")
    
    for σ in sigma_range
        filt, hw = apply_gaussian_filter(noisy_signal, σ)
        # Use simple hw slicing for alignment
        ref_valid = clean_signal[(hw + 1):(end - hw)]
        filt_valid = filt[(hw + 1):(end - hw)]
        
        # We only need SNR for the sweep optimization
        s, _ = calculate_metrics(ref_valid, filt_valid)
        push!(snr_history, s)
    end

    # Stationary point identification
    best_idx = argmax(snr_history)
    best_σ = sigma_range[best_idx]
    max_snr = snr_history[best_idx]
    
    println("Optimisation Complete.")
    println("Optimal Sigma (σ*): $best_σ")
    
    # Final run with optimal parameters
    final_filt, best_hw = apply_gaussian_filter(noisy_signal, best_σ)
    
    # Slicing valid portions for final analysis and metrics
    ref_final = clean_signal[(best_hw + 1):(end - best_hw)]
    noisy_final = noisy_signal[(best_hw + 1):(end - best_hw)]
    filt_final = final_filt[(best_hw + 1):(end - best_hw)]

    # Final Quantitative Analysis
    snr_in, rmse_in = calculate_metrics(ref_final, noisy_final)
    snr_out, rmse_out = calculate_metrics(ref_final, filt_final)
    
    println("\n--- Quantitative Results ---")
    println("Input SNR   : $(round(snr_in, digits=2)) dB")
    println("Output SNR  : $(round(snr_out, digits=2)) dB")
    println("SNR Gain    : +$(round(snr_out - snr_in, digits=2)) dB")
    println("RMSE Redux  : $(round((1 - rmse_out/rmse_in)*100, digits=1)) %")
    println("----------------------------\n")

    # --- 4. Visualisation ---
    
    p1 = plot(sigma_range, snr_history, title="SNR Optimisation Sweep",
              xlabel="Sigma (σ)", ylabel="SNR (dB)", label="Adjusted SNR", 
              lw=2, color=:green)
    vline!([best_σ], label="Optimal σ", ls=:dash, color=:black)

    # 2. Power Spectral Density (Enhanced with Pure Signal)
    function get_psd(sig, fs)
        n = length(sig)
        freqs = fftfreq(n, fs)
        P = 10 * log10.(abs.(fft(sig)).^2 .+ 1e-10)
        idx = freqs .> 0 .&& freqs .< 8000
        return freqs[idx], P[idx]
    end

    f_axis, p_noisy = get_psd(noisy_final, fs)
    _, p_filtered = get_psd(filt_final, fs)
    _, p_pure = get_psd(ref_final, fs) # Calculate Pure Signal PSD

    p2 = plot(f_axis, p_noisy, label="Noisy", color=:red, alpha=0.2)
    plot!(p2, f_axis, p_pure, label="Pure", color=:black, alpha=0.6, lw=1)
    plot!(p2, f_axis, p_filtered, label="Filtered (σ=$best_σ)", color=:blue, lw=1.5)
    title!(p2, "Frequency Space Analysis")
    ylabel!(p2, "Power (dB)")

    # 3. Time Domain Zoom
    peak_idx = argmax(abs.(ref_final))
    zoom_w = Int(floor(0.015 * fs)) 
    z_range = max(1, peak_idx-zoom_w):min(length(ref_final), peak_idx+zoom_w)
    t_ms = (0:(length(z_range)-1)) ./ fs .* 1000

    p3 = plot(t_ms, ref_final[z_range], label="Pure", color=:black, lw=2)
    plot!(p3, t_ms, noisy_final[z_range], label="Noisy", color=:red, alpha=0.2)
    plot!(p3, t_ms, filt_final[z_range], label="Filtered (Aligned)", 
          color=:blue, lw=1.5, ls=:dash)
    title!(p3, "Time Domain Alignment")
    xlabel!(p3, "Time (ms)")

    final_plt = plot(p1, p2, p3, layout=(3,1), size=(800, 1100), margin=5Plots.mm)
    savefig(final_plt, "real_audio_analysis.png")
    
    wavwrite(noisy_signal, "noisy_input.wav", Fs=Int(fs))
    wavwrite(filt_final, OUTPUT_FILENAME, Fs=Int(fs))
    println("Prototype results exported successfully.")
end