import numpy as np
import json
from scipy.ndimage import zoom

JSON_GRID_SIZE = 128
NUM_SCALES = 100
MIN_S = 16

def bandpass_fft_x(field, S):
    """1D FFT bandpass filter along x-axis."""
    center_k = 1 / S
    std_k = 1 / (2 * S)
    F = np.fft.fft(field, axis=1)
    freq_x = np.fft.fftfreq(field.shape[1])
    window = np.exp(-0.5 * ((freq_x - center_k) / std_k)**2)
    return np.fft.ifft(F * window, axis=1).real

# Load original field
u_orig = np.load('fif_2d.npy')
array_size = u_orig.shape[0]

# Generate log-spaced S values
S_max = array_size // 2
S_values = np.unique(np.logspace(np.log10(MIN_S), np.log10(S_max), num=NUM_SCALES).astype(int))

print(f"Processing {len(S_values)} scales...")

json_data = {
    "scales": S_values.tolist(),
    "gridSize": JSON_GRID_SIZE,
    "fields": {}
}

for S in S_values:
    print(f"  S={S}...", end=" ")

    # Filter u and compute divergence-free v
    u = bandpass_fft_x(u_orig, S)
    du_dx = np.gradient(u, axis=1)
    du_dx = du_dx - np.mean(du_dx, axis=0)
    v = -np.cumsum(du_dx, axis=0)

    # Extract center 2S x 2S region
    center = array_size // 2
    u_crop = u[center-S:center+S, center-S:center+S]
    v_crop = v[center-S:center+S, center-S:center+S]

    # Resample to JSON grid size
    zoom_factor = JSON_GRID_SIZE / u_crop.shape[0]
    u_out = zoom(u_crop, zoom_factor, order=1)
    v_out = zoom(v_crop, zoom_factor, order=1)

    json_data["fields"][str(S)] = {
        "u": u_out.flatten().tolist(),
        "v": v_out.flatten().tolist()
    }
    print("done")

with open('velocity_data.json', 'w') as f:
    json.dump(json_data, f)

print(f"\nSaved velocity_data.json ({json_data['gridSize']}x{json_data['gridSize']} grid, {len(S_values)} scales)")
