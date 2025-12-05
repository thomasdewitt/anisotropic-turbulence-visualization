import numpy as np
import json
from scipy.ndimage import zoom

JSON_GRID_SIZE = 128
NUM_SCALES = 100
MIN_S = 512

def bandpass_fft_x(field, S):
    """1D FFT bandpass filter along x-axis."""
    center_k = 1 / S
    std_k = 1 / (2 * S)
    F = np.fft.fft(field, axis=1)
    freq_x = np.fft.fftfreq(field.shape[1])
    window = np.exp(-0.5 * ((freq_x - center_k) / std_k)**2)
    return np.fft.ifft(F * window, axis=1).real

# Load pre-computed u and v fields
print("Loading u and v fields...")
u_orig = np.load('u_field.npy')
v_orig = np.load('v_field.npy')
array_size = u_orig.shape[0]

# Generate log-spaced S values
S_max = array_size // 2
S_values = np.unique(np.logspace(np.log10(MIN_S), np.log10(S_max), num=NUM_SCALES).astype(int))

print(f"Processing {len(S_values)} scales...")

json_data = {
    "scales": S_values.tolist(),
    "gridSize": JSON_GRID_SIZE,
    "raw": {},
    "fields": {}
}

center = array_size // 2

for S in S_values:
    print(f"  S={S}...", end=" ")

    # Crop both u and v at center
    u_crop = u_orig[center-S:center+S, center-S:center+S]
    v_crop = v_orig[center-S:center+S, center-S:center+S]

    # RAW: just the cropped fields
    u_raw = u_crop
    v_raw = v_crop

    # FILTERED: bandpass filter both u and v along x with same S
    u_filt = bandpass_fft_x(u_crop, S)
    v_filt = bandpass_fft_x(v_crop, S)

    # Resample to JSON grid size
    zoom_factor = JSON_GRID_SIZE / u_crop.shape[0]

    u_raw_out = zoom(u_raw, zoom_factor, order=1)
    v_raw_out = zoom(v_raw, zoom_factor, order=1)
    u_filt_out = zoom(u_filt, zoom_factor, order=1)
    v_filt_out = zoom(v_filt, zoom_factor, order=1)

    json_data["raw"][str(S)] = {
        "u": u_raw_out.flatten().tolist(),
        "v": v_raw_out.flatten().tolist()
    }
    json_data["fields"][str(S)] = {
        "u": u_filt_out.flatten().tolist(),
        "v": v_filt_out.flatten().tolist()
    }
    print("done")

with open('velocity_data.json', 'w') as f:
    json.dump(json_data, f)

print(f"\nSaved velocity_data.json ({json_data['gridSize']}x{json_data['gridSize']} grid, {len(S_values)} scales)")
