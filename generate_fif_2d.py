import numpy as np
import matplotlib.pyplot as plt
from scaleinvariance import FIF_ND, canonical_scale_metric, haar_fluctuation_hurst

# ===== PARAMETERS =====
SIZE = (2**14, 2**14)
H = .85
ALPHA = 2
C1 = 0.01
LS = 1024               # Spheroscale for GSI (set to None for isotropic)
HZ = 5/9             # Anisotropy exponent

# Generate FIF with GSI - treat as stream function
scale_metric = canonical_scale_metric(SIZE, LS, Hz=HZ) if LS else None
psi = FIF_ND(SIZE, alpha=ALPHA, C1=C1, H=H,
             scale_metric=scale_metric,
             scale_metric_dim=(1+HZ) if LS else None,
             periodic=True).T

# Compute divergence-free velocity from stream function
# u = ∂ψ/∂y, v = -∂ψ/∂x
print("Computing velocity field from stream function...")
u = np.gradient(psi, axis=0)   # ∂ψ/∂y
v = -np.gradient(psi, axis=1)  # -∂ψ/∂x

# Save both fields
np.save('u_field.npy', u)
np.save('v_field.npy', v)

# Measure Hurst exponents
print("Computing Hurst exponents...")

# Horizontal direction (axis=1)
H_u_horiz, _, lags_uh, fluct_uh, fit_uh = haar_fluctuation_hurst(u, axis=1, return_fit=True, min_sep=10, max_sep=100)
H_v_horiz, _, lags_vh, fluct_vh, fit_vh = haar_fluctuation_hurst(v, axis=1, return_fit=True, min_sep=100, max_sep=600)

# Vertical direction (axis=0)
H_u_vert, _, lags_uv, fluct_uv, fit_uv = haar_fluctuation_hurst(u, axis=0, return_fit=True, min_sep=10, max_sep=100)
H_v_vert, _, lags_vv, fluct_vv, fit_vv = haar_fluctuation_hurst(v, axis=0, return_fit=True, min_sep=100, max_sep=600)

print(f"Target H = {H}")
print(f"u horizontal: H = {H_u_horiz:.3f}")
print(f"v horizontal: H = {H_v_horiz:.3f}")
print(f"u vertical:   H = {H_u_vert:.3f}")
print(f"v vertical:   H = {H_v_vert:.3f}")

# Plot fields and Hurst analysis
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# Top row: velocity fields
ax1 = axes[0, 0]
im1 = ax1.imshow(u, cmap='viridis')
plt.colorbar(im1, ax=ax1)
ax1.set_title('u = ∂ψ/∂y')

ax2 = axes[0, 1]
im2 = ax2.imshow(v, cmap='viridis')
plt.colorbar(im2, ax=ax2)
ax2.set_title('v = -∂ψ/∂x')

# Bottom left: Horizontal Hurst
ax3 = axes[1, 0]
ax3.loglog(lags_uh, fluct_uh, 'b-', label=f'u (H={H_u_horiz:.3f})')
ax3.loglog(lags_uh, fit_uh, 'b--', alpha=0.7)
ax3.loglog(lags_vh, fluct_vh, 'r-', label=f'v (H={H_v_horiz:.3f})')
ax3.loglog(lags_vh, fit_vh, 'r--', alpha=0.7)
# ax3.axhline(y=1, color='gray', linestyle=':', alpha=0.5)
ax3.set_xlabel('Lag')
ax3.set_ylabel('Haar fluctuation')
ax3.set_title(f'Horizontal (target H={H})')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Bottom right: Vertical Hurst
ax4 = axes[1, 1]
ax4.loglog(lags_uv, fluct_uv, 'b-', label=f'u (H={H_u_vert:.3f})')
ax4.loglog(lags_uv, fit_uv, 'b--', alpha=0.7)
ax4.loglog(lags_vv, fluct_vv, 'r-', label=f'v (H={H_v_vert:.3f})')
ax4.loglog(lags_vv, fit_vv, 'r--', alpha=0.7)
# ax4.axhline(y=1, color='gray', linestyle=':', alpha=0.5)
ax4.set_xlabel('Lag')
ax4.set_ylabel('Haar fluctuation')
ax4.set_title(f'Vertical (target H={H})')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Saved u_field.npy and v_field.npy ({SIZE[0]}×{SIZE[1]})")
