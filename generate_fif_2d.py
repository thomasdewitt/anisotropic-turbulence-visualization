import numpy as np
import matplotlib.pyplot as plt
from scaleinvariance import FIF_ND, canonical_scale_metric

# ===== PARAMETERS =====
SIZE = (4096,4096)
H = 0.3
ALPHA = 2
C1 = 0.01
LS = 200               # Spheroscale for GSI (set to None for isotropic)
HZ = 5/9               # Anisotropy exponent

# Generate FIF with GSI
scale_metric = canonical_scale_metric(SIZE, LS, Hz=HZ) if LS else None
field = FIF_ND(SIZE, alpha=ALPHA, C1=C1, H=H,
               scale_metric=scale_metric,
               scale_metric_dim=(1+HZ) if LS else None,
               periodic=True).T

# Plot and show
plt.figure(figsize=(8, 6))
plt.imshow(field, cmap='viridis')
plt.colorbar()
plt.title('2D FIF')
plt.show()

# Save binary
np.save('fif_2d.npy', field)
print(f"Saved 2D FIF ({SIZE[0]}×{SIZE[1]}) to fif_2d.npy")
