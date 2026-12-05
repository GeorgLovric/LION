# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : YOUR NAME
# =============================================================================
"""Look at the model-based MPI operator: the geometry, some system-matrix
frequency components, simulated measurements of a phantom and its Tikhonov
reconstruction. Run from the LION repository root:

    python demo_mpi.py
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import torch

from LION.operators.mpi import MPIGeometry

# Scanner and operator (S is computed here); 
# Below are the default parameters that we can change in this script if we want to (like: geo.particle_model = "brownian_fokker_planck"):
# –––––––––––––––––––––––––––––––––––––––
# mode="lissajous",
# image_shape=[1, 32, 32],
# image_size=[1e-3, 24e-3, 24e-3],
# gradient=[-1.0, -1.0, 2.0],
# drive_amplitude=[12e-3, 12e-3, 0.0],
# base_frequency=2.5e6,
# drive_dividers=[102, 96, 99],
# receive_channels=[0, 1],
# receive_sensitivity=[1.0, 1.0],
# min_frequency=80e3,
# reference_concentration=1e18,
# particle_model="langevin",
# core_diameter=30e-9,
# saturation_magnetization=0.6 / _MU_0,
# temperature=293.0,
# hydrodynamic_diameter=50e-9,
# viscosity=1e-3,
# fp_max_degree=None,
# –––––––––––––––––––––––––––––––––––––––
            
geo = MPIGeometry.default_parameters()
# geo.particle_model = "brownian_fokker_planck"    # "langevin", "brownian_fokker_planck", or "neel_fokker_planck"
# geo.particle_model = "neel_fokker_planck"  
geo.particle_model = "langevin"   
geo.plot_trajectory = True      
geo.mode = "lissajous"                             # "lissajous" or "radial"       
print(geo)
op = geo.make_operator()
print("System matrix S:", tuple(op.system_matrix.shape), "(channels, frequencies, voxels)")

"""Take 3D System Matrix:"""
# geo.drive_amplitude=[1e-3, 12e-3, 12e-3],
# geo.receive_channels=[0, 1, 2],
# geo.receive_sensitivity=[1.0, 1.0, 1.0],
# geo.image_shape=[16, 16, 16],
# geo.image_size=[24e-3, 24e-3, 24e-3],
# geo.max_frequency=625e3,   # or frequency_indices for an SNR-based subset


PHANTOM = "shepp_logan"  # or "two_boxes"

if PHANTOM == "shepp_logan":
    from skimage.data import shepp_logan_phantom
    from skimage.transform import resize
    # Shepp-Logan phantom on the operator's grid, in units of reference_concentration
    # (1e18 particles/m^3, about 1 mmol Fe/L): values between 0 and 1
    phantom = resize(shepp_logan_phantom(), op.domain_shape[1:], anti_aliasing=True)
    phantom = torch.as_tensor(np.clip(phantom, 0, None), dtype=torch.float32)[None]  # (1, ny, nx)
else:
    PHANTOM = "two_boxes"
    # A phantom: two boxes, in particles/m^3 (1e18 ~ 1 mmol Fe/L)
    phantom = torch.zeros(op.domain_shape)
    phantom[0, 8:14, 6:20] = 1.0
    phantom[0, 18:26, 20:26] = 0.5
    phantom *= 1e18




# Measurements, with 1 % noise
y = op(phantom)
y_noisy = y + 0.01 * y.abs().mean() * torch.randn_like(y)

# Reconstruction
recon = op.default_reconstruction_fn()(y_noisy, op, lambda_rel=1e-4)
error = ((recon - phantom).norm() / phantom.norm()).item()
print(f"Relative reconstruction error: {error:.3f}")

# --- Figures -----------------------------------------------------------------
ny, nx = op.domain_shape[1:]
frequencies = geo.frequencies[geo.selected_frequency_indices] / 1e3  # kHz
fx, fy = geo.drive_frequencies[:2]

fig, axes = plt.subplots(2, 4, figsize=(16, 7))

# Top row: system-matrix frequency components (x channel) at mixing frequencies
S_x = op.system_matrix[0].reshape(-1, ny, nx)
for ax, (kx, ky) in zip(axes[0], [(4, -1), (5, 0), (3, 2), (8, -3)]):
    i = np.argmin(np.abs(frequencies * 1e3 - (kx * fx + ky * fy)))
    ax.imshow(S_x[i].real.numpy(), cmap="RdBu")
    ax.set_title(f"S, x channel, {kx} fx {ky:+d} fy\n({frequencies[i]:.1f} kHz)")
    ax.axis("off")

# Bottom row: phantom, measurement spectrum, reconstruction, error
axes[1, 0].imshow(phantom[0].numpy())
axes[1, 0].set_title("Phantom")
for c, name in enumerate("xy"):
    spectrum = torch.view_as_complex(y_noisy[c].contiguous()).abs()
    axes[1, 1].semilogy(frequencies, spectrum.numpy(), lw=0.6, label=f"{name} channel")
axes[1, 1].set_xlabel("Frequency (kHz)")
axes[1, 1].set_ylabel("|u_k| (V)")
axes[1, 1].set_title("Measured spectrum (noisy)")
axes[1, 1].legend()
axes[1, 2].imshow(recon[0].numpy(), vmin=0, vmax=phantom.max().item())
axes[1, 2].set_title(f"Tikhonov reconstruction\nrel. error {error:.2f}")
axes[1, 3].imshow((recon - phantom)[0].numpy(), cmap="RdBu")
axes[1, 3].set_title("Reconstruction - phantom")
for ax in (axes[1, 0], axes[1, 2], axes[1, 3]):
    ax.axis("off")

plt.tight_layout()

Path = "MPI_Plots"
os.makedirs(Path, exist_ok=True)
plt.savefig(f"{Path}/{PHANTOM}_{geo.particle_model}_demo_mpi.png", dpi=100)
print(f"Saved {Path}/{PHANTOM}_{geo.particle_model}_demo_mpi.png")
plt.show()
