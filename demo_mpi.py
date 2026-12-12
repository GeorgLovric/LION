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
# image_size=[12e-3, 24e-3, 24e-3], –> (z, y, x) in m
# gradient=[-1.0, -1.0, 2.0],
# drive_amplitude=[12e-3, 12e-3, 0.0],
# base_frequency=2.5e6,
# drive_dividers=[102, 96, 99], –> For x and y the frequency ratio is 17/16, which is the same 2D Lissajous trajectory used in Kluth et al. (2019)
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
# Valid particle models: "langevin", "brownian_fokker_planck", "neel_fokker_planck", "coupled_brown_neel_fokker_planck"
# geo.particle_model = "brownian_fokker_planck_CUDA"  # or "neel_fokker_planck_CUDA"
# geo.particle_model = "coupled_brown_neel_fokker_planck"
# geo.particle_model = "brownian_fokker_planck"    
# geo.particle_model = "neel_fokker_planck"  
geo.particle_model = "langevin"   
geo.min_frequency = 0 #80e3
geo.plot_trajectory = False                        # Do you want to plot the trajectory? (True or False)      
geo.mode = "lissajous"                             # "lissajous" or "radial"       
print(geo)
# The progress bar updates after each batch of voxel traces.
op = geo.make_operator(chunk_size=16, verbose=1)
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


# torch.Size([2, 764, 361]) (1, 19, 19) (2, 764, 2)

ny, nx = op.domain_shape[1:]
ky, kx = op.range_shape[1:]
print(op.system_matrix.shape, op.system_matrix[0].reshape(-1, ny, nx).shape) #, op.system_matrix[0].reshape(-1, ky, kx).shape)


# Measurements, with 1 % noise
y = op(phantom)
y_noisy = y + 0.01 * y.abs().mean() * torch.randn_like(y)

# Reconstruction
recon = op.default_reconstruction_fn()(y_noisy, op, lambda_rel=1e-4)
error = ((recon - phantom).norm() / phantom.norm()).item()
print(f"Relative reconstruction error: {error:.3f}")

# --- Figures -----------------------------------------------------------------
ny, nx = op.domain_shape[1:]
ky, kx = op.range_shape[1:]
frequencies = geo.frequencies[geo.selected_frequency_indices] / 1e3  # kHz
fx, fy = geo.drive_frequencies[:2]

fig, axes = plt.subplots(3, 4, figsize=(16, 12))

# Top row: system-matrix frequency components (x channel) at mixing frequencies
S_x = op.system_matrix[0].reshape(-1, ny, nx)
for ax, (kx, ky) in zip(axes[0], [(4, -1), (5, 0), (3, 2), (8, -3)]):
    i = np.argmin(np.abs(frequencies * 1e3 - (kx * fx + ky * fy)))
    ax.imshow(S_x[i].real.numpy(), cmap="RdBu")
    ax.set_title(f"S, x channel, {kx} fx {ky:+d} fy\n({frequencies[i]:.1f} kHz)")
    ax.axis("off")



# Middle row: x-channel point-tracer spectrum and its spatial variation
iy, ix = ny // 2, nx // 2  # A in (row, column) order; choose any pixel
S = S_x.detach().cpu().numpy()  # (selected frequencies, ny, nx)

# Sort frequency and matrix rows together for plotting
f = torch.as_tensor(frequencies).detach().cpu().numpy()  # already in kHz
order = np.argsort(f)
f, S = f[order], S[order]




# Mark A on each top-row spatial map. Matplotlib takes (column, row).
for ax in axes[0]:
    ax.plot(ix, iy, marker="o", ms=6, mfc="none", mec="black", mew=1.3)

# 1. Magnitude at A
s_A = S[:, iy+1, ix]
s_B = S[:, iy-1, ix]
amp_A = np.abs(s_A)
amp_B = np.abs(s_B)

ax = axes[1, 0]
ax.semilogy(f, np.where(amp_A > 10e-15, amp_A, np.nan), ".", ms=3)
ax.semilogy(f, np.where(amp_B > 10e-15, amp_B, np.nan), ".", ms=1)
# ax.plot(f, amp_A, ".", ms=2)
ax.set(title=f"x-channel spectrum at A = ({iy}, {ix})",
       xlabel="Frequency (kHz)", ylabel=r"$|S_x(f,A)|$")


# 2. Phase at A. Suppress bins below 1% of the peak magnitude for display.
# This is a plotting choice; use a measured noise floor if available.
visible = amp_A > 0.01 * amp_A.max()
ax = axes[1, 1]
ax.plot(f[visible], np.angle(s_A[visible], deg=True), ".-", ms=2)
ax.set(title="Phase at A", xlabel="Frequency (kHz)",
       ylabel="Phase (degrees)", ylim=(-200, 200))


# 3–4. Position–frequency maps through A
cuts = [
    (np.abs(S[:, iy, :]), ix, "x pixel", f"Horizontal cut at y = {iy}"),
    (np.abs(S[:, :, ix]), iy, "y pixel", f"Vertical cut at x = {ix}"),
]

# Shared amplitude scale so colours are comparable between the two cuts
vmax = max(cut.max() for cut, *_ in cuts)
for ax, (cut, pos_A, label, title) in zip(axes[1, 2:], cuts):
    im = ax.pcolormesh(np.arange(cut.shape[1]), f, cut,
                       shading="nearest", cmap="magma", vmin=0, vmax=vmax)
    # ax.axvline(pos_A, color="cyan", ls="--", lw=1)
    ax.set(title=title, xlabel=label, ylabel="Frequency (kHz)")
    # fig.colorbar(im, ax=ax, label=r"$|S_x|$")
    

# Bottom row: phantom, measurement spectrum, reconstruction, error
axes[2, 0].imshow(phantom[0].numpy())
axes[2, 0].set_title("Phantom")
for c, name in enumerate("xy"):
    spectrum = torch.view_as_complex(y_noisy[c].contiguous()).abs()
    axes[2, 1].semilogy(frequencies, spectrum.numpy(), lw=0.6, label=f"{name} channel")
axes[2, 1].set_xlabel("Frequency (kHz)")
axes[2, 1].set_ylabel("|u_k| (V)")
axes[2, 1].set_title("Measured spectrum (noisy)")
axes[2, 1].legend()
axes[2, 2].imshow(recon[0].numpy(), vmin=0, vmax=phantom.max().item())
axes[2, 2].set_title(f"Tikhonov reconstruction\nrel. error {error:.2f}")
axes[2, 3].imshow((recon - phantom)[0].numpy(), cmap="RdBu")
axes[2, 3].set_title("Reconstruction - phantom")
for ax in (axes[2, 0], axes[2, 2], axes[2, 3]):
    ax.axis("off")

plt.tight_layout()

Path = "MPI_Plots"
os.makedirs(Path, exist_ok=True)
# plt.savefig(f"{Path}/{PHANTOM}_{geo.particle_model}_{geo.mode}_demo_mpi.png", dpi=100)
# print(f"Saved {Path}/{PHANTOM}_{geo.particle_model}_{geo.mode}_demo_mpi.png")
plt.show()




# f_target = 100.0  # kHz: replace with the frequency of a tiny point in your plot
# i = np.argmin(np.abs(f - f_target))
# row = np.abs(S[i])              # magnitude at this frequency, all positions
# peak_A = np.abs(S[:, iy, ix]).max()

# print(f"Frequency                  {f[i]:.3f} kHz")
# print(f"Amplitude at A             {row[iy, ix]:.3e}")
# print(f"Maximum over all positions {row.max():.3e}")
# print(f"Peak over frequencies at A {peak_A:.3e}")

# fig, ax = plt.subplots()
# im = ax.imshow(row, cmap="magma")
# ax.plot(ix, iy, "co", mfc="none")
# ax.set_title(f"|Sₓ| at {f[i]:.3f} kHz")
# fig.colorbar(im, ax=ax)
# plt.show()


"""
# S is the complex NumPy array from your middle-row plot.
# Its frequency axis is already sorted to match f (in kHz).
nf, ny, nx = S.shape
X = S.reshape(nf, ny * nx)

mean_spectrum = X.mean(axis=1, keepdims=True)
D = X - mean_spectrum
U, sigma, Vh = np.linalg.svd(D, full_matrices=False)

cumulative = np.cumsum(sigma**2) / np.sum(sigma**2)
r90 = np.searchsorted(cumulative, 0.90) + 1
print(f"{r90} modes explain {cumulative[r90 - 1]:.1%} of spatial variance")

# Approximate the complex spectrum at your chosen pixel A
a = iy * nx + ix
s_A = X[:, a]
s_A_approx = mean_spectrum[:, 0] + U[:, :r90] @ (sigma[:r90] * Vh[:r90, a])

# Inspect the leading mode and test the approximation at A
j = 0  # change to 1, 2, ... to inspect subsequent modes
weight_map = (sigma[j] * Vh[j]).reshape(ny, nx)
"""



# fig, ax = plt.subplots(1, 3, figsize=(14, 3.5), constrained_layout=True)

# ax[0].plot(f, np.abs(U[:, j]), lw=0.8)
# ax[0].set(title=f"Spectral mode {j+1}", xlabel="Frequency (kHz)",
#           ylabel="Mode magnitude")

# im = ax[1].imshow(np.abs(weight_map), cmap="magma")
# ax[1].plot(ix, iy, "co", mfc="none")
# ax[1].set_title(f"Spatial weight magnitude, mode {j+1}")
# fig.colorbar(im, ax=ax[1])

# ax[2].semilogy(f, np.abs(s_A), ".", ms=3, label="Original")
# ax[2].semilogy(f, np.abs(s_A_approx), ".", lw=0.8, label=f"{r90} modes")
# ax[2].set(title="Point-tracer spectrum at A", xlabel="Frequency (kHz)",
#           ylabel="Magnitude")
# ax[2].legend()
# plt.show()


# # Recover the x-channel system matrix using the retained modes
# X_90 = mean_spectrum + (U[:, :r90] * sigma[:r90]) @ Vh[:r90, :]
# S_90 = X_90.reshape(nf, ny, nx)

# # Recover it using all modes as a numerical check
# X_full = mean_spectrum + (U * sigma) @ Vh
# S_full = X_full.reshape(nf, ny, nx)

# print(f"Recovered shape: {S_90.shape}")
# print(f"Full-SVD relative error: {np.linalg.norm(S - S_full) / np.linalg.norm(S):.2e}")
# print(f"{r90}-mode relative error: {np.linalg.norm(S - S_90) / np.linalg.norm(S):.2%}")

# i = np.argmin(np.abs(f * 1e3 - (4 * fx - fy)))  # f in kHz, fx and fy in Hz
# # i = 80
# original = S[i].real
# recovered = S_90[i].real
# residual = original - recovered
# limit = max(np.abs(m).max() for m in (original, recovered, residual))

# fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
# for ax, data, title in zip(
#     axes, (original, recovered, residual),
#     ("Original", f"{r90}-mode approximation", "Original − approximation")
# ):
#     im = ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit)
#     ax.set_title(title)
#     ax.axis("off")

# fig.colorbar(im, ax=axes, shrink=0.8)
# fig.suptitle(f"x-channel system matrix, real part at {f[i]:.1f} kHz")
# plt.show()



"""Check the symmetry of the x-channel system matrix. The Lissajous trajectory is symmetric in y, so the x-channel system matrix should be anti-symmetric in y (for a given x). This is a simple test of the operator's correctness."""
# S.shape == (nf, ny, nx), x receive channel; f is sorted and in kHz.
# Assumes a symmetric, voxel-centred grid and the 16:17 drive setup.
T = 16 / float(fx)                       # full 2D trajectory period, seconds
k_float = f * 1e3 * T
k = np.rint(k_float).astype(int)
assert np.allclose(k_float, k, rtol=0, atol=1e-3), "Check T and frequency bins"

sign = np.where(k % 2 == 0, 1.0, -1.0)

# Compare every pixel to its y-reflected partner, keeping x fixed.
observed = S[:, ::-1, :]
predicted = sign[:, None, None] * S
rel_error = np.linalg.norm(observed - predicted) / np.linalg.norm(observed)
print(f"Relative error of x-channel reflection prediction: {rel_error:.3e}")