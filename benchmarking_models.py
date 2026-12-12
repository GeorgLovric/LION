# =============================================================================
# This file is part of LION library
# License : GPL-3
# =============================================================================
"""Benchmark simulated MPI system matrices against the OpenMPIData 2D experiment.

Run from the LION checkout, for example:

    python benchmarking_models.py --phantom shape
    python benchmarking_models.py --phantom concentration --z-mm 3
    python benchmarking_models.py --phantom resolution --models langevin brownian_fokker_planck

Each patch is a 2D approximation: material outside the nominal slab can
contribute to the measured signal. The CAD reference assumes a centred
mount; --shift-mm translates it in scanner coordinates. Reconstruction
amplitudes are apparent mmol Fe/L for the nominal slab. The MDF receiver
reports arbitrary units. Each simulated row gets a complex gain fitted on
alternating calibration voxels, independent of the phantom acquisition.
This absorbs receiver gain/phase and any spatially uniform model response
at that frequency. The map comparison therefore measures spatial structure.

Dataset and CAD: https://magneticparticleimaging.github.io/OpenMPIData.jl/latest/
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from matplotlib.figure import Figure

from LION.operators.mpi import MPIGeometry, MPISystemMatrixOp
from LION.operators.mpi.tikhonov import tikhonov
from test_mpi.mdf_reader import load_system_matrix, phase_align
from test_mpi.phantom_ground_truth import cad_volume

ROOT = Path(__file__).resolve().parent / "test_mpi"
MODELS = (
    "langevin",
    "brownian_fokker_planck",
    "neel_fokker_planck",
    "coupled_brown_neel_fokker_planck",
    "brownian_fokker_planck_CUDA",
    "neel_fokker_planck_CUDA",
)


def patch_spectrum(path, calibration, z_mm):
    """Average matching periods of each frame before the linear background/FFT steps."""
    with h5py.File(path) as f:
        data = f["measurement/data"]
        if (
            f["measurement/isFourierTransformed"][()]
            or f["measurement/isFastFrameAxis"][()]
            or f["measurement/isBackgroundCorrected"][()]
            or data.ndim != 4
        ):
            raise ValueError(
                "Expected the OpenMPIData raw frame/period/channel/time layout"
            )
        if data.shape[-1] != calibration.samples or not np.isclose(
            f["acquisition/receiver/bandwidth"][()] * 2,
            calibration.samples / calibration.period,
        ):
            raise ValueError("Measurement and calibration frequency grids differ")
        for key, expected in [
            ("drivefield/strength", calibration.drive_amplitude),
            ("drivefield/phase", calibration.drive_phase),
            ("drivefield/divider", calibration.drive_dividers),
            ("gradient", np.diag(calibration.gradient)),
        ]:
            if not np.allclose(
                f["acquisition/" + key][()].reshape(-1, *np.shape(expected)), expected
            ):
                raise ValueError(f"Measurement and calibration differ in {key}")
        if not np.isclose(
            f["acquisition/drivefield/baseFrequency"][()], calibration.base_frequency
        ):
            raise ValueError("Base frequencies differ")
        offsets = f["acquisition/offsetField"][()].reshape(-1, 3)
        if not np.allclose(offsets[:, :2], 0):
            raise ValueError("Expected a z-only patch sequence")
        positions = -1000 * offsets[:, 2] / calibration.gradient[2]
        periods = np.flatnonzero(np.isclose(positions, z_mm, atol=1e-4))
        if not len(periods) or np.any(np.diff(periods) != 1):
            raise ValueError(
                f"Choose one contiguous z patch in mm from {np.unique(positions).round(4)}"
            )
        bg = f["measurement/isBackgroundFrame"][()].astype(bool)
        if not bg.any() or bg.all():
            raise ValueError("Expected paired foreground and background frames")
        frames = []
        for frame in range(len(bg)):
            block = data[frame, periods[0] : periods[-1] + 1]
            frames.append(block.mean(axis=0, dtype=np.float64))
        frames = np.asarray(frames)
        signal = frames[~bg].mean(axis=0) - frames[bg].mean(axis=0)
        # The ADC intercept cancels in the foreground/background difference.
        signal *= f["acquisition/receiver/dataConversionFactor"][()][:, 0, None]
        return np.fft.rfft(signal, axis=-1), len(periods)


def scanner(sm, path):
    """Match the central XY calibration plane, including its overscan and phase."""
    nx, ny, nz = sm.size
    if sm.order != "xyz" or nz % 2 != 1:
        raise ValueError("Expected an xyz calibration grid with a central z plane")
    spacing = np.asarray(sm.fov) / sm.size
    with h5py.File(path) as f:
        centre = f["calibration/fieldOfViewCenter"][()]
        if abs(centre[2]) > 1e-9:
            raise ValueError("Expected a calibration plane centred at z=0")
        g = MPIGeometry.default_parameters()
        g.image_shape = [1, ny, nx]
        g.image_size = [spacing[2], sm.fov[1], sm.fov[0]]
        g.image_pos = centre[::-1]
        gradient = f["acquisition/gradient"][()].squeeze()
        if not np.allclose(gradient, np.diag(np.diag(gradient))):
            raise ValueError("Expected diagonal scanner gradients")
        g.gradient = np.diag(gradient)
        g.base_frequency = float(f["acquisition/drivefield/baseFrequency"][()])
        g.drive_dividers = f["acquisition/drivefield/divider"][()].ravel()
        g.drive_amplitude = f["acquisition/drivefield/strength"][()].ravel()
        g.drive_phase = f["acquisition/drivefield/phase"][()].ravel()
        g.num_samples = int(f["acquisition/receiver/numSamplingPoints"][()])
        # MDF concentration in mol/L, delta-sample volume in L, grid voxel in m³.
        concentration = float(f["tracer/concentration"][0]) * 1000
        delta_litres = float(f["tracer/volume"][0])
        factor = concentration * delta_litres / (np.prod(spacing) * 1000)
    if not np.allclose(sm.freq, g.frequencies[sm.bins]):
        raise ValueError("Simulated and measured frequency bins differ")
    return g, spacing * 1000, factor


def match_receiver(predicted, measured, fit):
    """Complex least-squares gain for each channel/bin using calibration data only."""
    a, b = predicted[..., fit], measured[..., fit]
    power = (abs(a) ** 2).sum(axis=-1)
    gain = np.divide(
        (a.conj() * b).sum(-1),
        power,
        out=np.zeros_like(power, dtype=complex),
        where=power > 0,
    )
    return predicted * gain[..., None], gain


def reconstruct(g, matrix, signal, use, factor, reg):
    # Zeroing an excluded row in both operands preserves the rectangular
    # channel/frequency layout used by LION's relative Tikhonov solver.
    s = torch.from_numpy(np.where(use[..., None], matrix, 0.0))
    y = torch.from_numpy(np.where(use, signal, 0.0))
    op = MPISystemMatrixOp(g, system_matrix=s, device="cpu")
    image = tikhonov(torch.view_as_real(y), op, lambda_rel=reg).numpy().squeeze(0)
    residual = np.linalg.norm(
        matrix[use] @ image.ravel() - signal[use]
    ) / np.linalg.norm(signal[use])
    return image * factor, float(residual)


def plots(output, images, matrices, g, extent, orders, map_indices, channel, z):
    fig = Figure(figsize=(3.8 * len(images) + 1, 7.5), layout="constrained")
    axes = fig.subplots(2, len(images), squeeze=False)
    vmax = max(image.max() for image in images.values())
    for j, (name, image) in enumerate(images.items()):
        peak = image.max()
        normalized = image / peak if peak > 0 else image
        for row, (values, limit) in enumerate(((image, vmax), (normalized, 1))):
            ax = axes[row, j]
            panel = ax.imshow(
                values,
                extent=extent,
                origin="lower",
                vmin=0,
                vmax=limit,
                cmap="magma",
                interpolation="nearest",
            )
            if j == len(images) - 1:
                fig.colorbar(
                    panel,
                    ax=list(axes[row]),
                    label=(
                        "Nominal / apparent mmol Fe/L"
                        if row == 0
                        else "Fraction of image peak"
                    ),
                )
            ax.set(xlabel="x (mm)", ylabel="y (mm)")
        axes[0, j].set_title(name.replace("_", " ") + f"\nPeak {peak:.2f} mmol Fe/L")
    fig.suptitle(f"CAD slab and measured phantom reconstruction at z = {z:g} mm")
    fig.savefig(output / "reconstructions.png", dpi=160)

    fig = Figure(
        figsize=(3.5 * len(orders) + 0.8, 3.1 * len(matrices)), layout="constrained"
    )
    axes = fig.subplots(len(matrices), len(orders), squeeze=False)
    ny, nx = g.image_shape[1:]
    for j, (order, k) in enumerate(zip(orders, map_indices)):
        ref = matrices["Measured"][channel, k]
        _, phi, _ = phase_align(ref)
        panels = [
            (matrix[channel, k] * np.exp(-1j * phi)).real.reshape(ny, nx)
            for matrix in matrices.values()
        ]
        vmax = max(np.abs(panel).max() for panel in panels)
        for i, (name, panel) in enumerate(zip(matrices, panels)):
            ax = axes[i, j]
            im = ax.imshow(
                panel,
                origin="lower",
                extent=extent,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                interpolation="nearest",
            )
            if i == 0:
                freq = g.frequencies[g.frequency_indices[k]]
                ax.set_title(f"{order} · {freq/1e3:.2f} kHz")
            if j == 0:
                ax.set_ylabel(name.replace("_", " ") + "\ny (mm)")
            if i == len(panels) - 1:
                ax.set_xlabel("x (mm)")
        fig.colorbar(
            im,
            ax=list(axes[:, j]),
            location="bottom",
            shrink=0.85,
            ticks=[-vmax, 0, vmax],
            format="%.2g",
            label="Phase-aligned real signal (ADC a.u.)",
        )
    fig.suptitle(
        f"Central XY calibration maps · receive {'xy'[channel]} · calibration-matched models"
    )
    fig.savefig(output / "system_matrix_maps.png", dpi=160)


def run(args):
    folder = args.data / "MDF_2D"
    path = folder / "calibration.mdf"
    sm = load_system_matrix(path, verbose=False)
    g, spacing, factor = scanner(sm, path)
    nx, ny, nz = sm.size
    z = (
        args.z_mm
        if args.z_mm is not None
        else (3 if args.phantom == "concentration" else 0)
    )
    signal, periods = patch_spectrum(folder / f"{args.phantom}Phantom.mdf", g, z)
    orders = [tuple(map(int, pair.split(","))) for pair in args.mixing]
    if any(len(pair) != 2 for pair in orders):
        raise ValueError("Mixing orders must contain two integers, e.g. 4,1")
    kmap = []
    for mx, my in orders:
        hz = np.dot([mx, my], g.drive_frequencies[:2])
        loc = np.flatnonzero(np.isclose(sm.freq, hz, atol=1e-4, rtol=0))
        if len(loc) != 1:
            raise ValueError(
                f"Mixing order {(mx,my)} is outside the positive stored spectrum"
            )
        kmap.append(loc[0])
    mask = (sm.snr[:2] >= args.snr) & (sm.freq >= args.min_khz * 1000)
    if not mask.any():
        raise ValueError("No rows pass the requested frequency and SNR cutoffs")
    keep = np.union1d(np.flatnonzero(mask.any(axis=0)), kmap)
    g.frequency_indices = sm.bins[keep]
    g.receive_channels = [0, 1]
    g.receive_sensitivity = [1.0, 1.0]
    g.fp_max_degree = args.degree
    measured = (
        sm.S[:2, keep]
        .reshape(2, len(keep), nz, ny * nx)[:, :, nz // 2]
        .astype(np.complex128)
    )
    del sm
    signal = signal[:2, g.frequency_indices]
    use = mask[:, keep]
    xyz = g.voxel_positions().reshape(ny, nx, 3) * 1000
    x = xyz[0, :, 0]
    y = xyz[:, 0, 1]
    z_centres = (np.arange(nz) - nz // 2) * spacing[2]
    plane = np.flatnonzero(np.isclose(z_centres, z, atol=1e-4))
    if len(plane) != 1:
        raise ValueError("Selected patch must coincide with a calibration z coordinate")
    volume = cad_volume(
        args.data / "Phantoms_stl",
        args.phantom,
        x,
        y,
        z_centres,
        spacing,
        args.supersample,
        args.shift_mm,
    )
    truth = volume[plane[0]]
    images = {"CAD reference": truth}
    matrices = {"Measured": measured}
    checkerboard = np.indices((ny, nx)).sum(axis=0).ravel() % 2 == 0
    report = {
        "phantom": args.phantom,
        "patch_z_mm": z,
        "periods_per_frame_used": periods,
        "spacing_xyz_mm": spacing.tolist(),
        "cad_shift_xyz_mm": args.shift_mm,
        "min_frequency_khz": args.min_khz,
        "snr_threshold": args.snr,
        "rows_used": int(use.sum()),
        "lambda_rel": args.reg,
        "mmol_Fe_L_per_calibration_coefficient": factor,
        "cad_supersamples_per_axis": args.supersample,
        "mixing_orders_xy": orders,
        "map_frequencies_Hz": g.frequencies[
            g.frequency_indices[np.searchsorted(keep, kmap)]
        ].tolist(),
        "reference": "Nominal CAD slab; 2D reconstruction includes out-of-plane sensitivity.",
        "model_calibration": "Complex gain per channel and bin fitted on even checkerboard calibration voxels.",
        "fp_max_degree": args.degree,
        "assumed_tracer": {
            key: getattr(g, key)
            for key in (
                "core_diameter",
                "hydrodynamic_diameter",
                "temperature",
                "saturation_magnetization",
                "anisotropy_constant",
                "viscosity",
                "gilbert_damping",
                "gyromagnetic_ratio",
            )
        },
        "easy_axis_xyz": g.easy_axis.tolist(),
        "calibration_plane_z_mm": 0,
        "receive_channels_xyz_indices": [0, 1],
        "map_channel": args.channel,
        "concentration_scale": "Calibrant-equivalent units assuming matched ADC scaling between files. Absolute recovery unverified.",
        "metrics": {},
    }
    arrays = {
        "cad_mmol_Fe_L_zyx": volume,
        "z_mm": z_centres,
        "x_mm": x,
        "y_mm": y,
        "frequency_bins": g.frequency_indices,
        "used_rows": use,
    }
    for name in ["Measured", *args.models]:
        metrics = {}
        if name != "Measured":
            g.particle_model = name
            simulated = (
                MPISystemMatrixOp(
                    g, chunk_size=args.chunk_size, verbose=1, device="cpu"
                )
                .system_matrix.numpy()
                .astype(np.complex128)
            )
            arrays[name + "_raw_map_rows"] = simulated[:, np.searchsorted(keep, kmap)]
            matrices[name], arrays[name + "_gain"] = match_receiver(
                simulated, measured, checkerboard
            )
            test = ~checkerboard
            metrics["held_out_matrix_relative_error"] = float(
                np.linalg.norm((matrices[name] - measured)[use][:, test])
                / np.linalg.norm(measured[use][:, test])
            )
        image, residual = reconstruct(g, matrices[name], signal, use, factor, args.reg)
        images[name] = image
        metrics["relative_data_residual"] = residual
        metrics["slab_RMSE_mmol_Fe_L"] = float(np.sqrt(np.mean((image - truth) ** 2)))
        metrics["peak_normalised_image_RMSE"] = (
            float(np.sqrt(np.mean((image / image.max() - truth / truth.max()) ** 2)))
            if image.max() > 0 and truth.max() > 0
            else None
        )
        report["metrics"][name] = metrics
    output = args.output / args.phantom / f"z_{z:g}mm"
    output.mkdir(parents=True, exist_ok=True)
    extent = [
        x[0] - spacing[0] / 2,
        x[-1] + spacing[0] / 2,
        y[0] - spacing[1] / 2,
        y[-1] + spacing[1] / 2,
    ]
    plots(
        output,
        images,
        matrices,
        g,
        extent,
        orders,
        np.searchsorted(keep, kmap),
        args.channel,
        z,
    )
    np.savez_compressed(
        output / "benchmark.npz",
        **arrays,
        **images,
        **{
            k + "_map_rows": v[:, np.searchsorted(keep, kmap)]
            for k, v in matrices.items()
        },
    )
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(output)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--phantom", choices=("shape", "resolution", "concentration"), default="shape"
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["langevin"])
    parser.add_argument("--data", type=Path, default=ROOT / "MPI_Data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "model_benchmarks"
    )
    parser.add_argument(
        "--z-mm",
        type=float,
        help="Scanner z patch (default 0 mm, or +3 mm for concentration)",
    )
    parser.add_argument(
        "--shift-mm",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--supersample", type=int, default=12)
    parser.add_argument(
        "--degree", type=int, help="Harmonic cutoff; required for the coupled solver"
    )
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--min-khz", type=float, default=80.0)
    parser.add_argument("--snr", type=float, default=5.0)
    parser.add_argument(
        "--reg", type=float, default=1e-2, help="Relative Tikhonov regularization"
    )
    parser.add_argument(
        "--mixing", nargs="+", default=["4,1", "3,4", "6,3"], metavar="MX,MY"
    )
    parser.add_argument(
        "--channel",
        type=int,
        choices=(0, 1),
        default=0,
        help="Map receive channel (0=x, 1=y)",
    )
    args = parser.parse_args()
    if args.supersample < 1 or args.chunk_size < 1 or args.reg <= 0:
        parser.error("Supersampling, chunk size and regularization must be positive")
    if "coupled_brown_neel_fokker_planck" in args.models and (
        args.degree is None or args.degree < 2
    ):
        parser.error("The coupled model requires --degree of at least 2")
    run(args)
