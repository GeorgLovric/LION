"""
Load an MPI system matrix from an MDF v2 file, honouring the format's flags.

Returns the system matrix as S[channel, frequency, voxel] (complex), background
corrected, together with the metadata needed to interpret its structure:
frequencies, drive frequencies, mixing orders, SNR, grid size and voxel order.
"""

# The structure of an MPI system matrix is organised by channel × mixing order
# What the format actually tells you
# The MDF v2 spec documents every processing step as a flag in /measurement, and a reader is meant to check them:
# Layout: data can be stored as N×J×C×K, J×C×K×N, N×J×C×W, or J×C×W×N, where N = frames, J = drive-field periods per frame, C = receive channels, K = frequency components, and W = processed sampling points. Your .squeeze() guesses this. Squeezing also silently drops J, and drops C too if there’s only one channel. 
# Background: isBackgroundCorrected indicates the background signal has been subtracted, and isBackgroundFrame is an N-length mask where a true entry marks a background measurement. Your file has isBackgroundCorrected = 0, so you have to subtract it yourself. 
# Frame order: Background measurements are collected at the end in /measurement/data. The isFramePermutation flag indicates frames were reordered, and framePermutation holds the original frame order. This means my interpolation code two answers ago was wrong for this file. It used position in the file as time, but the background frames are all moved to the end. The correct time order comes from framePermutation. 
# Frequencies: isFrequencySelection indicates only a subset of frequencies was stored, and frequencySelection gives the indices of the selected components. The drive frequencies are stored directly: f_l equals baseFrequency divided by divider_l. So you don’t need my guessed dividers. 
# Voxel order: For a regular grid, the ordering is x first, then y, then z, and a different order can be documented in order. 
# SNR: snr is a J×C×K estimate of signal-to-noise for each recorded frequency component. That’s a better way to choose rows than a hard minFreq cutoff. 
# Receive chain: transferFunction holds unitless factors a_k per channel that map coil voltage to ADC voltage in the Fourier domain. That per-frequency complex factor is the global phase rotation I mentioned for your Argand plots. If you divide it out, you see the coil signal itself. 

"""
WARNING: If FramePermutation is not present, the code automatically subtracts the background as a mean across the signals rather than returning an error. 
This is somewhat reasonable, as the signals would be tiny relative to the background, but it is not what the MDF v2 spec recommends you to do – it SHOULD 
always contain the FramePermutation in the actual dataset.

Background frames: they were taken at e.g. acquisition frames 1, 90, 179, …, so one every 89 frames
"""

from dataclasses import dataclass
import warnings
 
import h5py
import numpy as np
 
 
# ---- small helpers ---------------------------------------------------------------------
def as_complex(a):
    """Complex array from h5py data: native complex, r/i compound, or (...,2) pairs."""
    a = np.asarray(a)
    if np.iscomplexobj(a):
        return a
    if a.dtype.names:
        r, i = a.dtype.names[:2]
        return a[r] + 1j * a[i]
    if a.shape[-1] == 2:
        return a[..., 0] + 1j * a[..., 1]
    raise ValueError(f"Can't interpret dtype {a.dtype}, shape {a.shape} as complex")
 
 
def _get(f, key, default=None):
    if key not in f:
        return default
    v = f[key][()]
    return v.decode() if isinstance(v, bytes) else v
 
 
def _flag(f, key):
    v = _get(f, key, 0)
    return bool(np.asarray(v).ravel()[0])
 
 
def _match(arr, shape):
    """arr with dimensions reversed if that is what matches `shape`
    (files written from Julia/column-major code appear reversed in h5py)."""
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.shape == tuple(shape):
        return arr
    if arr.T.shape == tuple(shape):
        return arr.T
    return arr.reshape(shape) if arr.size == np.prod(shape) else arr
 
 
def mixing_orders(bins, df, f_drive, max_order=30, tol=1e-3):
    """For each bin, the integers m (smallest sum |m|) with sum_d m_d f_d = bin * df."""
    D = len(f_drive)
    rng = np.arange(-max_order, max_order + 1)
    grids = np.meshgrid(*([rng] * D), indexing="ij")
    M = np.stack([g.ravel() for g in grids], axis=1)
    M = M[np.argsort(np.abs(M).sum(1), kind="stable")]
    fM = M @ np.asarray(f_drive)
    out = np.full((len(bins), D), np.nan)
    for i, b in enumerate(bins):
        hit = np.flatnonzero(np.abs(fM - b * df) < tol * df)
        if hit.size:
            out[i] = M[hit[0]]
    return out
 
 
# ---- shared reader for the /measurement group ---------------------------------------------
_FLAGS = ["isBackgroundCorrected", "isBackgroundFrame", "isFastFrameAxis", 
          "isFourierTransformed", "isFramePermutation", "isFrequencySelection",
          "isSpectralLeakageCorrected", "isTransferFunctionCorrected", "isSparsityTransformed", "isTransposed"]
# system matrix also has "framePermutation"
 
def _read_measurement_group(f, average_periods=True):
    """Return dict with data (C, K, N) complex spectra, flags, isBG, perm, bins, freq,
    and receiver / drive-field metadata."""
    flags = {k: _flag(f, "/measurement/" + k) for k in _FLAGS}
    if flags["isSparsityTransformed"]:
        raise NotImplementedError("Sparsity-transformed (compressed) data")
 
    raw = np.asarray(f["/measurement/data"][()])
    V = int(_get(f, "/acquisition/receiver/numSamplingPoints"))
    bw = float(_get(f, "/acquisition/receiver/bandwidth"))
    tf = _get(f, "/acquisition/receiver/transferFunction")
    conv = _get(f, "/acquisition/receiver/dataConversionFactor")
    base = float(_get(f, "/acquisition/drivefield/baseFrequency"))
    div = np.atleast_2d(_get(f, "/acquisition/drivefield/divider"))
    perm = _get(f, "/measurement/framePermutation")
    fsel = _get(f, "/measurement/frequencySelection")
 
    # number of frames: from the BG mask if stored, otherwise the slowest/fastest axis
    isBG = _get(f, "/measurement/isBackgroundFrame")
    frame_last = flags["isFastFrameAxis"] or flags["isTransposed"]
    if isBG is not None:
        isBG = np.asarray(isBG).astype(bool).ravel()
        Nf = isBG.size
    else:
        Nf = raw.shape[-1] if frame_last else raw.shape[0]
        isBG = np.zeros(Nf, bool)
 
    # time-domain data: raw integers -> volts, stays real; FD data -> complex
    if flags["isFourierTransformed"]:
        data = as_complex(raw)
    else:
        data = raw.astype(float)
 
    # bring to (N, J, C, K|W)
    if data.ndim == 3:                               # J squeezed away (J == 1)
        data = data[..., None, :, :] if data.shape[0] == Nf else data[None]
    if data.shape[-1] == Nf and data.shape[0] != Nf:
        frame_last = True
    if frame_last:
        data = np.moveaxis(data, -1, 0)
    assert data.shape[0] == Nf, f"frame axis not found: data {data.shape}, N={Nf}"
    N, J, C, _ = data.shape
 
    if not flags["isFourierTransformed"]:
        if conv is not None and np.issubdtype(raw.dtype, np.integer):
            a_b = _match(np.asarray(conv, float), (C, 2))
            data = data * a_b[:, 0][None, None, :, None] + a_b[:, 1][None, None, :, None]
        data = np.fft.rfft(data, axis=-1)            # same convention as numpy/MDF example
 
    if J > 1 and average_periods:
        warnings.warn(f"averaging J={J} periods per frame; pass average_periods=False "
                      "for multi-patch data")
    data = data.mean(axis=1) if average_periods else data      # (N, C, K) or (N, J, C, K)
    data = np.moveaxis(data, 0, -1)                             # (C, K, N) / (J, C, K, N)
 
    # frequencies of the stored bins
    df = 2 * bw / V                                  # bin spacing = 1 / period
    K = data.shape[-2]
    one_based = perm is not None and np.asarray(perm).min() == 1
    if flags["isFrequencySelection"] and fsel is not None:
        bins = np.asarray(fsel).ravel().astype(int)
        if one_based or bins.max() > V // 2:
            bins = bins - 1
    else:
        bins = np.arange(K)
    f_drive = base / div[:, 0] if div.shape[0] > 1 else base / div.ravel()
    f_drive = f_drive[np.isfinite(f_drive)]
 
    return dict(data=data, flags=flags, isBG=isBG, perm=perm, bins=bins,
                freq=bins * df, df=df, V=V, f_drive=f_drive, tf=tf, C=C, K=K)
 
 
def _subtract_background(data, isBG, perm, mode):
    """data (..., N). Returns (foreground - background, background), both (..., N_fg)."""
    fg, B = data[..., ~isBG], data[..., isBG]
    if mode is None or B.shape[-1] == 0:
        return fg, np.zeros_like(fg)
    if mode == "mean" or B.shape[-1] == 1:
        bg = np.broadcast_to(B.mean(-1, keepdims=True), fg.shape).copy()
        return fg - bg, bg
    t = np.arange(isBG.size, dtype=float) if perm is None else np.asarray(perm, float).ravel()
    tb, tfg = t[isBG], t[~isBG]                      # acquisition times
    o = np.argsort(tb)
    tb, B = tb[o], B[..., o]
    j = np.clip(np.searchsorted(tb, tfg), 1, len(tb) - 1)
    w = np.clip((tfg - tb[j - 1]) / (tb[j] - tb[j - 1]), 0, 1)
    bg = B[..., j - 1] * (1 - w) + B[..., j] * w
    return fg - bg, bg
 
 
# ---- system matrix -------------------------------------------------------------------------
@dataclass
class SystemMatrix:
    S: np.ndarray            # (C, K, O) complex, background corrected
    freq: np.ndarray         # (K,) Hz
    bins: np.ndarray         # (K,) index of each bin in the full spectrum
    f_drive: np.ndarray      # (D,) Hz
    mixing: np.ndarray       # (K, D) mixing orders (nan if none found)
    snr: np.ndarray | None   # (C, K)
    size: np.ndarray         # (3,) voxels per dimension
    order: str               # voxel order, fastest first
    fov: np.ndarray | None
    bg: np.ndarray           # (C, K, O) subtracted background
    tf_applied: bool
    flags: dict
 
    def image(self, c, k):
        """Row (c, k) on the spatial grid, axes slowest -> fastest (e.g. [z,] y, x)."""
        dims = dict(zip(self.order, range(3)))
        shape = [self.size[dims[a]] for a in reversed(self.order)]
        return self.S[c, k].reshape(shape).squeeze()
 
    def find(self, *m):
        """Bin index k of mixing order m, e.g. sm.find(5, 0) or sm.find(3, -2, 0)."""
        m = np.asarray(m + (0,) * (self.mixing.shape[1] - len(m)))
        hit = np.flatnonzero(np.all(self.mixing == m, axis=1))
        return int(hit[0]) if hit.size else None
 
 
def load_system_matrix(filename, background="interp", transfer_function=False,
                       verbose=True):
    """background: "interp" (linear in acquisition time), "mean", or None.
    transfer_function: divide out /acquisition/receiver/transferFunction (coil voltage)."""
    with h5py.File(filename, "r") as f:
        m = _read_measurement_group(f)
        size = np.asarray(f["/calibration/size"][()]).ravel().astype(int)
        order = _get(f, "/calibration/order", "xyz")
        fov = _get(f, "/calibration/fieldOfView")
        snr = _get(f, "/calibration/snr")
 
    C, K = m["C"], m["K"]
    mode = None if m["flags"]["isBackgroundCorrected"] else background
    S, bg = _subtract_background(m["data"], m["isBG"], m["perm"], mode)
 
    tf_applied = False
    if transfer_function and m["tf"] is not None:
        a = _match(as_complex(m["tf"]), (C, K))
        S, bg, tf_applied = S / a[..., None], bg / a[..., None], True
    elif transfer_function:
        warnings.warn("no transferFunction stored; data left in ADC voltage")
 
    if snr is not None:
        snr = np.asarray(snr)
        if snr.size % (C * K) == 0:
            snr = _match(snr, (snr.size // (C * K), C, K)).mean(0)
 
    assert S.shape[-1] == np.prod(size), f"{S.shape[-1]} voxels vs size {size}"
    mixing = mixing_orders(m["bins"], m["df"], m["f_drive"])
    if verbose:
        print("flags:", {k: v for k, v in m["flags"].items() if v})
        print(f"S {S.shape} (channels, freqs, voxels); grid {size} order {order}; "
              f"{m['isBG'].sum()} BG frames; bg: "
              f"{'already corrected' if m['flags']['isBackgroundCorrected'] else background}"
              f"; transfer function {'applied' if tf_applied else 'not applied'}")
        print("drive frequencies [kHz]:", np.round(m["f_drive"] / 1e3, 3),
              f"; bin spacing {m['df']:.1f} Hz")
    return SystemMatrix(S, m["freq"], m["bins"], m["f_drive"], mixing, snr, size,
                        order, fov, bg, tf_applied, m["flags"])
 
 
# ---- measurement ---------------------------------------------------------------------------
@dataclass
class Measurement:
    u: np.ndarray            # (C, K) frame-averaged spectrum, or (C, K, N) if not averaged
    freq: np.ndarray
    bins: np.ndarray
    n_frames: int
    tf_applied: bool
    flags: dict
 
 
def load_measurement(filename, sm=None, frames=None, average=True, background="auto",
                     empty=None, transfer_function=None, verbose=True):
    """Load an MDF v2 measurement as spectra u[channel, freq(, frame)].
 
    sm:         SystemMatrix; if given, u is put on the same frequency bins and the
                transfer-function choice is copied, so S and u are processed alike.
    frames:     indices (into foreground frames) to keep, e.g. slice(0, 100).
    background: "auto" (subtract the mean of BG frames if any and not corrected),
                "mean", or None.
    empty:      filename of an empty-scanner measurement whose mean is subtracted
                (used when the measurement itself has no BG frames).
    """
    with h5py.File(filename, "r") as f:
        m = _read_measurement_group(f)
    data = m["data"]                                             # (C, K, N)
 
    corrected = m["flags"]["isBackgroundCorrected"]
    mode = None if (corrected or background is None) else "mean"
    u, _ = _subtract_background(data, m["isBG"], m["perm"], mode)
    if empty is not None and not corrected:
        e = load_measurement(empty, background=None, transfer_function=False,
                             verbose=False)
        assert np.array_equal(e.bins, m["bins"]), "empty measurement has other bins"
        u = u - e.u[..., None]
 
    if frames is not None:
        u = u[..., frames]
    n_frames = u.shape[-1]
    if average:
        u = u.mean(-1)
 
    if transfer_function is None:
        transfer_function = sm.tf_applied if sm is not None else False
    tf_applied = False
    if transfer_function and m["tf"] is not None:
        a = _match(as_complex(m["tf"]), (m["C"], m["K"]))
        u = u / (a if average else a[..., None])
        tf_applied = True
 
    bins, freq = m["bins"], m["freq"]
    if sm is not None:                                           # align to S's bins
        pos = {b: i for i, b in enumerate(bins)}
        missing = [b for b in sm.bins if b not in pos]
        assert not missing, f"{len(missing)} system-matrix bins not in measurement"
        idx = np.array([pos[b] for b in sm.bins])
        u, bins, freq = u[:, idx], bins[idx], freq[idx]
        assert u.shape[0] == sm.S.shape[0], "channel count differs from system matrix"
 
    if verbose:
        print("flags:", {k: v for k, v in m["flags"].items() if v})
        print(f"u {u.shape}; {n_frames} frames {'averaged' if average else 'kept'}; "
              f"{m['isBG'].sum()} BG frames in file; bg: "
              f"{'already corrected' if corrected else (mode or 'none')}"
              f"{' + empty file' if empty else ''}; "
              f"transfer function {'applied' if tf_applied else 'not applied'}")
        if not corrected and mode is None and empty is None:
            print("  note: no background subtracted from u")
    return Measurement(u, freq, bins, n_frames, tf_applied, m["flags"])
 
 
# ---- looking at one system-matrix component -------------------------------------------------
def phase_align(s):
    """Rotate a complex row so its dominant phase lies on the real axis.
    Returns (aligned row, phase, fraction of energy left in the imaginary part)."""
    phi = 0.5 * np.angle(np.sum(s ** 2))
    a = s * np.exp(-1j * phi)
    return a, phi, np.sum(a.imag ** 2) / max(np.sum(np.abs(a) ** 2), 1e-300)
 
 
def show_component(sm, c, k, cmap="RdBu_r"):
    """Four views of S[c, k]: phase-aligned real part, residual imaginary part
    (same colour scale), magnitude, and phase."""
    import matplotlib.pyplot as plt
    img = sm.image(c, k)
    a, phi, frac = phase_align(img)
    v = np.abs(a.real).max()
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    panels = [(a.real, cmap, (-v, v), "Re (phase aligned)"),
              (a.imag, cmap, (-v, v), f"Im residual ({frac:.1%} of energy)"),
              (np.abs(img), "viridis", (0, np.abs(img).max()), "|S|"),
              (np.angle(a), "twilight", (-np.pi, np.pi), "phase − φ")]
    for ax, (d, cm, (lo, hi), t) in zip(axs, panels):
        im = ax.imshow(d, cmap=cm, vmin=lo, vmax=hi, origin="lower")
        ax.set_title(t)
        fig.colorbar(im, ax=ax, shrink=0.8)
    m = sm.mixing[k]
    snr = f", SNR {sm.snr[c, k]:.1f}" if sm.snr is not None else ""
    fig.suptitle(f"channel {c}, {sm.freq[k]/1e3:.2f} kHz, mixing order "
                 f"{tuple(int(x) for x in m[np.isfinite(m)])}, φ = {np.degrees(phi):.0f}°{snr}")
    return fig
 
