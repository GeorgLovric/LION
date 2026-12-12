# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : YOUR NAME (after the CT Geometry by Ander Biguri)
# =============================================================================
"""The MPI scanner and tracer that make a model-based MPI system matrix: the
MPI operator's parameters, as ``Geometry`` is CT's."""

import copy
import json
import math
import warnings

import numpy as np

# Shape/size/spacing arithmetic shared with the CT geometry
from LION.operators.ct.ct_geometry import (
    _RTOL,
    _agree,
    _computed,
    _disagree_message,
    _finite_numbers,
    _is_unset,
    _triple_values,
)
from LION.utils.parameter import LIONParameter, OperatorParameters

# The image is fixed by any two of (shape, size, spacing): size = shape * spacing.
IMAGE = ("image_shape", "image_size", "voxel_size")
_TRIPLES = (IMAGE,)
_TRIPLE_NAMES = set(IMAGE)
# Stored as numpy arrays, however they are given.
_ARRAY_NAMES = _TRIPLE_NAMES | {
    "image_pos",
    "gradient",
    "drive_amplitude",
    "drive_dividers",
    "drive_phase",
    "receive_channels",
    "receive_sensitivity",
    "easy_axis",
}
MODES = ("lissajous", "radial")
PARTICLE_MODELS = (
    "langevin",
    "brownian_fokker_planck",
    "neel_fokker_planck",
    "coupled_brown_neel_fokker_planck",
    "brownian_fokker_planck_CUDA",
    "neel_fokker_planck_CUDA",
)
_MU_0 = 4e-7 * math.pi
_K_B = 1.380649e-23


class MPIGeometry(OperatorParameters):
    """
    Class holding an MPI scanner (field-free point, Lissajous trajectory) and
    tracer: the parameters of a model-based system matrix
    (``MPISystemMatrixOp``).

    Units are SI: lengths in m, fields as flux densities (mu_0 H) in T,
    gradients in T/m, frequencies in Hz.

    Axis orders:

    - **image arrays** follow LION's (and the CT geometry's) order, ``(z, y,
      x)``: ``image_shape``, ``image_size``, ``voxel_size``, ``image_pos``. A
      2D image is ``[1, ny, nx]``, its depth the slice thickness;
    - **field vectors** follow the MPI order, ``(x, y, z)``: ``gradient``,
      ``drive_amplitude``, ``drive_dividers``, ``drive_phase`` and the axes in
      ``receive_channels``.

    The image is given by any two of ``image_shape`` (voxels), ``image_size``
    and ``voxel_size``: size = shape * spacing. The third is computed when
    read, as in the CT geometry.

    The fields:

    - selection field ``B_S(r) = gradient * r`` (a diagonal gradient, e.g.
      ``[-1, -1, 2]`` T/m: Maxwell's equations need it to sum to 0);
    - drive field ``B_D,i(t) = drive_amplitude_i sin(2 pi f_i t +
      drive_phase_i)``, with ``f_i = base_frequency / drive_dividers_i``. Axes
      with no amplitude are not driven;
    - one repetition of the trajectory lasts ``lcm(dividers of the driven
      axes) / base_frequency``, sampled ``num_samples`` times (``None``: at
      ``base_frequency``).

    Receive coils: one per entry of ``receive_channels`` (an axis, 0 = x),
    homogeneous, with sensitivity ``receive_sensitivity`` (T/A) and an ideal
    receive chain (no transfer function).

    Frequencies: the measurements are the Fourier coefficients of one period,
    at ``frequency_indices`` if set, else those between ``min_frequency`` and
    ``max_frequency`` (``None``: Nyquist). ``min_frequency`` removes the drive
    frequencies, which the scanner filters out.

    Concentration: the image is in units of ``reference_concentration``
    (particles per m^3; 1e18 is about 1 mmol Fe/L for 30 nm magnetite cores),
    so that images of order 1 give measurements, adjoints and system matrices
    well within float32.

    Tracer: ``particle_model``, ``core_diameter`` (m),
    ``saturation_magnetization`` (A/m) and ``temperature`` (K). The models:

    - "langevin": equilibrium, no relaxation;
    - "brownian_fokker_planck": Brownian rotation of particles of
      ``hydrodynamic_diameter`` (m) in a fluid of ``viscosity`` (Pa s), by
      the Fokker-Planck equation, expanded in spherical harmonics up to
      ``fp_max_degree`` (None: chosen from the strongest field and the
      relaxation; see ``fokker_planck.default_degree``). Much slower than
      "langevin" (minutes for 32 x 32): keep the operator's
      ``system_matrix`` and give it to the next operator;
    - "neel_fokker_planck": Neel rotation of the moments inside fixed
      particles, by Brown's Fokker-Planck equation (as MNPDynamics.jl), with
      a uniaxial ``anisotropy_constant`` K (J/m^3) along ``easy_axis`` (x,
      y, z; the same for all particles), Gilbert damping ``gilbert_damping``
      and ``gyromagnetic_ratio`` (rad/(s T)); same ``fp_max_degree``. Much
      slower again (seconds to minutes per voxel), and the cost grows
      steeply with the core size: prefer cores of about 20 nm.
    - "brownian_fokker_planck_CUDA" and "neel_fokker_planck_CUDA": optional
      CUDA integrators with the same tracer and harmonic parameters.
    - "coupled_brown_neel_fokker_planck": joint rotation of the moment and
      the particle's uniaxial easy axis (Weizenecker, 2018, model 1). Uses
      the Brownian fluid parameters and the Neel magnetic parameters.
      Set ``fp_max_degree`` explicitly to at least 2. The harmonic state
      grows roughly as the fourth power of the degree.

    ``check_geometry()`` checks that the geometry is complete and consistent.
    It runs when an operator is built from it and when it is saved.
    """

    def __init__(self, **kwargs):
        # __init__ also runs again on an existing geometry (load()):
        # forget values set before.
        for name in _TRIPLE_NAMES:
            self.__dict__.pop(name, None)

        self.mode = kwargs.get("mode", None)

        for name in _TRIPLE_NAMES:
            if kwargs.get(name, None) is not None:
                setattr(self, name, kwargs[name])
        self.image_pos = kwargs.get("image_pos", [0, 0, 0])

        # Fields
        self.gradient = kwargs.get("gradient", None)
        self.drive_amplitude = kwargs.get("drive_amplitude", None)
        self.base_frequency = kwargs.get("base_frequency", None)
        self.drive_dividers = kwargs.get("drive_dividers", None)
        self.drive_phase = kwargs.get("drive_phase", [0.0, 0.0, 0.0])
        self.num_samples = kwargs.get("num_samples", None)

        # Receive chain
        self.receive_channels = kwargs.get("receive_channels", None)
        self.receive_sensitivity = kwargs.get("receive_sensitivity", None)
        self.min_frequency = kwargs.get("min_frequency", 0.0)
        self.max_frequency = kwargs.get("max_frequency", None)
        self.frequency_indices = kwargs.get("frequency_indices", None)
        self.reference_concentration = kwargs.get("reference_concentration", 1e18)

        # Tracer
        self.particle_model = kwargs.get("particle_model", "langevin")
        self.plot_trajectory = kwargs.get("plot_trajectory", False)
        self.radial_spokes = kwargs.get("radial_spokes", 16)
        self.core_diameter = kwargs.get("core_diameter", None)
        self.saturation_magnetization = kwargs.get("saturation_magnetization", None)
        self.temperature = kwargs.get("temperature", None)
        self.hydrodynamic_diameter = kwargs.get("hydrodynamic_diameter", None)
        self.viscosity = kwargs.get("viscosity", 1e-3)
        self.fp_max_degree = kwargs.get("fp_max_degree", None)
        # Neel rotation (defaults of MNPDynamics.jl)
        self.anisotropy_constant = kwargs.get("anisotropy_constant", 625.0)
        self.easy_axis = kwargs.get("easy_axis", [0.0, 0.0, 1.0])
        self.gilbert_damping = kwargs.get("gilbert_damping", 0.1)
        self.gyromagnetic_ratio = kwargs.get("gyromagnetic_ratio", 1.75e11)

        for triple in _TRIPLES:
            given = _triple_values(self, triple)
            if len(given) == 3 and not _agree(
                given[triple[1]], given[triple[0]] * given[triple[2]]
            ):
                raise ValueError(_disagree_message(triple, given))

    def __setattr__(self, name, value):
        if name in _TRIPLE_NAMES and value is None:
            # Unset: computed from the two others from now on
            self.__dict__.pop(name, None)
            return
        if name in _ARRAY_NAMES and value is not None:
            value = np.array(value)
        if name == "frequency_indices" and value is not None:
            value = np.array(value, dtype=int)
        super().__setattr__(name, value)

    def __getattr__(self, name):
        # Only called for attributes that are not set: a triple's third value is
        # computed from the two others (None if they are not both set).
        if name in _TRIPLE_NAMES:
            for triple in _TRIPLES:
                if name in triple:
                    return _computed(_triple_values(self, triple), triple, name)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def __setstate__(self, state):
        # Unpickling (also copy.deepcopy): a stored voxel_size that disagrees
        # with the size and shape is computed again.
        state = dict(state)
        for triple in _TRIPLES:
            if all(name in state for name in triple) and not _agree(
                np.asarray(state[triple[1]]),
                np.asarray(state[triple[0]]) * np.asarray(state[triple[2]]),
            ):
                state = _saved_triples(state)
                break
        self.__dict__.update(state)

    # ------------------------------------------------------------------
    # Values computed from the parameters
    # ------------------------------------------------------------------
    @property
    def driven_axes(self) -> np.ndarray:
        """The axes (0 = x) with a drive field."""
        return np.flatnonzero(np.asarray(self.drive_amplitude, dtype=float) != 0)

    @property
    def drive_frequencies(self) -> np.ndarray:
        """The drive frequency of each axis (Hz), x, y, z."""
        return float(self.base_frequency) / np.asarray(self.drive_dividers, dtype=float)

    # @property
    # def period_samples(self) -> int:
    #     """The length of one repetition of the trajectory, in samples at
    #     ``base_frequency``: the lcm of the driven axes' dividers."""
    #     dividers = [int(d) for d in np.asarray(self.drive_dividers)[self.driven_axes]]
    #     return math.lcm(*dividers) if dividers else 1
    
    @property
    def period_samples(self) -> int:
        """Duration of one complete scan in base-frequency clock ticks."""
        if self.mode == "radial":
            ticks_per_spoke = int(self.drive_dividers[0])
            return int(self.radial_spokes) * ticks_per_spoke

        dividers = [int(self.drive_dividers[i]) for i in self.driven_axes]
        return math.lcm(*dividers) if dividers else 1

    @property
    def period(self) -> float:
        """The length of one repetition of the trajectory (s)."""
        return self.period_samples / float(self.base_frequency)

    @property
    def samples(self) -> int:
        """The number of time samples in one period (``num_samples``, or one
        per ``1 / base_frequency``)."""
        if self.num_samples is None:
            return self.period_samples
        return int(self.num_samples)

    @property
    def frequencies(self) -> np.ndarray:
        """The frequencies (Hz) of all Fourier coefficients of one period
        (``rfft``)."""
        return np.arange(self.samples // 2 + 1) / self.period

    @property
    def selected_frequency_indices(self) -> np.ndarray:
        """The indices (into ``frequencies``) of the measured coefficients:
        ``frequency_indices`` if set, else the band ``min_frequency`` to
        ``max_frequency``."""
        if self.frequency_indices is not None:
            return np.asarray(self.frequency_indices, dtype=int)
        f = self.frequencies
        f_max = np.inf if self.max_frequency is None else float(self.max_frequency)
        return np.flatnonzero((f >= float(self.min_frequency)) & (f <= f_max))

    @property
    def particle_moment(self) -> float:
        """The magnetic moment of one particle, ``M_S * pi d^3 / 6`` (A m^2)."""
        return (
            float(self.saturation_magnetization)
            * math.pi
            * float(self.core_diameter) ** 3
            / 6
        )

    @property
    def beta(self) -> float:
        """``m / (k_B T)`` (1/T): the Langevin argument per tesla of field."""
        return self.particle_moment / (_K_B * float(self.temperature))

    @property
    def brownian_relaxation_time(self) -> float:
        """``tau_B = 3 viscosity V_H / (k_B T)`` (s), ``V_H`` the
        hydrodynamic volume."""
        volume = math.pi * float(self.hydrodynamic_diameter) ** 3 / 6
        return 3 * float(self.viscosity) * volume / (_K_B * float(self.temperature))

    @property
    def neel_relaxation_time(self) -> float:
        r"""``tau_N = M_S V_c (1 + alpha^2) / (2 gamma alpha k_B T)`` (s): the
        time scale of the Neel Fokker-Planck equation (MNPDynamics.jl's
        ``τNeel``), the time thermal fluctuations take to turn the moment
        inside the particle. It is not the relaxation time of the signal: the
        Fokker-Planck equation gives that (about ``tau_N e^sigma`` for a
        large ``anisotropy``, and faster in strong fields)."""
        volume = math.pi * float(self.core_diameter) ** 3 / 6
        Ms = float(self.saturation_magnetization)
        alpha = float(self.gilbert_damping)
        return (
            Ms * volume * (1 + alpha**2)
            / (2 * float(self.gyromagnetic_ratio) * alpha * _K_B * float(self.temperature))
        )

    @property
    def anisotropy(self) -> float:
        """``sigma = K V_c / (k_B T)``: the anisotropy barrier in units of the
        thermal energy."""
        volume = math.pi * float(self.core_diameter) ** 3 / 6
        return float(self.anisotropy_constant) * volume / (_K_B * float(self.temperature))

    @property
    def max_field(self) -> float:
        """The largest field magnitude (T) over the voxel centres and the
        trajectory (a bound: each axis at its largest at once)."""
        positions = np.abs(self.voxel_positions()).max(axis=0)
        gradient = np.abs(np.asarray(self.gradient, dtype=float))
        amplitude = np.abs(np.asarray(self.drive_amplitude, dtype=float))
        return float(np.linalg.norm(gradient * positions + amplitude))

    def voxel_positions(self) -> np.ndarray:
        """The centres of the voxels as an ``(N, 3)`` array in ``(x, y, z)``
        (m), with the voxels in the order of ``image.reshape(-1)``."""
        shape = np.asarray(self.image_shape, dtype=int)
        spacing = np.asarray(self.voxel_size, dtype=float)
        size = np.asarray(self.image_size, dtype=float)
        pos = np.asarray(self.image_pos, dtype=float)
        axes = [
            pos[i] - size[i] / 2 + (np.arange(shape[i]) + 0.5) * spacing[i]
            for i in range(3)
        ]  # z, y, x
        z, y, x = np.meshgrid(*axes, indexing="ij")
        return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    # ------------------------------------------------------------------
    # LION interface
    # ------------------------------------------------------------------
    def spec_kwargs(self):
        """The values a spec of this geometry holds (``LION.utils.spec``), after
        ``check_geometry()``: only the values that were set."""
        check_geometry(self)
        return dict(vars(self))

    def serialize(self):
        """The geometry as a dict, after ``check_geometry()``: only the values
        that were set, not the computed ones."""
        check_geometry(self)
        return super().serialize()

    def make_operator(self, *, chunk_size: int = 1024, verbose: int = 0):
        """The model-based MPI operator for this geometry
        (``MPISystemMatrixOp``). Set ``verbose=1`` to show progress after each
        batch of ``chunk_size`` voxels."""
        from LION.operators.mpi.MPISystemMatrixOp import MPISystemMatrixOp

        return MPISystemMatrixOp(self, chunk_size=chunk_size, verbose=verbose)

    @property
    def split_count(self) -> int:
        """MPI splits along the measured frequencies: one unit per frequency
        (all receive channels)."""
        return len(self.selected_frequency_indices)

    def split(self, indices) -> "MPIGeometry":
        """A copy of the geometry with only the measured frequencies
        ``indices`` (positions in ``selected_frequency_indices``)."""
        geometry = copy.deepcopy(self)
        geometry.frequency_indices = self.selected_frequency_indices[list(indices)]
        return geometry

    def split_measurements(self, y, indices):
        """The frequencies ``indices`` of the measurements ``y`` (shape ``(...,
        channels, frequencies, 2)``, batched or not)."""
        return y[..., list(indices), :]

    def load(self, fname):
        """Load a geometry saved as JSON (see ``init_from_parameter``)."""
        with open(fname, encoding="utf-8") as f:
            d = json.load(f)
        self.__init__(**_saved_triples(d))

    @classmethod
    def init_from_parameter(cls, parameter: LIONParameter):
        """The MPIGeometry of a geometry saved as JSON and loaded as a
        LIONParameter. Where a file has all three image values, the voxel size
        is computed again from the size and shape."""
        kwargs = {
            name: getattr(parameter, name)
            for name in _PARAMETER_NAMES
            if hasattr(parameter, name)
        }
        return cls(**_saved_triples(kwargs))

    @staticmethod
    def default_parameters():
        """
        Parameters used: https://magneticparticleimaging.github.io/OpenMPIData.jl/latest/calibration.html
        
        A 2D Bruker-like scanner: 2.5 MHz base frequency, dividers 102 and
        96 (about 24.5 and 26.0 kHz, giving a 17/16 frequency ratio), 12 mT drive amplitude, gradient -1, -1,
        2 T/m, x and y receive coils; a 24 x 24 mm field of view of 32 x 32
        voxels (1 mm slice); 30 nm Langevin particles (magnetite, 293 K),
        images in units of 1e18 particles/m^3; frequencies from 80 kHz. For the Fokker-Planck model: 50 nm
        hydrodynamic diameter in water (1 mPa s).
        https://magneticparticleimaging.github.io/OpenMPIData.jl/latest/scanners.html
        """
        return MPIGeometry(                                 # From MNPDynamics.jl, the default parameters for Néel Fokker-Planck model are:
            mode="lissajous",                               #
            plot_trajectory=False,                          # Do you want to plot the trajectory of the FFP? (default: False)
            image_shape=[1, 19, 19],                        # (z, y, x) in voxels –> get an error when z>1, because the FFP trajectory is 2D and the system matrix is computed for a single slice
            image_size=[12e-3, 24e-3, 24e-3],               # Sampled FoV
            gradient=[-1.0, -1.0, 2.0],                     #
            drive_amplitude=[12e-3, 12e-3, 0.0],            #
            base_frequency=2.5e6,                           #
            drive_dividers=[102, 96, 99],                   #
            receive_channels=[0, 1],                        #
            receive_sensitivity=[1.0, 1.0],                 #
            min_frequency=80e3,                             #
            reference_concentration=1e18,                   #
            particle_model="langevin",                      #
            core_diameter=30e-9,                            # DCore = 20e-9, 
            saturation_magnetization=0.6 / _MU_0,           # 474000.0, which is roughly the same here,
            temperature=293.0,                              # temp. = 293.0,
            hydrodynamic_diameter=50e-9,                    # DHydro = DCore,
            viscosity=1e-3,                                 # η = 1e-3 (fluid visosity), 
            fp_max_degree=None,                             #
            anisotropy_constant=625.0,                      # kAnis = 625 J/m^3
            easy_axis=[0.0, 0.0, 1.0],                      # n = z (scalar kAnis)
            gilbert_damping=0.1,                            # α = 0.1
            gyromagnetic_ratio=1.75e11,                     # gamGyro = 1.75e11 rad/(s T)
        )
        # return MPIGeometry(                                 # From MNPDynamics.jl, the default parameters for Néel Fokker-Planck model are:
        #     mode="lissajous",                               #
        #     plot_trajectory=False,                          # Do you want to plot the trajectory of the FFP? (default: False)
        #     image_shape=[1, 64, 64],                        #
        #     image_size=[12e-3, 24e-3, 24e-3],               #
        #     gradient=[-1.0, -1.0, 2.0],                     #
        #     drive_amplitude=[12e-3, 12e-3, 0.0],            #
        #     base_frequency=2.5e6,                           #
        #     drive_dividers=[102, 96, 99],                   #
        #     receive_channels=[0, 1],                        #
        #     receive_sensitivity=[1.0, 1.0],                 #
        #     min_frequency=80e3,                             #
        #     reference_concentration=1e18,                   #
        #     particle_model="langevin",                      #
        #     core_diameter=30e-9,                            # DCore = 20e-9, 
        #     saturation_magnetization=0.6 / _MU_0,           # 474000.0, which is roughly the same here,
        #     temperature=293.0,                              # temp. = 293.0,
        #     hydrodynamic_diameter=50e-9,                    # DHydro = DCore,
        #     viscosity=1e-3,                                 # η = 1e-3 (fluid visosity), 
        #     fp_max_degree=None,                             #
        #     anisotropy_constant=625.0,                      # kAnis = 625 J/m^3
        #     easy_axis=[0.0, 0.0, 1.0],                      # n = z (scalar kAnis)
        #     gilbert_damping=0.1,                            # α = 0.1
        #     gyromagnetic_ratio=1.75e11,                     # gamGyro = 1.75e11 rad/(s T)
        # )

    def __str__(self):
        string = []
        string.append("MPI Geometry")
        string.append("MPI type/mode = " + str(self.mode))
        string.append("-----")
        string.append("Fields (x, y, z)")
        string.append("Gradient = " + str(self.gradient) + " T/m")
        string.append("Drive amplitude = " + str(self.drive_amplitude) + " T")
        string.append(
            "Drive frequencies = " + str(np.round(self.drive_frequencies, 1)) + " Hz"
        )
        string.append(
            f"Period = {self.period * 1e3:.4g} ms, {self.samples} samples, "
            f"{self.split_count} measured frequencies"
        )
        string.append("Receive channels = " + str(self.receive_channels))
        string.append("-----")
        string.append("Image (z, y, x)")
        string.append("Image shape = " + str(self.image_shape))
        string.append("Image size = " + str(self.image_size) + " m")
        string.append("-----")
        string.append(
            f"Tracer = {self.particle_model}, d = {self.core_diameter} m, "
            f"M_S = {self.saturation_magnetization} A/m, T = {self.temperature} K"
        )
        particle_model = str(self.particle_model).removesuffix("_CUDA")
        coupled = particle_model == "coupled_brown_neel_fokker_planck"
        if particle_model == "brownian_fokker_planck" or coupled:
            string.append(
                f"d_H = {self.hydrodynamic_diameter} m, viscosity = "
                f"{self.viscosity} Pa s, tau_B = "
                f"{self.brownian_relaxation_time * 1e6:.3g} us"
            )
        if coupled:
            string.append(
                f"K = {self.anisotropy_constant} J/m^3 (sigma = "
                f"{self.anisotropy:.3g}) with a rotating easy axis, "
                f"alpha = {self.gilbert_damping}, "
                f"tau_N = {self.neel_relaxation_time * 1e9:.3g} ns, "
                f"fp_max_degree = {self.fp_max_degree}"
            )
        elif particle_model == "neel_fokker_planck":
            string.append(
                f"K = {self.anisotropy_constant} J/m^3 (sigma = "
                f"{self.anisotropy:.3g}) along {np.asarray(self.easy_axis).tolist()}, "
                f"alpha = {self.gilbert_damping}, tau_N = "
                f"{self.neel_relaxation_time * 1e9:.3g} ns"
            )
        return "\n".join(string)


_PARAMETER_NAMES = (
    "mode",
    "plot_trajectory",
    "radial_spokes",
    "image_pos",
    "gradient",
    "drive_amplitude",
    "base_frequency",
    "drive_dividers",
    "drive_phase",
    "num_samples",
    "receive_channels",
    "receive_sensitivity",
    "min_frequency",
    "max_frequency",
    "frequency_indices",
    "reference_concentration",
    "particle_model",
    "core_diameter",
    "saturation_magnetization",
    "temperature",
    "hydrodynamic_diameter",
    "viscosity",
    "fp_max_degree",
    "anisotropy_constant",
    "easy_axis",
    "gilbert_damping",
    "gyromagnetic_ratio",
) + IMAGE


def _saved_triples(d: dict) -> dict:
    """Saved geometry values, with the voxel size left out where the image's
    three values are all there (it is computed again from size and shape)."""
    d = dict(d)
    for triple in _TRIPLES:
        shape_name, size_name, spacing_name = triple
        if all(d.get(name, None) is not None for name in triple):
            shape, size = np.array(d[shape_name]), np.array(d[size_name])
            spacing = d.pop(spacing_name)
            if not _agree(size, shape * np.array(spacing)):
                warnings.warn(
                    f"The saved {spacing_name} {np.asarray(spacing).tolist()} does "
                    f"not match {size_name} / {shape_name}; it is computed again as "
                    f"{(size / shape).tolist()}."
                )
    return d


def _positive(value) -> bool:
    return (
        not _is_unset(value)
        and _finite_numbers(value)
        and np.all(np.asarray(value, dtype=float) > 0)
    )


def check_geometry(geometry: MPIGeometry) -> None:
    """Check that an MPI geometry is complete and consistent, and raise a
    ValueError listing every problem if not.

    Run when an operator is built from the geometry (``MPISystemMatrixOp``)
    and when it is saved. Checks:

    - ``mode`` is "lissajous", ``particle_model`` one of ``PARTICLE_MODELS``;
    - image: at least two of shape, size and spacing are set, and if all three
      are, they agree; the shape is 3 positive whole numbers, size and
      spacing positive; ``image_pos`` is 3 finite numbers;
    - fields: ``gradient``, ``drive_amplitude`` and ``drive_phase`` are 3
      finite numbers, at least one axis is driven, ``base_frequency`` is
      positive and ``drive_dividers`` are 3 positive whole numbers;
      ``num_samples`` (if set) is a whole number of at least 2;
    - receive: ``receive_channels`` are distinct axes (0, 1, 2), with one
      positive ``receive_sensitivity`` each; at least one frequency is
      measured, and ``frequency_indices`` (if set) are valid;
    - tracer: ``core_diameter``, ``saturation_magnetization``,
      ``temperature`` and ``reference_concentration`` are positive; for "brownian_fokker_planck",
      ``hydrodynamic_diameter`` (at least ``core_diameter``) and
      ``viscosity`` are positive; for "neel_fokker_planck",
      ``anisotropy_constant`` is at least 0, ``easy_axis`` 3 numbers not all
      0, ``gilbert_damping`` and ``gyromagnetic_ratio`` positive. These models
      accept ``fp_max_degree`` of None or a whole number of at least 1.
      The coupled model requires both sets of physical parameters except
      for the fixed ``easy_axis``, and a whole ``fp_max_degree`` of at least 2.

    It warns (does not raise) when the gradient does not sum to 0 (not a field
    Maxwell's equations allow) and when the trajectory does not cover the
    image (``drive_amplitude / |gradient|`` smaller than half the image).
    """
    if not isinstance(geometry, MPIGeometry):
        raise ValueError(
            "Expected a LION.operators.mpi.mpi_geometry.MPIGeometry, got "
            f"{type(geometry).__name__}"
        )
    problems = []

    if geometry.mode not in MODES:
        problems.append(f"mode is {geometry.mode!r}; it must be one of {MODES}")
    if geometry.particle_model not in PARTICLE_MODELS:
        problems.append(
            f"particle_model is {geometry.particle_model!r}; it must be one of "
            f"{PARTICLE_MODELS}"
        )

    # Image
    shape_name, size_name, spacing_name = IMAGE
    given = _triple_values(geometry, IMAGE)
    image_ok = False
    if len(given) < 2:
        problems.append(
            f"two of {', '.join(IMAGE)} are needed; "
            f"set: {', '.join(given) if given else 'none'}"
        )
    elif len(given) == 3 and not _agree(
        given[size_name], given[shape_name] * given[spacing_name]
    ):
        problems.append(_disagree_message(IMAGE, given))
    else:
        shape = getattr(geometry, shape_name)
        if not _finite_numbers(shape, 3):
            problems.append(f"{shape_name} must be 3 numbers, it is {shape}")
        elif not np.allclose(shape, np.rint(shape), rtol=_RTOL, atol=0):
            problems.append(
                f"{shape_name} must be whole numbers of voxels, it is "
                f"{np.asarray(shape).tolist()} ({size_name} / {spacing_name})"
            )
        elif np.any(np.asarray(shape) <= 0):
            problems.append(f"{shape_name} must be positive, it is {shape}")
        else:
            image_ok = True
        for name in (size_name, spacing_name):
            value = getattr(geometry, name)
            if not _finite_numbers(value, 3) or np.any(np.asarray(value) <= 0):
                image_ok = False
                problems.append(f"{name} must be 3 positive numbers, it is {value}")
    if not _finite_numbers(geometry.image_pos, 3):
        problems.append(f"image_pos must be 3 numbers, it is {geometry.image_pos}")

    # Fields
    fields_ok = True
    for name in ("gradient", "drive_amplitude", "drive_phase"):
        value = getattr(geometry, name)
        if _is_unset(value) or not _finite_numbers(value, 3):
            problems.append(f"{name} must be 3 numbers (x, y, z), it is {value}")
            fields_ok = False
    if fields_ok and len(geometry.driven_axes) == 0:
        problems.append("drive_amplitude is 0 on every axis: nothing is driven")
        fields_ok = False
    if not _positive(geometry.base_frequency) or np.ndim(geometry.base_frequency) != 0:
        problems.append(
            f"base_frequency must be a positive number, it is {geometry.base_frequency}"
        )
        fields_ok = False
    dividers = geometry.drive_dividers
    if (
        _is_unset(dividers)
        or not _finite_numbers(dividers, 3)
        or not np.allclose(dividers, np.rint(dividers))
        or np.any(np.asarray(dividers) <= 0)
    ):
        problems.append(
            f"drive_dividers must be 3 positive whole numbers, it is {dividers}"
        )
        fields_ok = False
    if geometry.num_samples is not None and (
        not _finite_numbers(geometry.num_samples)
        or np.ndim(geometry.num_samples) != 0
        or int(geometry.num_samples) != geometry.num_samples
        or geometry.num_samples < 2
    ):
        problems.append(
            f"num_samples must be a whole number of at least 2 (or None), it is "
            f"{geometry.num_samples}"
        )
        fields_ok = False

    # Receive chain
    channels = geometry.receive_channels
    if (
        _is_unset(channels)
        or not _finite_numbers(channels)
        or np.ndim(channels) != 1
        or np.size(channels) == 0
        or not set(np.asarray(channels).tolist()) <= {0, 1, 2}
        or len(set(np.asarray(channels).tolist())) != np.size(channels)
    ):
        problems.append(
            f"receive_channels must be distinct axes 0, 1 or 2 (x, y, z), it is "
            f"{channels}"
        )
    elif not _positive(geometry.receive_sensitivity) or not _finite_numbers(
        geometry.receive_sensitivity, np.size(channels)
    ):
        problems.append(
            f"receive_sensitivity must be {np.size(channels)} positive numbers "
            f"(one per channel), it is {geometry.receive_sensitivity}"
        )
    if fields_ok:
        n_frequencies = len(geometry.frequencies)
        if geometry.frequency_indices is not None:
            idx = np.asarray(geometry.frequency_indices)
            if (
                idx.ndim != 1
                or idx.size == 0
                or idx.min() < 0
                or idx.max() >= n_frequencies
            ):
                problems.append(
                    f"frequency_indices must be indices into the {n_frequencies} "
                    f"frequencies of one period, it is {geometry.frequency_indices}"
                )
        elif len(geometry.selected_frequency_indices) == 0:
            problems.append(
                f"no frequency between min_frequency ({geometry.min_frequency}) and "
                f"max_frequency ({geometry.max_frequency}) Hz is measured"
            )

    # Tracer
    for name in (
        "core_diameter",
        "saturation_magnetization",
        "temperature",
        "reference_concentration",
    ):
        value = getattr(geometry, name)
        if not _positive(value) or np.ndim(value) != 0:
            problems.append(f"{name} must be a positive number, it is {value}")
    particle_model = str(geometry.particle_model).removesuffix("_CUDA")
    coupled = particle_model == "coupled_brown_neel_fokker_planck"
    if particle_model == "brownian_fokker_planck" or coupled:
        d_h = geometry.hydrodynamic_diameter
        if not _positive(d_h) or np.ndim(d_h) != 0:
            problems.append(
                f"hydrodynamic_diameter must be a positive number for "
                f"{geometry.particle_model}, it is {d_h}"
            )
        elif _positive(geometry.core_diameter) and d_h < geometry.core_diameter:
            problems.append(
                f"hydrodynamic_diameter ({d_h}) must be at least core_diameter "
                f"({geometry.core_diameter})"
            )
        if not _positive(geometry.viscosity) or np.ndim(geometry.viscosity) != 0:
            problems.append(
                f"viscosity must be a positive number, it is {geometry.viscosity}"
            )
    if particle_model == "neel_fokker_planck" or coupled:
        K = geometry.anisotropy_constant
        if _is_unset(K) or not _finite_numbers(K) or np.ndim(K) != 0 or K < 0:
            problems.append(
                f"anisotropy_constant must be a number of at least 0, it is {K}"
            )
        if not coupled:
            axis = geometry.easy_axis
            if (
                _is_unset(axis)
                or not _finite_numbers(axis, 3)
                or not np.any(np.asarray(axis, dtype=float) != 0)
            ):
                problems.append(
                    f"easy_axis must be 3 numbers (x, y, z), not all 0, it is {axis}"
                )
        for name in ("gilbert_damping", "gyromagnetic_ratio"):
            value = getattr(geometry, name)
            if not _positive(value) or np.ndim(value) != 0:
                problems.append(f"{name} must be a positive number, it is {value}")
    if geometry.particle_model in PARTICLE_MODELS[1:]:
        L = geometry.fp_max_degree
        minimum_degree = 2 if coupled else 1
        if coupled and L is None:
            problems.append("Set fp_max_degree explicitly for the coupled model")
        if L is not None and (
            not _finite_numbers(L)
            or np.ndim(L) != 0
            or int(L) != L
            or L < minimum_degree
        ):
            problems.append(
                f"fp_max_degree must be a whole number of at least {minimum_degree}, "
                f"it is {L}"
            )

    if problems:
        raise ValueError("Invalid MPI geometry:\n- " + "\n- ".join(problems))

    # Valid but probably not meant
    gradient = np.asarray(geometry.gradient, dtype=float)
    if not np.isclose(gradient.sum(), 0, atol=1e-9 * np.abs(gradient).max()):
        warnings.warn(
            f"The gradient {gradient.tolist()} T/m does not sum to 0: no static "
            "field has it (Maxwell's equations)."
        )
    if image_ok:
        fov = np.asarray(geometry.image_size, dtype=float)[::-1]  # x, y, z
        amplitude = np.abs(np.asarray(geometry.drive_amplitude, dtype=float))
        with np.errstate(divide="ignore"):
            reach = np.where(gradient != 0, amplitude / np.abs(gradient), np.inf)
        for axis in geometry.driven_axes:
            if reach[axis] < fov[axis] / 2 * (1 - 1e-9):
                warnings.warn(
                    f"On axis {'xyz'[axis]} the field-free point reaches "
                    f"{reach[axis]:.3g} m from the centre, but the image extends "
                    f"{fov[axis] / 2:.3g} m: its edges are outside the drive field "
                    "of view."
                )
