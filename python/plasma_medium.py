"""A smooth, function-defined gyrotropic plasma medium.

A :class:`PlasmaMedium` describes a magnetized plasma by the physical fields
that define it (density, magnetic field, temperatures, collision rate, ...)
and a *closure* that turns those fields into the per-point coefficients of
MEEP's ``gyrotropic_field_susceptibility``:

    sigma        (the Drude/Lorentz strength; for a Drude plasma with
                  ``frequency = 1``, sigma = f_p^2 in MEEP frequency units)
    bias         (3-vector precession frequency f_c b, MEEP frequency units;
                  for electrons it points along -B)
    gamma_perp   (damping across the bias, MEEP units: rate / 2 pi)
    gamma_par    (damping along the bias)

MEEP evaluates the medium at every Yee point of every owned chunk, in
vectorized batches, so the plasma is one polarization field with no binning
in |B|, direction or damping.  MEEP never interprets the physical fields: only
the closure does, and it can be anything (the cold Drude closure here, or a
kinetic closure supplied by the caller).

Usage::

    plasma = mp.PlasmaMedium(
        closure=mp.ColdPlasmaClosure(unit=1e-3),          # lengths in mm
        n_e=mp.GridProfile((x, y, z), ne_grid),           # m^-3
        B=lambda x, y, z: np.stack([0*x, 0*x, b0(z)], -1),  # tesla
        nu=5e8,                                           # 1/s
        bounds=((-45, -45, -100), (45, 45, 100)),
    )
    sim = mp.Simulation(..., plasma_media=[plasma])

Field specifications
--------------------
Each field is one of

* a number (uniform);
* a vectorized callable ``f(x, y, z)`` taking 1-D coordinate arrays (lattice
  units) and returning shape ``(n,)`` (scalars) or ``(n, 3)`` (vectors, e.g.
  ``B``); a :class:`GridProfile` is such a callable;
* ``None`` (absent; the closure decides whether it needs it).

Edges
-----
MEEP point-samples susceptibilities (no subpixel averaging).  For a smooth
profile that is what you want.  Where the plasma has a real edge (a window
face, a wall, a sheath cut), pass ``density_quadrature=k``: the density field
is then averaged over a k x k x k sub-grid of each Yee point's voxel, which
replaces the staircase by the cell-averaged density.  Restrict it to the
points that need it with ``quadrature_mask(x, y, z) -> bool array``.  The
other fields are always point-sampled.
"""

from collections import namedtuple
from numbers import Number
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np

# SI constants (CODATA 2018), used only by the reference closure below.
_QE = 1.602176634e-19
_ME = 9.1093837015e-31
_EPS0 = 8.8541878128e-12
_C = 299792458.0

# Number of rows the C++ side expects (meep::GYRO_FIELD_NUM_ROWS).
NUM_ROWS = 5

FieldSpec = Union[None, Number, Callable]


class GridProfile:
    """A field sampled on a regular (rectilinear) grid, interpolated
    trilinearly.

    Args:
        axes: ``(x, y, z)`` 1-D coordinate arrays, strictly increasing,
            lattice units.  An axis may be ``None`` or have a single
            point, in which case the field is invariant along it.
        values: array of shape ``(nx, ny, nz)`` for a scalar field or
            ``(nx, ny, nz, k)`` for a k-vector field (``k = 3`` for B).
            Invariant axes have length 1.
        outside: value returned outside the grid (default 0, i.e. no
            plasma), or ``"nearest"`` to clamp to the grid edge.
    """

    def __init__(
        self,
        axes: Sequence[Optional[np.ndarray]],
        values: np.ndarray,
        outside: Union[float, str] = 0.0,
    ):
        values = np.asarray(values, dtype=float)
        if values.ndim not in (3, 4):
            raise ValueError("GridProfile values must have shape (nx, ny, nz[, k])")
        if len(axes) != 3:
            raise ValueError("GridProfile needs three axes (x, y, z); use None for invariant")
        self.axes = []
        for d, ax in enumerate(axes):
            n = values.shape[d]
            if ax is None:
                if n != 1:
                    raise ValueError(f"axis {d} is None but values have {n} points along it")
                self.axes.append(None)
                continue
            ax = np.asarray(ax, dtype=float).ravel()
            if ax.size != n:
                raise ValueError(f"axis {d} has {ax.size} points, values have {n}")
            if n > 1 and not np.all(np.diff(ax) > 0):
                raise ValueError(f"axis {d} must be strictly increasing")
            self.axes.append(ax if n > 1 else None)
        self.values = values
        if isinstance(outside, str):
            if outside != "nearest":
                raise ValueError("outside must be a number or 'nearest'")
            self.outside = None
        else:
            self.outside = float(outside)

    @property
    def vector_size(self) -> int:
        """0 for a scalar field, else the number of vector components."""
        return 0 if self.values.ndim == 3 else self.values.shape[3]

    def bounds(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """Axis-aligned extent of the grid (infinite along invariant axes)."""
        lo = tuple(-np.inf if a is None else a[0] for a in self.axes)
        hi = tuple(np.inf if a is None else a[-1] for a in self.axes)
        return lo, hi

    def __call__(self, x, y, z) -> np.ndarray:
        coords = (np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        n = coords[0].size
        inside = np.ones(n, dtype=bool)
        idx, wts = [], []
        for ax, u in zip(self.axes, coords):
            if ax is None:
                idx.append(np.zeros(n, dtype=np.intp))
                wts.append(np.zeros(n))
                continue
            if self.outside is not None:
                inside &= (u >= ax[0]) & (u <= ax[-1])
            uc = np.clip(u, ax[0], ax[-1])
            i = np.clip(np.searchsorted(ax, uc, side="right") - 1, 0, ax.size - 2)
            idx.append(i)
            wts.append((uc - ax[i]) / (ax[i + 1] - ax[i]))
        out_shape = (n,) if self.values.ndim == 3 else (n, self.values.shape[3])
        out = np.zeros(out_shape)
        for corner in range(8):
            ofs = [(corner >> d) & 1 for d in range(3)]
            w = np.ones(n)
            ii = []
            for d in range(3):
                if self.axes[d] is None:
                    if ofs[d]:
                        w = w * 0.0
                    ii.append(idx[d])
                    continue
                w = w * (wts[d] if ofs[d] else 1.0 - wts[d])
                ii.append(idx[d] + ofs[d])
            if not np.any(w):
                continue
            v = self.values[ii[0], ii[1], ii[2]]
            out += (w[:, None] * v) if v.ndim == 2 else w * v
        if self.outside is not None and not np.all(inside):
            out[~inside] = self.outside
        return out


PlasmaState = namedtuple(
    "PlasmaState", ["x", "y", "z", "component", "n_e", "B", "T_par", "T_perp", "nu", "extra"]
)
PlasmaState.__doc__ = """Physical state handed to a closure, one entry per Yee point.

Each field is an ndarray (``(n,)``, or ``(n, 3)`` for ``B``) or ``None`` if the
medium does not define it.  ``extra`` is a dict of any additional named fields.
``component`` is the MEEP component (``mp.Ex`` ...) the points belong to."""

PlasmaCoefficients = namedtuple(
    "PlasmaCoefficients", ["sigma", "bias", "gamma_perp", "gamma_par"]
)
PlasmaCoefficients.__doc__ = """Closure output, one entry per Yee point (MEEP units).

``sigma`` (n,), ``bias`` (n, 3), ``gamma_perp`` (n,), ``gamma_par`` (n,).
Scalars broadcast."""


class ColdPlasmaClosure:
    """Reference closure: the cold magnetized electron Drude model.

    eps = 1 - f_p^2 / (f (f + i gamma)) along B and the Appleton-Hartree
    tensor across it, with

        sigma = f_p^2          (the medium uses frequency = 1, Drude)
        bias  = bias_sign * q B / (2 pi m_e)
        gamma_perp = nu / (2 pi),  gamma_par = nu_par / (2 pi)  [nu_par = nu]

    all converted to MEEP units with the length unit ``unit`` [m].  Inputs:
    ``n_e`` [m^-3], ``B`` [T], ``nu`` [1/s]; ``extra["nu_par"]`` [1/s] if the
    damping along B differs.  ``bias_sign = -1`` (the default) is the electron
    charge: with +1 MEEP resonates the wrong circular polarisation.

    Args:
        unit: the MEEP length unit a, in metres (1e-3 for mm).
        bias_sign: sign of the charge (-1 electrons).
        mass: particle mass [kg] (default the electron mass).
    """

    def __init__(self, unit: float, bias_sign: float = -1.0, mass: float = _ME):
        self.unit = float(unit)
        self.bias_sign = float(bias_sign)
        self.mass = float(mass)

    def _to_meep(self, f_hz):
        return f_hz * self.unit / _C

    def __call__(self, s: PlasmaState) -> PlasmaCoefficients:
        if s.n_e is None:
            raise ValueError("ColdPlasmaClosure needs n_e")
        n_e = np.maximum(s.n_e, 0.0)
        fp2 = self._to_meep(np.sqrt(n_e * _QE**2 / (_EPS0 * self.mass)) / (2 * np.pi)) ** 2
        if s.B is None:
            bias = np.zeros((n_e.size, 3))
        else:
            bias = self._to_meep(self.bias_sign * _QE * s.B / self.mass / (2 * np.pi))
        nu = 0.0 if s.nu is None else s.nu
        nu_par = s.extra.get("nu_par", nu)
        return PlasmaCoefficients(
            sigma=fp2,
            bias=bias,
            gamma_perp=self._to_meep(nu / (2 * np.pi)),
            gamma_par=self._to_meep(nu_par / (2 * np.pi)),
        )


class PlasmaMedium:
    """A gyrotropic plasma defined by smooth fields, evaluated per Yee point.

    Args:
        closure: ``closure(state: PlasmaState) -> PlasmaCoefficients``;
            maps the physical fields to MEEP coefficients.  See
            :class:`ColdPlasmaClosure`.
        n_e, B, T_par, T_perp, nu: field specifications (module docstring).
            Units are whatever the closure expects.
        extra: dict of further named field specifications, passed to the
            closure in ``state.extra``.
        bounds: ``((xlo, ylo, zlo), (xhi, yhi, zhi))`` in lattice units.
            Points outside get no plasma and chunks outside are skipped
            without a callback.  Default: the intersection of the bounds of
            any GridProfile fields, else unbounded.
        mask: optional ``mask(x, y, z) -> bool array``; False means no plasma
            (sigma = 0), e.g. outside the bore or beyond a sheath cut.
        density_quadrature: average ``n_e`` over a k^3 sub-grid of each
            point's voxel (1 = point sampling).
        quadrature_mask: optional ``f(x, y, z) -> bool array`` choosing the
            points that get the quadrature (default: all, when k > 1).
        frequency: the susceptibility's omega_0 (MEEP units).  With a Drude
            model only sigma * frequency^2 enters; keep 1 and let the closure
            return sigma = f_p^2.
        drude: Drude (True) or Lorentzian (False) form.
        magnetic: an H-field (magnetic) susceptibility instead of E.
    """

    def __init__(
        self,
        closure: Callable[[PlasmaState], PlasmaCoefficients],
        n_e: FieldSpec = None,
        B: FieldSpec = None,
        T_par: FieldSpec = None,
        T_perp: FieldSpec = None,
        nu: FieldSpec = None,
        extra: Optional[dict] = None,
        bounds=None,
        mask: Optional[Callable] = None,
        density_quadrature: int = 1,
        quadrature_mask: Optional[Callable] = None,
        frequency: float = 1.0,
        drude: bool = True,
        magnetic: bool = False,
    ):
        if not callable(closure):
            raise TypeError("closure must be callable")
        self.closure = closure
        self.fields = dict(n_e=n_e, B=B, T_par=T_par, T_perp=T_perp, nu=nu)
        self.extra = dict(extra or {})
        self.mask = mask
        self.density_quadrature = int(density_quadrature)
        if self.density_quadrature < 1:
            raise ValueError("density_quadrature must be >= 1")
        self.quadrature_mask = quadrature_mask
        self.frequency = float(frequency)
        self.drude = bool(drude)
        self.magnetic = bool(magnetic)
        self.bounds = self._default_bounds() if bounds is None else self._check_bounds(bounds)
        self.resolution = None  # set by the Simulation before evaluation
        self.dimensions = 3

    # -- spec helpers -------------------------------------------------------

    @staticmethod
    def _check_bounds(bounds):
        def as3(b):  # mp.Vector3 or any 3-sequence (Vector3.__array__ takes no dtype)
            return np.array([b.x, b.y, b.z] if hasattr(b, "x") else b, dtype=float).ravel()

        lo, hi = (as3(b) for b in bounds)
        if lo.size != 3 or hi.size != 3 or np.any(hi < lo):
            raise ValueError("bounds must be ((xlo, ylo, zlo), (xhi, yhi, zhi)) with hi >= lo")
        return (tuple(lo), tuple(hi))

    def _default_bounds(self):
        lo = np.full(3, -np.inf)
        hi = np.full(3, np.inf)
        found = False
        for spec in list(self.fields.values()) + list(self.extra.values()):
            if isinstance(spec, GridProfile) and spec.outside == 0.0:
                glo, ghi = spec.bounds()
                lo = np.maximum(lo, glo)
                hi = np.minimum(hi, ghi)
                found = True
        if not found:
            return None
        return (tuple(lo), tuple(hi))

    @staticmethod
    def _evaluate(spec: FieldSpec, x, y, z, vector: bool):
        if spec is None:
            return None
        n = x.size
        if isinstance(spec, Number):
            if vector:
                raise TypeError("a vector field (B) cannot be a single number")
            return np.full(n, float(spec))
        if not callable(spec):
            if vector:
                v = np.asarray(spec, dtype=float).ravel()
                if v.size == 3:
                    return np.broadcast_to(v, (n, 3)).copy()
            raise TypeError(f"unsupported field specification {spec!r}")
        out = spec(x, y, z)
        if vector:
            if isinstance(out, (tuple, list)) and len(out) == 3:
                out = np.stack([np.broadcast_to(np.asarray(o, float), (n,)) for o in out], -1)
            out = np.asarray(out, dtype=float)
            if out.shape != (n, 3):
                raise ValueError(f"vector field returned shape {out.shape}, expected ({n}, 3)")
        else:
            out = np.broadcast_to(np.asarray(out, dtype=float), (n,)).copy()
        return out

    def _density(self, x, y, z):
        spec = self.fields["n_e"]
        n_e = self._evaluate(spec, x, y, z, vector=False)
        k = self.density_quadrature
        if n_e is None or k == 1 or not callable(spec):
            return n_e
        if not self.resolution:
            raise RuntimeError("density_quadrature needs the simulation resolution")
        sel = (
            np.ones(x.size, dtype=bool)
            if self.quadrature_mask is None
            else np.asarray(self.quadrature_mask(x, y, z), dtype=bool)
        )
        if not np.any(sel):
            return n_e
        h = 1.0 / self.resolution
        offs = (np.arange(k) + 0.5) / k - 0.5  # midpoint rule over the voxel
        xs, ys, zs = x[sel], y[sel], z[sel]
        dims = [d for d in range(3) if d < self.dimensions] if self.dimensions != 1 else [2]
        acc = np.zeros(xs.size)
        count = 0
        grids = [offs if d in dims else np.zeros(1) for d in range(3)]
        for ox in grids[0]:
            for oy in grids[1]:
                for oz in grids[2]:
                    acc += self._evaluate(spec, xs + ox * h, ys + oy * h, zs + oz * h, False)
                    count += 1
        n_e = n_e.copy()
        n_e[sel] = acc / count
        return n_e

    # -- evaluation ---------------------------------------------------------

    def coefficients(self, component: int, xyz: np.ndarray):
        """Evaluate the medium at points ``xyz`` (n, 3) of ``component``.

        Returns ``(sigma (n,), rows (5, n))`` in the layout MEEP expects
        (rows: bias x, y, z, gamma_perp, gamma_par).  Also useful on its own,
        to post-process exactly the plasma MEEP meshed.
        """
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        n = xyz.shape[0]
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        sigma = np.zeros(n)
        rows = np.zeros((NUM_ROWS, n))
        keep = np.ones(n, dtype=bool)
        if self.mask is not None:
            keep &= np.asarray(self.mask(x, y, z), dtype=bool)
        if not np.any(keep):
            return sigma, rows
        idx = np.nonzero(keep)[0]
        xk, yk, zk = x[idx], y[idx], z[idx]
        state = PlasmaState(
            x=xk,
            y=yk,
            z=zk,
            component=component,
            n_e=self._density(xk, yk, zk),
            B=self._evaluate(self.fields["B"], xk, yk, zk, vector=True),
            T_par=self._evaluate(self.fields["T_par"], xk, yk, zk, vector=False),
            T_perp=self._evaluate(self.fields["T_perp"], xk, yk, zk, vector=False),
            nu=self._evaluate(self.fields["nu"], xk, yk, zk, vector=False),
            extra={
                name: self._evaluate(spec, xk, yk, zk, vector=False)
                for name, spec in self.extra.items()
            },
        )
        out = self.closure(state)
        if not isinstance(out, PlasmaCoefficients):
            out = PlasmaCoefficients(*out)
        m = idx.size
        s_k = np.broadcast_to(np.asarray(out.sigma, dtype=float), (m,))
        b_k = np.broadcast_to(np.asarray(out.bias, dtype=float), (m, 3))
        sigma[idx] = s_k
        rows[0:3, idx] = b_k.T
        rows[3, idx] = np.broadcast_to(np.asarray(out.gamma_perp, dtype=float), (m,))
        rows[4, idx] = np.broadcast_to(np.asarray(out.gamma_par, dtype=float), (m,))
        if not (np.all(np.isfinite(sigma)) and np.all(np.isfinite(rows))):
            bad = np.nonzero(~(np.isfinite(sigma) & np.all(np.isfinite(rows), 0)))[0][0]
            raise ValueError(f"closure returned a non-finite coefficient at {xyz[bad]}")
        if np.any(rows[3:5, sigma != 0] < 0):
            raise ValueError("closure returned a negative damping rate (the medium would be active)")
        return sigma, rows

    def _callback(self, component, xyz):
        return self.coefficients(component, xyz)

    def add_to_structure(self, structure, resolution: Optional[float] = None, dimensions=3):
        """Add this medium to a ``meep.structure`` (Simulation does this when
        it is given ``plasma_media``)."""
        from . import _add_gyrotropic_field_susceptibility  # SWIG entry point

        if resolution is not None:
            self.resolution = float(resolution)
        self.dimensions = int(dimensions)
        bounds = None
        if self.bounds is not None:
            lo, hi = self.bounds
            # the C++ side wants finite numbers; +-1e300 means unbounded
            bounds = np.clip(np.array([lo, hi], dtype=float), -1e300, 1e300)
        _add_gyrotropic_field_susceptibility(
            structure, self._callback, bounds, self.frequency, self.drude, self.magnetic
        )
