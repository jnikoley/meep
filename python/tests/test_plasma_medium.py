"""Tests for PlasmaMedium / gyrotropic_field_susceptibility (per-point gyrotropic
coefficients).

1. A uniform PlasmaMedium with gamma_par == gamma_perp steps exactly like a
   GyrotropicDrudeSusceptibility filling the same region (same update, same
   internal data): fields agree to rounding.
2. A piecewise-constant PlasmaMedium reproduces the same plasma built from
   geometric objects (two half-cells with different bias and damping).
3. Faraday rotation through a uniform PlasmaMedium matches the analytic rate.
4. Anisotropic damping: with the bias on x, E along B is damped at gamma_par
   and E across B at gamma_perp (the slab test of MEEP_Electric_Fields'
   tests/aniso_damping_test.py, which needed three susceptibilities).
5. A structure dump/load round trip restores the coefficient rows.
6. The numpy layer (GridProfile, closures, masks) on its own.
"""

import os
import shutil
import unittest

import numpy as np

import meep as mp


def raw_closure(sigma, bias, gamma_perp, gamma_par=None):
    """A closure that returns fixed MEEP-unit coefficients (or callables of x, y, z)."""

    def ev(v, s):
        return v(s.x, s.y, s.z) if callable(v) else v

    def closure(s):
        gp = ev(gamma_perp, s)
        return mp.PlasmaCoefficients(
            sigma=ev(sigma, s),
            bias=ev(bias, s),
            gamma_perp=gp,
            gamma_par=gp if gamma_par is None else ev(gamma_par, s),
        )

    return closure


class TestPlasmaMediumEquivalence(unittest.TestCase):
    fp, fsrc = 0.6, 0.8
    res = 10

    def _sim(self, geometry=(), plasma_media=None, cell=mp.Vector3(1, 1, 2)):
        sources = [
            mp.Source(
                mp.GaussianSource(self.fsrc, fwidth=0.4),
                component=mp.Ex,
                center=mp.Vector3(0.1, -0.05, -0.4),
            ),
            mp.Source(
                mp.GaussianSource(self.fsrc, fwidth=0.4),
                component=mp.Ez,
                center=mp.Vector3(-0.2, 0.15, 0.3),
            ),
        ]
        return mp.Simulation(
            cell_size=cell,
            resolution=self.res,
            geometry=list(geometry),
            plasma_media=plasma_media,
            sources=sources,
            k_point=mp.Vector3(),
            Courant=0.5,
        )

    def _fields(self, sim, t=15):
        sim.run(until=t)
        return [sim.get_array(component=c) for c in (mp.Ex, mp.Ey, mp.Ez)]

    def assert_fields_close(self, f1, f2, rtol):
        for a, b in zip(f1, f2):
            scale = max(np.abs(b).max(), 1e-30)
            self.assertLess(np.abs(a - b).max() / scale, rtol)

    def test_uniform_matches_gyrotropic(self):
        b = mp.Vector3(0.3, -0.2, 0.7)
        gamma = 0.05
        ref = self._sim(
            geometry=[
                mp.Block(
                    center=mp.Vector3(),
                    size=mp.Vector3(mp.inf, mp.inf, mp.inf),
                    material=mp.Medium(
                        E_susceptibilities=[
                            mp.GyrotropicDrudeSusceptibility(
                                frequency=self.fp, gamma=gamma, sigma=1, bias=b
                            )
                        ]
                    ),
                )
            ]
        )
        med = mp.PlasmaMedium(
            closure=raw_closure(1.0, np.array([b.x, b.y, b.z]), gamma),
            n_e=1.0,
            frequency=self.fp,
        )
        new = self._sim(plasma_media=[med])
        # same discretization, different arithmetic order: rounding only
        self.assert_fields_close(self._fields(new), self._fields(ref), 1e-9)

    def test_piecewise_matches_geometry(self):
        # interface at z = 0.0125: between Yee points (multiples of 1/(2*res))
        z0 = 0.0125
        b_lo, b_hi = np.array([0.0, 0.0, 0.9]), np.array([0.4, 0.0, 0.6])
        g_lo, g_hi = 0.02, 0.08

        def half(zc, zs, b, g):
            return mp.Block(
                center=mp.Vector3(0, 0, zc),
                size=mp.Vector3(mp.inf, mp.inf, zs),
                material=mp.Medium(
                    E_susceptibilities=[
                        mp.GyrotropicDrudeSusceptibility(
                            frequency=self.fp, gamma=g, sigma=1, bias=mp.Vector3(*b)
                        )
                    ]
                ),
            )

        # the cell spans z in [-1, 1]; periodic, so each half is one slab
        geo = [half((z0 - 1) / 2, 1 + z0, b_lo, g_lo), half((z0 + 1) / 2, 1 - z0, b_hi, g_hi)]
        ref = self._sim(geometry=geo)
        hi = lambda x, y, z: z > z0  # noqa: E731
        med = mp.PlasmaMedium(
            closure=raw_closure(
                1.0,
                lambda x, y, z: np.where(hi(x, y, z)[:, None], b_hi, b_lo),
                lambda x, y, z: np.where(hi(x, y, z), g_hi, g_lo),
            ),
            n_e=1.0,
            frequency=self.fp,
        )
        new = self._sim(plasma_media=[med])
        self.assert_fields_close(self._fields(new), self._fields(ref), 1e-9)

    def test_dump_load_roundtrip(self):
        b = np.array([0.2, 0.5, 0.4])
        med = mp.PlasmaMedium(
            closure=raw_closure(
                lambda x, y, z: 1 + 0.5 * np.cos(np.pi * z),
                b,
                0.03,
                gamma_par=0.004,
            ),
            n_e=1.0,
            frequency=self.fp,
            bounds=((-1, -1, -0.6), (1, 1, 0.6)),
        )
        ref = self._sim(plasma_media=[med])
        ref.init_sim()
        # a path every MPI rank sees (a TemporaryDirectory differs per rank)
        d = os.path.join(os.getcwd(), "_plasma_medium_dump")
        os.makedirs(d, exist_ok=True)
        fname = os.path.join(d, "structure.h5")
        ref.dump_structure(fname)
        f_ref = self._fields(ref)
        loaded = self._sim(plasma_media=[med])
        loaded.load_structure_file = fname
        f_new = self._fields(loaded)
        mp.all_wait()
        if mp.am_master():
            shutil.rmtree(d, ignore_errors=True)
        self.assert_fields_close(f_new, f_ref, 1e-12)


    def test_dump_load_mixed_partial(self):
        # A geometry Lorentzian slab plus a plasma bounded to the other end of
        # the cell, split into 4 chunks: the plasma (head of each chiP list)
        # has no sigma on some chunks where the geometry has.  The structure
        # dump used to look only at the list head there.
        geo = [
            mp.Block(
                center=mp.Vector3(0, 0, -0.6),
                size=mp.Vector3(mp.inf, mp.inf, 0.6),
                material=mp.Medium(
                    epsilon=1.5,
                    E_susceptibilities=[
                        mp.LorentzianSusceptibility(frequency=1.1, gamma=0.05, sigma=0.5)
                    ],
                ),
            )
        ]
        med = mp.PlasmaMedium(
            closure=raw_closure(0.8, np.array([0.1, 0.3, 0.6]), 0.04, gamma_par=0.01),
            n_e=1.0,
            frequency=self.fp,
            bounds=((-1, -1, 0.4), (1, 1, 0.9)),
        )

        def sim():
            s = self._sim(geometry=geo, plasma_media=[med])
            s.num_chunks = 4
            return s

        d = os.path.join(os.getcwd(), "_plasma_medium_dump_mixed")
        os.makedirs(d, exist_ok=True)
        fname = os.path.join(d, "structure.h5")
        ref = sim()
        ref.init_sim()
        ref.dump_structure(fname)
        f_ref = self._fields(ref)
        loaded = sim()
        loaded.load_structure_file = fname
        f_new = self._fields(loaded)
        mp.all_wait()
        if mp.am_master():
            shutil.rmtree(d, ignore_errors=True)
        self.assert_fields_close(f_new, f_ref, 1e-12)


class TestPlasmaMediumPhysics(unittest.TestCase):
    def test_faraday_rotation_drude(self):
        # test_faraday_rotation.py's Drude case, with the medium given per point
        epsn, f0, gamma, sn, b0 = 1.5, 1.0, 1e-3, 0.1, 0.15
        L, zsrc, zout, freq, tmax, res = 12.0, -4.5, 4.0, 0.8, 100.0, 24
        med = mp.PlasmaMedium(
            closure=raw_closure(sn, np.array([0, 0, b0]), gamma), n_e=1.0, frequency=f0
        )
        sim = mp.Simulation(
            cell_size=mp.Vector3(0, 0, L),
            boundary_layers=[mp.PML(thickness=1.0, direction=mp.Z)],
            sources=[
                mp.Source(
                    mp.ContinuousSource(frequency=freq),
                    component=mp.Ex,
                    center=mp.Vector3(0, 0, zsrc),
                )
            ],
            default_material=mp.Medium(epsilon=epsn),
            plasma_media=[med],
            resolution=res,
        )
        rec_x, rec_y = [], []

        def record(s):
            rec_x.append(s.get_field_point(mp.Ex, mp.Vector3(0, 0, zout)))
            rec_y.append(s.get_field_point(mp.Ey, mp.Vector3(0, 0, zout)))

        sim.run(mp.after_time(0.5 * tmax, mp.at_every(1e-6, record)), until=tmax)
        result = np.degrees(
            np.arctan2(np.amax(abs(np.fft.fft(rec_y))), np.amax(abs(np.fft.fft(rec_x))))
        )
        dfsq = -1j * freq * gamma - freq**2
        eperp = epsn + sn * f0**2 * dfsq / (dfsq**2 - (freq * b0) ** 2)
        eta = sn * f0**2 * freq * b0 / (dfsq**2 - (freq * b0) ** 2)
        k = 2 * np.pi * freq * np.sqrt(0.5 * (eperp - np.sqrt(eperp**2 - eta**2)))
        expected = np.degrees(
            np.arctan2(
                np.abs(np.sin(k * (zout - zsrc)).real), np.abs(np.cos(k * (zout - zsrc)).real)
            )
        )
        np.testing.assert_allclose(expected, result, atol=1.5)

    def test_anisotropic_damping(self):
        f0, fp, fc = 1.0, 0.7, 0.9
        nu_perp, nu_par = 0.05, 0.001
        L, slab, res = 14.0, 3.0, 20
        cell = mp.Vector3(2 / res, 2 / res, L)

        def absorbed(geometry, plasma, pol):
            def build(geo, pm):
                src = [
                    mp.Source(
                        mp.GaussianSource(f0, fwidth=0.3),
                        component=c,
                        amplitude=a,
                        center=mp.Vector3(0, 0, -L / 2 + 2.5),
                        size=mp.Vector3(cell.x, cell.y, 0),
                    )
                    for c, a in ((mp.Ex, pol[0]), (mp.Ey, pol[1]))
                    if a != 0
                ]
                sim = mp.Simulation(
                    cell_size=cell,
                    resolution=res,
                    geometry=geo,
                    plasma_media=pm,
                    boundary_layers=[mp.PML(2.0, direction=mp.Z)],
                    sources=src,
                    k_point=mp.Vector3(),
                    Courant=0.5,
                )
                fr = lambda z: mp.FluxRegion(  # noqa: E731
                    center=mp.Vector3(0, 0, z), size=mp.Vector3(cell.x, cell.y, 0)
                )
                return sim, sim.add_flux(f0, 0, 1, fr(-L / 2 + 3.2)), sim.add_flux(
                    f0, 0, 1, fr(L / 2 - 2.5)
                )

            comp = mp.Ex if pol[0] != 0 else mp.Ey
            stop = lambda: mp.stop_when_fields_decayed(  # noqa: E731
                20, comp, mp.Vector3(0, 0, L / 2 - 2.5), 1e-7
            )
            s0, r0, t0 = build([], None)
            s0.run(until_after_sources=stop())
            inc, rdata = mp.get_fluxes(t0)[0], s0.get_flux_data(r0)
            s, r, t = build(geometry, plasma)
            # init first: on this fork, loading DFT data into an uninitialized
            # Simulation segfaults (in _load_dft_data); stock MEEP allows it
            s.init_sim()
            s.load_minus_flux_data(r, rdata)
            s.run(until_after_sources=stop())
            return 1 + mp.get_fluxes(r)[0] / inc - mp.get_fluxes(t)[0] / inc

        def gyro_slab(nu):
            return [
                mp.Block(
                    center=mp.Vector3(),
                    size=mp.Vector3(mp.inf, mp.inf, slab),
                    material=mp.Medium(
                        E_susceptibilities=[
                            mp.GyrotropicDrudeSusceptibility(
                                frequency=fp, gamma=nu, sigma=1, bias=mp.Vector3(fc, 0, 0)
                            )
                        ]
                    ),
                )
            ]

        A_par = absorbed(gyro_slab(nu_par), None, (1, 0))
        A_perp = absorbed(gyro_slab(nu_perp), None, (0, 1))
        # inclusive, like a Block: the faces z = +-1.5 lie on Ex/Ey grid planes
        inslab = lambda x, y, z: np.abs(z) <= slab / 2 + 1e-9  # noqa: E731
        med = mp.PlasmaMedium(
            closure=raw_closure(1.0, np.array([fc, 0, 0]), nu_perp, gamma_par=nu_par),
            n_e=1.0,
            mask=inslab,
            frequency=fp,
        )
        self.assertAlmostEqual(absorbed([], [med], (1, 0)), A_par, delta=2e-4)
        self.assertAlmostEqual(absorbed([], [med], (0, 1)), A_perp, delta=2e-4)


class TestPlasmaMediumNumpy(unittest.TestCase):
    def test_grid_profile_trilinear(self):
        rng = np.random.default_rng(0)
        x = np.sort(rng.uniform(-5, 5, 9))
        y = np.linspace(-3, 3, 7)
        z = np.sort(rng.uniform(0, 10, 11))
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        lin = lambda a, b, c: 2 + 0.5 * a - 1.5 * b + 0.25 * c  # noqa: E731
        g = mp.GridProfile((x, y, z), lin(X, Y, Z))
        P = np.column_stack(
            [rng.uniform(x[0], x[-1], 500), rng.uniform(-3, 3, 500), rng.uniform(z[0], z[-1], 500)]
        )
        np.testing.assert_allclose(g(*P.T), lin(*P.T))
        self.assertEqual(g(np.array([100.0]), np.array([0.0]), np.array([5.0]))[0], 0.0)

    def test_cold_closure_units(self):
        unit, qe, me, eps0, c = 1e-3, 1.602176634e-19, 9.1093837015e-31, 8.8541878128e-12, 299792458.0
        n0, B0, nu = 5.3e17, 0.0875, 5.1e8
        med = mp.PlasmaMedium(
            closure=mp.ColdPlasmaClosure(unit=unit), n_e=n0, B=(0, 0, B0), nu=nu
        )
        s, rows = med.coefficients(mp.Ex, np.zeros((3, 3)))
        fp = np.sqrt(n0 * qe**2 / (eps0 * me)) / (2 * np.pi) * unit / c
        np.testing.assert_allclose(s, fp**2)
        np.testing.assert_allclose(rows[2], -qe * B0 / me / (2 * np.pi) * unit / c)
        np.testing.assert_allclose(rows[3], nu / (2 * np.pi) * unit / c)
        np.testing.assert_allclose(rows[4], rows[3])

    def test_negative_damping_rejected(self):
        med = mp.PlasmaMedium(closure=raw_closure(1.0, np.zeros(3), -0.1), n_e=1.0)
        with self.assertRaises(ValueError):
            med.coefficients(mp.Ex, np.zeros((2, 3)))


_nvidia_state = {}


def _nvidia_available():
    """True if a single-rank NVIDIA backend runs here (probed once)."""
    if "ok" not in _nvidia_state:
        ok = False
        if mp.count_processors() == 1:
            try:
                # the NVIDIA backend needs a communicator context; from Python
                # nothing else installs one
                mp.divide_parallel_processes(1)
                sim = mp.Simulation(
                    cell_size=mp.Vector3(2, 2, 2),
                    resolution=8,
                    sources=[
                        mp.Source(mp.GaussianSource(0.8, fwidth=0.4), mp.Ex, mp.Vector3())
                    ],
                    backend="nvidia",
                    accelerator_strict=False,
                )
                sim.run(until=0.5)
                ok = sim.get_execution_runtime_report().get("resolved_backend") == "nvidia"
                sim.reset_meep()
            except Exception:  # no device, no CUDA build, ...
                ok = False
        _nvidia_state["ok"] = ok
    return _nvidia_state["ok"]


class TestPlasmaMediumNvidia(unittest.TestCase):
    """The native NVIDIA kind (SusceptibilityKind::gyrotropic_field): the GPU
    steps the plasma itself, with no host fallback, and agrees with the CPU."""

    @classmethod
    def setUpClass(cls):
        if not _nvidia_available():
            raise unittest.SkipTest("no single-rank NVIDIA backend")

    @staticmethod
    def _closure(s):
        x, y, z = s.x, s.y, s.z
        # oblique bias varying in space, with a b = 0 band (x > 0.35); damping
        # tensor with gamma_par != gamma_perp, both varying
        on = (x < 0.35).astype(float)
        bias = np.stack(
            [
                on * (0.3 + 0.2 * np.sin(2 * x)),
                on * (-0.2 + 0.1 * y),
                on * (0.7 + 0.3 * np.cos(z)),
            ],
            axis=-1,
        )
        return mp.PlasmaCoefficients(
            sigma=1.0 + 0.5 * np.exp(-(x * x + y * y)),
            bias=bias,
            gamma_perp=0.02 + 0.01 * (z + 2) ** 2,
            gamma_par=0.15 + 0.05 * x * x,
        )

    def _sim(
        self, backend, plasma_media=(), geometry=(), precision="native", num_chunks=0, pml=True
    ):
        sources = [
            mp.Source(
                mp.GaussianSource(0.8, fwidth=0.4),
                component=mp.Ex,
                center=mp.Vector3(0.1, -0.05, -0.4),
            ),
            mp.Source(
                mp.GaussianSource(0.8, fwidth=0.4),
                component=mp.Ez,
                center=mp.Vector3(-0.2, 0.15, 0.3),
            ),
        ]
        return mp.Simulation(
            cell_size=mp.Vector3(2.5, 2.5, 3.0),
            resolution=10,
            boundary_layers=[mp.PML(0.4)] if pml else [],
            k_point=False if pml else mp.Vector3(),
            geometry=list(geometry),
            plasma_media=list(plasma_media),
            sources=sources,
            num_chunks=num_chunks,
            backend=backend,
            precision=precision,
            accelerator_strict=False,  # PlasmaMedium uses the host-reference material route
        )

    def _fields(self, sim, t=12):
        sim.run(until=t)
        out = [sim.get_array(component=c) for c in (mp.Ex, mp.Ey, mp.Ez, mp.Hy)]
        if sim.backend == "nvidia":
            rep = sim.get_execution_runtime_report()
            self.assertEqual(rep["resolved_backend"], "nvidia")
            # stepped on the device: no host-custom fallback, no per-step transfers
            self.assertEqual(rep["host_fallback_count"], 0)
            self.assertEqual(rep["device_to_host_bytes"], 0)
        sim.reset_meep()
        return out

    def assert_fields_close(self, f1, f2, rtol):
        for a, b in zip(f1, f2):
            scale = max(np.abs(b).max(), 1e-30)
            self.assertLess(np.abs(a - b).max() / scale, rtol)

    def _medium(self, **kw):
        return mp.PlasmaMedium(closure=self._closure, n_e=1.0, frequency=0.6, **kw)

    def test_drude_bounded_matches_cpu(self):
        # bounded and masked: most of the 27 chunks have no plasma (empty descriptors)
        kw = dict(
            bounds=((-0.7, -0.6, -0.9), (0.6, 0.7, 0.8)),
            mask=lambda x, y, z: (np.abs(x) < 0.6) & (np.abs(y) < 0.6) & (np.abs(z) < 0.8),
        )
        cpu = self._fields(self._sim("cpu", [self._medium(**kw)], num_chunks=27))
        gpu = self._fields(self._sim("nvidia", [self._medium(**kw)], num_chunks=27))
        self.assert_fields_close(gpu, cpu, 1e-12)

    def test_lorentzian_matches_cpu(self):
        cpu = self._fields(self._sim("cpu", [self._medium(drude=False)]))
        gpu = self._fields(self._sim("nvidia", [self._medium(drude=False)]))
        self.assert_fields_close(gpu, cpu, 1e-12)

    def test_mixed_precision(self):
        cpu = self._fields(self._sim("cpu", [self._medium()]))
        gpu = self._fields(self._sim("nvidia", [self._medium()], precision="mixed"))
        self.assert_fields_close(gpu, cpu, 2e-5)  # measured 2.4e-6 (f32 storage)

    def test_checkpoint_roundtrip(self):
        # the coefficient rows travel with P as published polarization rows.
        # Periodic cell: loading a field checkpoint with PML fails on every
        # backend in this fork ("... not a supported canonical full-grid
        # realnum field/material row: pml_sig"), plasma or not.
        import tempfile

        dirname = tempfile.mkdtemp(prefix="plasma_ckpt_")
        try:
            a = self._sim("nvidia", [self._medium()], pml=False)
            a.run(until=4)
            a.dump(dirname, dump_structure=False, dump_fields=True)
            ref = self._fields(a, t=4)
            b = self._sim("nvidia", [self._medium()], pml=False)
            b.load(dirname, load_structure=False, load_fields=True)
            self.assert_fields_close(self._fields(b, t=4), ref, 1e-12)
        finally:
            shutil.rmtree(dirname, ignore_errors=True)

    def test_uniform_matches_gpu_gyrotropic(self):
        # gamma_par == gamma_perp, uniform: the stock gyrotropic kind on the GPU
        b, gamma = mp.Vector3(0.3, -0.2, 0.7), 0.05
        ref = self._fields(
            self._sim(
                "nvidia",
                geometry=[
                    mp.Block(
                        center=mp.Vector3(),
                        size=mp.Vector3(mp.inf, mp.inf, mp.inf),
                        material=mp.Medium(
                            E_susceptibilities=[
                                mp.GyrotropicDrudeSusceptibility(
                                    frequency=0.6, gamma=gamma, sigma=1, bias=b
                                )
                            ]
                        ),
                    )
                ],
            )
        )
        med = mp.PlasmaMedium(
            closure=raw_closure(1.0, np.array([b.x, b.y, b.z]), gamma), n_e=1.0, frequency=0.6
        )
        new = self._fields(self._sim("nvidia", [med]))
        self.assert_fields_close(new, ref, 1e-9)


if __name__ == "__main__":
    unittest.main()
