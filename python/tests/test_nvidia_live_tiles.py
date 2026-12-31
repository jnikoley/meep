"""The NVIDIA backend skips 32-point tiles that cannot change (deep metal, empty
polarization). Results must not depend on it: compare MEEP_NVIDIA_LIVE_TILES=0 and 1."""

import os
import unittest

import numpy as np

import meep as mp

COMPONENTS = (mp.Ex, mp.Ey, mp.Ez, mp.Hx, mp.Hy, mp.Hz)


@unittest.skipUnless(
    mp.count_processors() == 1, "compares single-rank runs"
)
class TestNvidiaLiveTiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mp.divide_parallel_processes(1)

    def fields(self, tiles, geometry, sources, change=None, **kwargs):
        os.environ["MEEP_NVIDIA_LIVE_TILES"] = tiles
        try:
            sim = mp.Simulation(
                cell_size=mp.Vector3(6, 6, 6),
                resolution=10,
                geometry=geometry,
                sources=sources,
                backend="nvidia",
                precision="mixed",
                accelerator_strict=False,
                **kwargs
            )
            sim.run(until=10)
            if change:
                sim.change_sources(change)
                sim.run(until=10)
            return [
                np.array(sim.get_array(c, center=mp.Vector3(), size=sim.cell_size))
                for c in COMPONENTS
            ]
        finally:
            del os.environ["MEEP_NVIDIA_LIVE_TILES"]

    def check(self, *args, **kwargs):
        full = self.fields("0", *args, **kwargs)
        tiles = self.fields("1", *args, **kwargs)
        scale = max(np.abs(a).max() for a in full)
        self.assertGreater(scale, 0)
        for a, b in zip(full, tiles):
            self.assertLessEqual(np.abs(a - b).max(), 1e-14 * scale)

    @staticmethod
    def source(component, x, z=0.1):
        return mp.Source(
            mp.GaussianSource(0.3, fwidth=0.2),
            component=component,
            center=mp.Vector3(x, 0.2, z),
        )

    metal = mp.Block(
        mp.Vector3(2.4, mp.inf, mp.inf), center=mp.Vector3(2), material=mp.metal
    )

    def test_metal_pml(self):
        self.check([self.metal], [self.source(mp.Ez, -0.5)],
                   boundary_layers=[mp.PML(1, direction=mp.Z)])

    def test_metal_periodic(self):
        self.check([mp.Block(mp.Vector3(4.4, 4.4, mp.inf),
                             center=mp.Vector3(2.9, 2.9), material=mp.metal)],
                   [self.source(mp.Ez, -1)], k_point=mp.Vector3(0.13, 0.07, 0.21))

    def test_sources_inside_metal(self):
        inside = [self.source(mp.Hy, 2, 0.5), self.source(mp.Ez, 2), self.source(mp.Ex, -1)]
        self.check([self.metal], inside)
        self.check([self.metal], [self.source(mp.Ez, -1)], change=inside)

    def test_dispersive_and_metal(self):
        medium = mp.Medium(epsilon=2, E_susceptibilities=[
            mp.LorentzianSusceptibility(0.4, 0.05, sigma_diag=mp.Vector3(1, 2, 3),
                                        sigma_offdiag=mp.Vector3(0.2, 0.1, 0)),
            mp.DrudeSusceptibility(0.3, 0.1, sigma=0.5)])
        self.check([self.metal, mp.Block(mp.Vector3(1.5, 2, 2), material=medium)],
                   [self.source(mp.Ez, -0.5)])


if __name__ == "__main__":
    unittest.main()
