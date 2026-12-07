"""Self-contained verification test suite for Axyndra RG-Ising (runs on CPU or GPU)."""

from __future__ import annotations

import unittest
import numpy as np

from rg_ising.graph import (
    SparseIsingGraph,
    exact_fp64_energy,
    gen_2d_torus,
    gen_tile_planted_2d,
    gen_tile_planted_3d,
)
from rg_ising.solvers import connected_signature_domains, contract_sparse_graph


def _is_connected(nodes: np.ndarray, g: SparseIsingGraph) -> bool:
    if len(nodes) <= 1:
        return True
    nset = set(int(x) for x in nodes)
    vis = {int(nodes[0])}
    stack = [int(nodes[0])]
    while stack:
        u = stack.pop()
        for p in range(g.indptr[u], g.indptr[u + 1]):
            v = int(g.indices[p])
            if v in nset and v not in vis:
                vis.add(v)
                stack.append(v)
    return len(vis) == len(nset)


class TestAxyndraRGIsing(unittest.TestCase):
    def test_exact_sparse_contraction_monotonicity(self) -> None:
        g = gen_2d_torus(8, seed=7)
        rng = np.random.default_rng(7)
        s0 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=g.n)
        dom = rng.integers(0, 9, size=g.n, dtype=np.int64)
        mg, intra = contract_sparse_graph(s0, dom, 9, g)
        base = exact_fp64_energy(s0, g)
        ones = intra + exact_fp64_energy(np.ones(9, dtype=np.float32), mg)
        self.assertAlmostEqual(base, ones, places=5)
        for _ in range(10):
            tau = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=9)
            self.assertAlmostEqual(exact_fp64_energy(s0 * tau[dom], g), intra + exact_fp64_energy(tau, mg), places=5)

    def test_adaptive_connected_domains_always_connected(self) -> None:
        g = gen_2d_torus(12, seed=11)
        rng = np.random.default_rng(11)
        elites = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(5, g.n))
        dom, m, _ = connected_signature_domains(elites, g, target_max_domains=16)
        self.assertLessEqual(m, 16)
        for d in range(m):
            self.assertTrue(_is_connected(np.flatnonzero(dom == d), g))

    def test_2d_tile_planted_exhaustive_optimality(self) -> None:
        g, e_opt, s_star = gen_tile_planted_2d(4, seed=99, p_c2=0.65)
        self.assertAlmostEqual(exact_fp64_energy(s_star, g), e_opt, places=9)
        ints = np.arange(1 << 16, dtype=np.int32)
        spins = 2.0 * (((ints[:, None] >> np.arange(16, dtype=np.int32)[None, :]) & 1).astype(np.float64)) - 1.0
        energies = (spins[:, g.edges_u] * spins[:, g.edges_v]) @ g.edges_w.astype(np.float64)
        self.assertAlmostEqual(float(energies.max()), e_opt, places=9)

    def test_3d_tile_planted_edge_disjoint_certification(self) -> None:
        g, e_opt, s_star = gen_tile_planted_3d(6, seed=123)
        self.assertEqual(len(g.edges_u), 3 * g.n)
        self.assertAlmostEqual(exact_fp64_energy(s_star, g), e_opt, places=9)


if __name__ == "__main__":
    unittest.main()
