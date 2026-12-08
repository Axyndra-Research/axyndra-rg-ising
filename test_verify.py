"""Self-contained verification test suite for Axyndra RG-Ising (runs on CPU or GPU)."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from rg_ising.adaptive_pt import katzgraber_update_betas
from rg_ising.aeg import AEGSelfGate
from rg_ising.corr_tunnel import corr_tunnel_rg_solve_gpu
from rg_ising.gpu_rg import (
    connected_signature_domains_gpu,
    contract_sparse_graph_gpu,
    exact_fp64_energy_gpu,
    rg_mdr_solve_recursive_gpu,
)
from rg_ising.graph import (
    SparseIsingGraph,
    exact_fp64_energy,
    gen_2d_torus,
    gen_3d_cubic,
    gen_tile_planted_2d,
    gen_tile_planted_3d,
)
from rg_ising.native_cuda import try_load_native_kernels
from rg_ising.rewiring import make_3d_cubic_edges, rewire_degree_preserving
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

    def test_katzgraber_thermodynamic_length_update(self) -> None:
        m = 32
        betas = np.geomspace(0.05, 5.0, m).astype(np.float32)
        mean_e = 1000.0 * np.tanh(betas.astype(np.float64))
        zeros = np.zeros(m, dtype=np.int64)
        new_b = katzgraber_update_betas(
            betas, np.full(m - 1, 50, dtype=np.int64), np.full(m - 1, 100, dtype=np.int64),
            zeros, zeros, mean_energies=mean_e
        )
        self.assertAlmostEqual(float(new_b[0]), float(betas[0]), places=6)
        self.assertAlmostEqual(float(new_b[-1]), float(betas[-1]), places=6)
        self.assertTrue(np.all(np.diff(new_b) > 0.0))

    def test_gpu_4lrg_exact_equivalence_and_fp64(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for GPU 4L-RG kernel verification")
        device = torch.device("cuda:0")
        k = try_load_native_kernels(device)
        if k is None:
            self.skipTest("NVRTC unavailable for native CUDA kernel test")
        g = gen_3d_cubic(8, seed=77)
        rng = np.random.default_rng(77)
        elites = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(4, g.n))
        dom_c, m_c, _ = connected_signature_domains(elites, g, target_max_domains=2048)
        dom_g_t, m_g, _ = connected_signature_domains_gpu(k, torch.tensor(elites, device=device), g, target_max_domains=2048)
        self.assertEqual(m_g, m_c)
        dom_g = dom_g_t.cpu().numpy()
        # Verify bijective equivalence of connected-component partitions
        pairs = set(zip(dom_c.tolist(), dom_g.tolist()))
        self.assertEqual(len(pairs), m_c)
        # Verify exact FP64 Hamiltonian identity under GPU contraction
        s0_gpu = torch.tensor(elites[0], device=device)
        mg, intra = contract_sparse_graph_gpu(s0_gpu, dom_g_t, m_g, g)
        self.assertAlmostEqual(exact_fp64_energy_gpu(s0_gpu, g), intra + exact_fp64_energy(np.ones(m_g, dtype=np.float32), mg), places=4)

    def test_v020_rewiring_and_aeg_self_gate(self) -> None:
        n, u, v, w = make_3d_cubic_edges(6, seed=42)
        g_rw, stats = rewire_degree_preserving(n, u, v, w, p_rewire=0.30, seed=1042)
        deg_orig = np.bincount(np.concatenate([u, v]), minlength=n)
        deg_rw = np.diff(g_rw.indptr)
        np.testing.assert_array_equal(deg_orig, deg_rw)
        np.testing.assert_allclose(np.sort(w), np.sort(g_rw.edges_w), atol=1e-6)
        self.assertGreater(stats["lattice_edge_retention"], 0.5)

        gate = AEGSelfGate(enabled=True)
        self.assertIsNotNone(gate.check_structural_abort(50, 1000, 0.80, 0.50, depth=0, has_field=False))
        self.assertIsNone(gate.check_structural_abort(50, 1000, 0.80, 0.50, depth=0, has_field=True))

    def test_v020_rg_v2_and_corrtunnel_gpu_monotonicity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required")
        device = torch.device("cuda:0")
        k = try_load_native_kernels(device)
        if k is None:
            self.skipTest("NVRTC unavailable")
        g = gen_3d_cubic(6, seed=88)
        rng = np.random.default_rng(88)
        elites = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(7, g.n))
        base = exact_fp64_energy(elites[0], g)

        s_v2, sc_v2, _ = rg_mdr_solve_recursive_gpu(
            k, elites[:5], g, device, seed=10, rigid_theta=0.25, anti_percolation=True, use_macro_pt=True
        )
        self.assertGreaterEqual(sc_v2, base - 1e-6)
        self.assertAlmostEqual(sc_v2, exact_fp64_energy(s_v2, g), places=4)

        s_ct, sc_ct, _ = corr_tunnel_rg_solve_gpu(
            k, elites, g, device, seed=11, use_hub_bridges=True, use_frust_tunnel=True
        )
        self.assertGreaterEqual(sc_ct, base - 1e-6)
        self.assertAlmostEqual(sc_ct, exact_fp64_energy(s_ct, g), places=4)


if __name__ == "__main__":
    unittest.main()
