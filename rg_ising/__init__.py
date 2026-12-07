"""Axyndra RG-Ising: Multi-Level Recursive Real-Space Domain Renormalization (4L-RG)
for GPU Parallel Tempering + ICM and Discrete Simulated Bifurcation."""

from rg_ising.graph import (
    SparseIsingGraph,
    exact_fp64_energy,
    gen_2d_torus,
    gen_3d_cubic,
    gen_chimera,
    gen_tile_planted_2d,
    gen_tile_planted_3d,
    load_gset_graph,
)
from rg_ising.solvers import (
    run_dsb_arm,
    run_pt_icm,
    run_pt_icm_4lrg,
)

__all__ = [
    "SparseIsingGraph",
    "exact_fp64_energy",
    "gen_2d_torus",
    "gen_3d_cubic",
    "gen_chimera",
    "gen_tile_planted_2d",
    "gen_tile_planted_3d",
    "load_gset_graph",
    "run_dsb_arm",
    "run_pt_icm",
    "run_pt_icm_4lrg",
]
