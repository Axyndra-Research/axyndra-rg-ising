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
from rg_ising.adaptive_pt import (
    katzgraber_update_betas,
    run_adaptive_pt_icm,
)
from rg_ising.gpu_rg import (
    connected_signature_domains_gpu,
    contract_sparse_graph_gpu,
    exact_fp64_energy_gpu,
    make_gpu_rg_solver,
    rg_mdr_solve_recursive_gpu,
    run_dsb_gpu_4lrg,
)
from rg_ising.solvers import (
    run_dsb_arm,
    run_pt_icm,
    run_pt_icm_4lrg,
)

__all__ = [
    "SparseIsingGraph",
    "exact_fp64_energy",
    "exact_fp64_energy_gpu",
    "gen_2d_torus",
    "gen_3d_cubic",
    "gen_chimera",
    "gen_tile_planted_2d",
    "gen_tile_planted_3d",
    "load_gset_graph",
    "katzgraber_update_betas",
    "run_adaptive_pt_icm",
    "connected_signature_domains_gpu",
    "contract_sparse_graph_gpu",
    "rg_mdr_solve_recursive_gpu",
    "make_gpu_rg_solver",
    "run_dsb_gpu_4lrg",
    "run_dsb_arm",
    "run_pt_icm",
    "run_pt_icm_4lrg",
]
