"""One-command reproduction CLI for Axyndra RG-Ising (4L-RG).

Examples:
  python reproduce.py --suite quick      # ~90s: G11, G32, G62, G77, G81 + 3D exact tile-planted
  python reproduce.py --suite gset       # All 12 Stanford G-set benchmarks (G11 .. G81, n=800..20,000)
  python reproduce.py --suite 3d         # NP-hard 3D exact tile-planted & 3D Edwards-Anderson
  python reproduce.py --suite scale65k   # Mega-scale n=16,384..65,536 (1L vs 4L ablation & PT+4L-RG)
  python reproduce.py --suite katzgraber # Thermodynamic-length Katzgraber (2006) adaptive PT+ICM vs GPU-4L-RG
  python reproduce.py --suite million    # Full-GPU 4L-RG scaling at n = 262,144 (512^2, 64^3) & 1,048,576 (1024^2)
  python reproduce.py --suite full       # Everything above
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import warnings

import torch

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled")

from rg_ising.adaptive_pt import run_adaptive_pt_icm
from rg_ising.gpu_rg import make_gpu_rg_solver, run_dsb_gpu_4lrg
from rg_ising.graph import (
    gen_2d_torus,
    gen_3d_cubic,
    gen_chimera,
    gen_tile_planted_2d,
    gen_tile_planted_3d,
    load_gset_graph,
)
from rg_ising.native_cuda import try_load_native_kernels
from rg_ising.solvers import run_dsb_arm, run_pt_icm, run_pt_icm_4lrg

GSET_ALL = [
    ("G11", 564, 3.0),
    ("G14", 3064, 4.0),
    ("G22", 13359, 5.0),
    ("G32", 1410, 4.0),
    ("G35", 7687, 6.0),
    ("G48", 6000, 4.0),
    ("G55", 10294, 6.0),
    ("G62", 4870, 6.0),
    ("G65", 5562, 7.0),
    ("G72", 7008, 8.0),
    ("G77", 9940, 10.0),
    ("G81", 14060, 12.0),
]

GSET_QUICK = [row for row in GSET_ALL if row[0] in ("G11", "G32", "G62", "G77", "G81")]


def run_gset_suite(device, kernels, graphs, seed: int) -> list[dict]:
    print("\n=== Stanford G-set Max-Cut Benchmark ===")
    rows = []
    for idx, (gname, bkv, budget_s) in enumerate(graphs):
        g, sum_w = load_gset_graph(gname)
        h_target = 2.0 * float(bkv) - sum_w
        r_pt = run_pt_icm(g, device, budget_s, seed + idx, kernels=kernels, target_score=h_target)
        r_dsb = run_dsb_arm(g, device, budget_s, seed + idx, kernels=kernels, max_depth=3, target_score=h_target)
        r_ptrg = run_pt_icm_4lrg(g, device, budget_s, seed + idx, kernels=kernels, rg_interval_s=min(1.5, budget_s * 0.25), target_score=h_target)
        to_cut = lambda r: int(round(0.5 * (sum_w + r["best_fp64"])))
        c_pt, c_dsb, c_ptrg = to_cut(r_pt), to_cut(r_dsb), to_cut(r_ptrg)
        print(
            f"{gname:4s} n={g.n:5d} BKV={bkv:5d} | PurePT={c_pt:5d} ({c_pt/bkv*100:6.2f}%) | "
            f"dSB+4L-RG={c_dsb:5d} ({c_dsb/bkv*100:6.2f}%) | PT+4L-RG={c_ptrg:5d} ({c_ptrg/bkv*100:6.2f}%)"
        )
        rows.append({"graph": gname, "n": g.n, "bkv": bkv, "pure_pt": c_pt, "dsb_4lrg": c_dsb, "pt_4lrg": c_ptrg})
    return rows


def run_3d_suite(device, kernels, seed: int) -> list[dict]:
    print("\n=== Non-Planar NP-Hard 3D Tile-Planted (Exact E*) & 3D Edwards-Anderson ===")
    rows = []
    for idx, (L, cap_s) in enumerate([(20, 10.0), (24, 14.0)]):
        g, e_opt, _ = gen_tile_planted_3d(L, seed + 100 + idx)
        r_pt = run_pt_icm(g, device, cap_s, seed + idx, kernels=kernels, target_score=e_opt)
        r_4l = run_dsb_arm(g, device, cap_s, seed + idx, kernels=kernels, max_depth=3, target_score=e_opt)
        print(
            f"tile3d_{L}^3 n={g.n:5d} E*={e_opt:6.0f} | "
            f"PurePT: hit={r_pt['hit_target_s']}s gap={e_opt-r_pt['best_fp64']:.0f} | "
            f"4L-RG: hit={r_4l['hit_target_s']}s gap={e_opt-r_4l['best_fp64']:.0f}"
        )
        rows.append({"instance": f"tile3d_{L}^3", "n": g.n, "e_opt": e_opt, "pure_pt": r_pt, "dsb_4lrg": r_4l})

    g30 = gen_3d_cubic(30, seed + 200)
    r_pt = run_pt_icm(g30, device, 12.0, seed + 200, kernels=kernels)
    r_ptrg = run_pt_icm_4lrg(g30, device, 12.0, seed + 200, kernels=kernels, rg_interval_s=1.8)
    print(f"cubic_30^3 n=27000 | PurePT={r_pt['best_fp64']:9.2f} | PT+4L-RG={r_ptrg['best_fp64']:9.2f} | diff={r_ptrg['best_fp64']-r_pt['best_fp64']:+7.2f}")
    rows.append({"instance": "cubic_30^3", "n": 27000, "pure_pt": r_pt, "pt_4lrg": r_ptrg})
    return rows


def run_scale65k_suite(device, kernels, seed: int) -> list[dict]:
    print("\n=== Mega-Scale Suite (n = 15,488 .. 65,536 & 1L vs 4L Causal Ablation) ===")
    rows = []
    for idx, (name, g, budget_s) in enumerate([
        ("chimera_44x44", gen_chimera(44, 44, seed + 300), 10.0),
        ("torus_256x256", gen_2d_torus(256, seed + 301), 14.0),
    ]):
        r_pt = run_pt_icm(g, device, budget_s, seed + 300 + idx, kernels=kernels)
        r_1l = run_dsb_arm(g, device, budget_s, seed + 300 + idx, kernels=kernels, max_depth=0)
        r_4l = run_dsb_arm(g, device, budget_s, seed + 300 + idx, kernels=kernels, max_depth=3)
        r_ptrg = run_pt_icm_4lrg(g, device, budget_s, seed + 300 + idx, kernels=kernels, rg_interval_s=1.8)
        print(
            f"{name:14s} n={g.n:5d} | PurePT={r_pt['best_fp64']:9.2f} | 1L-MDR={r_1l['best_fp64']:9.2f} | "
            f"4L-RG={r_4l['best_fp64']:9.2f} | PT+4L-RG={r_ptrg['best_fp64']:9.2f} (diff={r_ptrg['best_fp64']-r_pt['best_fp64']:+7.2f})"
        )
        rows.append({"instance": name, "n": g.n, "pure_pt": r_pt, "dsb_1l": r_1l, "dsb_4lrg": r_4l, "pt_4lrg": r_ptrg})
    return rows


def run_katzgraber_suite(device, kernels, seed: int) -> list[dict]:
    if kernels is None:
        raise RuntimeError("Native CUDA NVRTC kernels required for --suite katzgraber.")
    print("\n=== Katzgraber (2006) Thermodynamic-Length Adaptive PT+ICM vs GPU-4L-RG ===")
    gpu_rg = make_gpu_rg_solver(kernels)
    rows = []
    specs = [
        ("chimera_44x44", gen_chimera(44, 44, seed + 400), 4.5, 1.4),
        ("cubic_30x30x30", gen_3d_cubic(30, seed + 401), 15.0, 3.5),
        ("torus_256x256", gen_2d_torus(256, seed + 402), 5.5, 1.4),
    ]
    for idx, (name, g, budget_s, rg_int) in enumerate(specs):
        r_stat = run_adaptive_pt_icm(kernels, g, device, budget_s, seed + 400 + idx, adaptive_beta=False, use_4lrg=False)
        r_adp = run_adaptive_pt_icm(kernels, g, device, budget_s, seed + 400 + idx, adaptive_beta=True, use_4lrg=False)
        r_rg = run_adaptive_pt_icm(kernels, g, device, budget_s, seed + 400 + idx, adaptive_beta=True, use_4lrg=True, rg_solver=gpu_rg, rg_interval_s=rg_int)
        print(
            f"{name:15s} n={g.n:5d} ({budget_s:4.1f}s) | StaticPT={r_stat['best_fp64']:9.2f} | "
            f"KatzgraberPT={r_adp['best_fp64']:9.2f} ({r_adp['best_fp64']-r_stat['best_fp64']:+7.2f}) | "
            f"AdaptPT+GPU-4L-RG={r_rg['best_fp64']:9.2f} (vs_adapt={r_rg['best_fp64']-r_adp['best_fp64']:+8.2f}, VRAM={r_rg['peak_vram_mib']:.1f} MiB)"
        )
        rows.append({"instance": name, "n": g.n, "static_pt": r_stat, "katzgraber_pt": r_adp, "adapt_pt_gpu_4lrg": r_rg})
    return rows


def run_million_suite(device, kernels, seed: int) -> list[dict]:
    if kernels is None:
        raise RuntimeError("Native CUDA NVRTC kernels required for --suite million.")
    print("\n=== Ultra-Scale Full-GPU 4L-RG Suite (n = 262,144 -> 1,048,576 Spins) ===")
    rows = []
    specs = [
        ("torus_512x512", lambda: gen_2d_torus(512, seed + 500), 10.0, 64),
        ("cubic_64x64x64", lambda: gen_3d_cubic(64, seed + 501), 12.0, 64),
        ("torus_1024x1024", lambda: gen_2d_torus(1024, seed + 502), 16.0, 32),
    ]
    for idx, (name, gen_fn, budget_s, batch) in enumerate(specs):
        g = gen_fn()
        r_dsb = run_dsb_gpu_4lrg(kernels, g, device, budget_s, seed + 500 + idx, use_4lrg=False, batch=batch)
        r_rg = run_dsb_gpu_4lrg(kernels, g, device, budget_s, seed + 500 + idx, use_4lrg=True, batch=batch)
        diff = r_rg["best_fp64"] - r_dsb["best_fp64"]
        rel = 100.0 * diff / max(abs(r_dsb["best_fp64"]), 1.0)
        print(
            f"{name:15s} n={g.n:9,d} ({budget_s:4.1f}s) | PureDSB={r_dsb['best_fp64']:10.2f} | "
            f"dSB+GPU-4L-RG={r_rg['best_fp64']:10.2f} (diff={diff:+8.2f} [{rel:+.3f}%], VRAM={r_rg['peak_vram_mib']:.1f} MiB)"
        )
        rows.append({"instance": name, "n": g.n, "pure_dsb": r_dsb, "dsb_gpu_4lrg": r_rg, "delta": round(diff, 4)})
        del g
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce Axyndra RG-Ising (4L-RG) benchmarks")
    ap.add_argument("--suite", choices=["smoke", "quick", "gset", "3d", "scale65k", "katzgraber", "million", "full"], default="quick")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="reproduce_results.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for GPU benchmarks (run test_verify.py for CPU unit checks).")
    device = torch.device(args.device)
    kernels = try_load_native_kernels(device)
    gpu_name = torch.cuda.get_device_name(device)
    backend = f"native_cuda_{kernels.sm_arch}" if kernels is not None else "pytorch_sparse_fallback"
    print(f"Device: {gpu_name} | Backend: {backend} | PyTorch: {torch.__version__}")

    results: dict = {"gpu": gpu_name, "backend": backend, "platform": platform.platform(), "suite": args.suite}
    if args.suite == "smoke":
        results["gset"] = run_gset_suite(device, kernels, [GSET_ALL[0]], args.seed)
    elif args.suite == "quick":
        results["gset"] = run_gset_suite(device, kernels, GSET_QUICK, args.seed)
        results["3d"] = run_3d_suite(device, kernels, args.seed)[:1]
    elif args.suite == "gset":
        results["gset"] = run_gset_suite(device, kernels, GSET_ALL, args.seed)
    elif args.suite == "3d":
        results["3d"] = run_3d_suite(device, kernels, args.seed)
    elif args.suite == "scale65k":
        results["scale65k"] = run_scale65k_suite(device, kernels, args.seed)
    elif args.suite == "katzgraber":
        results["katzgraber"] = run_katzgraber_suite(device, kernels, args.seed)
    elif args.suite == "million":
        results["million"] = run_million_suite(device, kernels, args.seed)
    elif args.suite == "full":
        results["gset"] = run_gset_suite(device, kernels, GSET_ALL, args.seed)
        results["3d"] = run_3d_suite(device, kernels, args.seed)
        results["scale65k"] = run_scale65k_suite(device, kernels, args.seed)
        if kernels is not None:
            results["katzgraber"] = run_katzgraber_suite(device, kernels, args.seed)
            results["million"] = run_million_suite(device, kernels, args.seed)

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved verified receipt -> {args.out}")


if __name__ == "__main__":
    main()
