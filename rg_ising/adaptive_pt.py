"""Thermodynamic-Length Katzgraber-Trebst-Huse-Troyer (2006) Feedback-Optimized
Adaptive 128-Replica Parallel Tempering + Houdayer ICM on Native CUDA C++ PTX Kernels,
with Optional Full-GPU 4L-RG Collective Tunneling.

References:
  - Predescu, Predescu, Ciobanu (2004), J. Chem. Phys. 120, 4119.
  - Katzgraber, Trebst, Huse, Troyer (2006), J. Stat. Mech. P03018.
  - Houdayer (2001) & Zhu, Ochoa, Katzgraber (2015), Phys. Rev. Lett. 115, 077201.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch

from rg_ising.graph import SparseIsingGraph, exact_fp64_energy
from rg_ising.native_cuda import NativeCudaKernels
from rg_ising.solvers import (
    _greedy_coloring,
    _houdayer_icm_twin,
    rg_mdr_solve_recursive,
    select_diverse_elites,
    sparse_1flip_polish,
)


def katzgraber_update_betas(
    betas_1: np.ndarray,
    swap_accepts: np.ndarray,
    swap_attempts: np.ndarray,
    n_up: np.ndarray,
    n_down: np.ndarray,
    mean_energies: np.ndarray | None = None,
    *,
    damping: float = 0.60,
) -> np.ndarray:
    """Compute thermodynamic-length + KTHT flow-feedback inverse-temperature ladder.

    Uses exact Predescu (2004) / Katzgraber (2006) thermodynamic length
      dL_i = sqrt(max(E_{i+1} - E_i, eps) * d_beta_i)
    inverted in log-beta space to avoid zero-clipping saturation at large n (15k-65k),
    blended with KTHT up/down round-trip flow gradient sqrt(|f_{i+1} - f_i|).
    Strictly preserves [beta_min, beta_max] and strict monotonicity.
    """
    m = len(betas_1)
    if m <= 2:
        return betas_1.copy()

    b = betas_1.astype(np.float64)
    db = np.maximum(np.diff(b), 1e-9)

    if mean_energies is not None and len(mean_energies) == m:
        e_mono = np.maximum.accumulate(mean_energies.astype(np.float64))
        de = np.maximum(np.diff(e_mono), 1e-3 * max(1.0, float(e_mono[-1] - e_mono[0]) / m))
        dl_thermo = np.sqrt(de * db)
    else:
        p_acc = (swap_accepts.astype(np.float64) + 0.5) / (swap_attempts.astype(np.float64) + 1.0)
        dl_thermo = np.sqrt(-np.log(np.clip(p_acc, 1e-3, 0.985)))
    dl_thermo = np.maximum(dl_thermo, 1e-9)
    dl_thermo /= np.sum(dl_thermo)

    tot_lbl = n_up.astype(np.float64) + n_down.astype(np.float64)
    valid_nodes = tot_lbl >= 4.0
    if np.count_nonzero(valid_nodes) >= max(4, m // 3):
        f = np.full(m, np.nan, dtype=np.float64)
        f[valid_nodes] = n_up[valid_nodes] / tot_lbl[valid_nodes]
        f[0], f[-1] = 1.0, 0.0
        known = np.flatnonzero(~np.isnan(f))
        f_interp = np.interp(np.arange(m, dtype=np.float64), known.astype(np.float64), f[known])
        f_mono = np.minimum.accumulate(f_interp)
        dl_ktht = np.sqrt(np.maximum(f_mono[:-1] - f_mono[1:], 1e-6))
        dl_ktht /= np.sum(dl_ktht)
        ktht_w = 0.5 * (np.count_nonzero(valid_nodes) / float(m))
        mass = (1.0 - ktht_w) * dl_thermo + ktht_w * dl_ktht
    else:
        mass = dl_thermo

    mass = np.maximum(mass, 1e-9)
    cdf_target = np.zeros(m, dtype=np.float64)
    cdf_target[1:] = np.cumsum(mass) / np.sum(mass)

    cdf_cur = np.linspace(0.0, 1.0, m)
    cdf_blend = (1.0 - damping) * cdf_cur + damping * cdf_target
    cdf_blend[0], cdf_blend[-1] = 0.0, 1.0

    log_b = np.log(np.maximum(b, 1e-12))
    b_new = np.exp(np.interp(np.linspace(0.0, 1.0, m), cdf_blend, log_b))
    b_new[0], b_new[-1] = b[0], b[-1]

    min_gap = 1e-5 * (b[-1] - b[0]) / m
    for i in range(1, m - 1):
        if b_new[i] <= b_new[i - 1] + min_gap:
            b_new[i] = b_new[i - 1] + min_gap
    for i in range(m - 2, 0, -1):
        if b_new[i] >= b_new[i + 1] - min_gap:
            b_new[i] = b_new[i + 1] - min_gap
    return b_new.astype(np.float32)


@torch.no_grad()
def run_adaptive_pt_icm(
    k: NativeCudaKernels,
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    adaptive_beta: bool = True,
    use_4lrg: bool = False,
    rg_solver: Callable[..., tuple[np.ndarray, float, dict[str, Any]]] | None = None,
    n_temps: int = 64,
    sweeps_per_block: int = 200,
    rg_interval_s: float = 1.6,
    adapt_epochs: int = 4,
    adapt_budget_frac: float = 0.25,
    target_score: float | None = None,
) -> dict[str, Any]:
    """Unified Native CUDA C++ 128-Replica PT+ICM runner (static, Katzgraber adaptive, or +GPU-4L-RG)."""
    g.to_device(device)
    n = g.n
    R = 2 * n_temps
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    if rg_solver is None:
        rg_solver = rg_mdr_solve_recursive

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    colors = [torch.tensor(c, device=device, dtype=torch.int32).contiguous() for c in _greedy_coloring(g)]
    ni32 = torch.tensor(g.nbr_idx_np, device=device, dtype=torch.int32).contiguous()
    nw32 = torch.tensor(g.nbr_w_np, device=device, dtype=torch.float32).contiguous()

    avg_deg = float(2.0 * len(g.edges_w) / max(1, n))
    scale_e = float(np.mean(np.abs(g.edges_w)) * math.sqrt(max(1.0, avg_deg))) if len(g.edges_w) > 0 else 1.0
    betas_1 = np.geomspace(0.10 / max(scale_e, 1e-3), 7.50 / max(scale_e, 1e-3), n_temps).astype(np.float32)
    betas = torch.tensor(np.concatenate([betas_1, betas_1]), device=device, dtype=torch.float32).contiguous()

    spins_nR = torch.where(torch.rand((n, R), generator=gen, device=device) < 0.5, 1.0, -1.0).to(torch.float32).contiguous()
    rng_st = torch.randint(1, 2**31 - 1, (n, R), generator=gen, device=device, dtype=torch.int32).contiguous()
    energies_R = torch.zeros(R, device=device, dtype=torch.float32)

    walker_dir = np.zeros(R, dtype=np.int8)
    walker_dir[0] = walker_dir[n_temps] = 1
    walker_dir[n_temps - 1] = walker_dir[2 * n_temps - 1] = -1

    ep_accepts = np.zeros(n_temps - 1, dtype=np.int64)
    ep_attempts = np.zeros(n_temps - 1, dtype=np.int64)
    ep_up = np.zeros(n_temps, dtype=np.int64)
    ep_down = np.zeros(n_temps, dtype=np.int64)
    ep_energy_sum = np.zeros(n_temps, dtype=np.float64)
    ep_energy_cnt = 0
    post_accepts = np.zeros(n_temps - 1, dtype=np.int64)
    post_attempts = np.zeros(n_temps - 1, dtype=np.int64)
    init_acc_stats: dict[str, float] | None = None

    adapt_times = [adapt_budget_frac * budget_s * frac for frac in np.geomspace(0.15, 1.0, max(1, adapt_epochs))]
    adapt_idx, beta_updates, round_trips = 0, 0, 0
    best_score, best_spin = -1e30, None
    elite_pool_s: list[np.ndarray] = []
    elite_pool_e: list[float] = []
    total_sweeps = pt_swaps = icm_moves = rg_calls = rg_gains = 0
    rg_gain_sum = rg_time_s = 0.0
    parity = 0
    hit_target_s: float | None = None
    next_rg_t = rg_interval_s

    while True:
        for _ in range(sweeps_per_block):
            for c_t in colors:
                k.pt_color_sweep(spins_nR, c_t, ni32, nw32, betas, rng_st)
        total_sweeps += sweeps_per_block

        k.sparse_energy(spins_nR, ni32, nw32, energies_R)
        cur_max, cur_idx = energies_R.max(dim=0)
        if float(cur_max.item()) > best_score:
            cand_s = spins_nR[:, int(cur_idx.item())].detach().cpu().numpy().copy()
            cand_fp64 = exact_fp64_energy(cand_s, g)
            if cand_fp64 > best_score:
                best_score, best_spin = cand_fp64, cand_s
                elite_pool_s.append(cand_s.copy())
                elite_pool_e.append(cand_fp64)
                if target_score is not None and hit_target_s is None and best_score >= target_score - 1e-4:
                    torch.cuda.synchronize(device)
                    hit_target_s = time.perf_counter() - t0
                    break

        sc_cpu = energies_R.detach().cpu().numpy()
        ep_energy_sum += 0.5 * (sc_cpu[:n_temps].astype(np.float64) + sc_cpu[n_temps:].astype(np.float64))
        ep_energy_cnt += 1
        swap_pairs = []
        in_post = (not adaptive_beta) or (adapt_idx >= len(adapt_times))
        for chain in (0, 1):
            base = chain * n_temps
            for t_i in range(parity, n_temps - 1, 2):
                r1, r2 = base + t_i, base + t_i + 1
                ep_attempts[t_i] += 1
                if in_post:
                    post_attempts[t_i] += 1
                log_acc = (betas_1[t_i] - betas_1[t_i + 1]) * (sc_cpu[r2] - sc_cpu[r1])
                if log_acc >= 0.0 or rng.random() < math.exp(max(log_acc, -50.0)):
                    swap_pairs.append((r1, r2))
                    sc_cpu[r1], sc_cpu[r2] = sc_cpu[r2], sc_cpu[r1]
                    walker_dir[r1], walker_dir[r2] = walker_dir[r2], walker_dir[r1]
                    ep_accepts[t_i] += 1
                    if in_post:
                        post_accepts[t_i] += 1
                    pt_swaps += 1
        parity ^= 1

        for chain in (0, 1):
            base = chain * n_temps
            if walker_dir[base] == -1:
                round_trips += 1
            walker_dir[base] = 1
            if walker_dir[base + n_temps - 1] == 1:
                round_trips += 1
            walker_dir[base + n_temps - 1] = -1
            c_dir = walker_dir[base : base + n_temps]
            ep_up += (c_dir == 1)
            ep_down += (c_dir == -1)

        if swap_pairs:
            perm = list(range(R))
            for r1, r2 in swap_pairs:
                perm[r1], perm[r2] = perm[r2], perm[r1]
            spins_nR = spins_nR[:, torch.tensor(perm, device=device, dtype=torch.long)].contiguous()

        now_s = time.perf_counter() - t0
        if adaptive_beta and adapt_idx < len(adapt_times) and now_s >= adapt_times[adapt_idx]:
            p_cur = ep_accepts / np.maximum(ep_attempts, 1)
            if init_acc_stats is None:
                init_acc_stats = {
                    "min": round(float(np.min(p_cur)), 4),
                    "median": round(float(np.median(p_cur)), 4),
                    "mean": round(float(np.mean(p_cur)), 4),
                    "std": round(float(np.std(p_cur)), 4),
                }
            betas_1 = katzgraber_update_betas(
                betas_1, ep_accepts, ep_attempts, ep_up, ep_down, mean_energies=ep_energy_sum / max(1, ep_energy_cnt)
            )
            betas = torch.tensor(np.concatenate([betas_1, betas_1]), device=device, dtype=torch.float32).contiguous()
            ep_accepts.fill(0); ep_attempts.fill(0); ep_up.fill(0); ep_down.fill(0)
            ep_energy_sum.fill(0.0); ep_energy_cnt = 0
            adapt_idx += 1
            beta_updates += 1

        if (total_sweeps // sweeps_per_block) % 4 == 0:
            sel_t = list(range(n_temps // 2, n_temps, 4))
            sel_c = sel_t + [t + n_temps for t in sel_t]
            sub_cpu = spins_nR[:, sel_c].T.detach().cpu().numpy()
            mh = len(sel_t)
            chg = []
            for j in range(mh):
                ns1, ns2 = _houdayer_icm_twin(sub_cpu[j], sub_cpu[mh + j], g, rng)
                if ns1 is not sub_cpu[j]:
                    sub_cpu[j], sub_cpu[mh + j] = ns1, ns2
                    chg.extend([j, mh + j])
                    icm_moves += 1
            if chg:
                spins_nR[:, [sel_c[j] for j in chg]] = torch.tensor(sub_cpu[chg].T, device=device, dtype=torch.float32)

        now_s = time.perf_counter() - t0
        if use_4lrg and now_s >= next_rg_t and now_s < budget_s - 0.35:
            t_rg0 = time.perf_counter()
            next_rg_t = now_s + rg_interval_s
            rg_calls += 1
            _, top_cols = torch.topk(energies_R, k=12)
            p_sp, _ = sparse_1flip_polish(spins_nR[:, top_cols].T.contiguous(), g, max_passes=25)
            for row in p_sp.detach().cpu().numpy():
                sc_p = exact_fp64_energy(row, g)
                if sc_p > best_score:
                    best_score, best_spin = sc_p, row.copy()
                elite_pool_s.append(row.copy())
                elite_pool_e.append(sc_p)
            if len(elite_pool_e) > 40:
                oi = np.argsort(elite_pool_e)[::-1][:40]
                elite_pool_s = [elite_pool_s[i] for i in oi]
                elite_pool_e = [elite_pool_e[i] for i in oi]
            if len(elite_pool_s) >= 3:
                div = select_diverse_elites(np.stack(elite_pool_s), np.array(elite_pool_e, dtype=np.float64), k_elite=5, min_hamming_frac=0.02)
                if div.shape[0] >= 2:
                    before = best_score
                    s_new, sc_new, _ = rg_solver(div, g, device, seed=seed + rg_calls * 101, depth=0, max_depth=3, direct_solve_max_m=384)
                    if sc_new > before + 1e-5:
                        rg_gains += 1
                        rg_gain_sum += (sc_new - before)
                        best_score, best_spin = sc_new, s_new
                        elite_pool_s.insert(0, s_new.copy())
                        elite_pool_e.insert(0, sc_new)
                        spins_nR[:, n_temps - 1] = torch.tensor(s_new, device=device, dtype=torch.float32)
                        if target_score is not None and hit_target_s is None and best_score >= target_score - 1e-4:
                            torch.cuda.synchronize(device)
                            hit_target_s = time.perf_counter() - t0
                            rg_time_s += time.perf_counter() - t_rg0
                            break
            rg_time_s += time.perf_counter() - t_rg0

        torch.cuda.synchronize(device)
        if time.perf_counter() - t0 >= budget_s:
            break

    if best_spin is not None and hit_target_s is None:
        ps, _ = sparse_1flip_polish(torch.tensor(best_spin[None, :], device=device), g, max_passes=40)
        p_s = ps[0].detach().cpu().numpy().copy()
        p_fp64 = exact_fp64_energy(p_s, g)
        if p_fp64 > best_score:
            best_score, best_spin = p_fp64, p_s

    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    acc_src = post_accepts if np.sum(post_attempts) > 0 else ep_accepts
    att_src = post_attempts if np.sum(post_attempts) > 0 else ep_attempts
    p_fin = acc_src / np.maximum(att_src, 1)
    return {
        "method": ("adaptive" if adaptive_beta else "static") + "_pt_icm" + ("_4lrg" if use_4lrg else ""),
        "backend": f"native_cuda_{k.sm_arch}",
        "best_fp64": exact_fp64_energy(best_spin, g),
        "wall_s": round(wall, 3),
        "hit_target_s": round(hit_target_s, 3) if hit_target_s is not None else None,
        "replica_sweeps_millions": round(total_sweeps * R / 1e6, 3),
        "beta_updates": beta_updates,
        "round_trips": round_trips,
        "init_swap_acc": init_acc_stats,
        "final_swap_acc": {
            "min": round(float(np.min(p_fin)), 4),
            "median": round(float(np.median(p_fin)), 4),
            "mean": round(float(np.mean(p_fin)), 4),
            "std": round(float(np.std(p_fin)), 4),
        },
        "rg_calls": rg_calls,
        "rg_gains": rg_gains,
        "rg_gain_sum": round(rg_gain_sum, 4),
        "rg_time_s": round(rg_time_s, 3),
        "peak_vram_mib": round(peak_vram_mib, 1),
    }
