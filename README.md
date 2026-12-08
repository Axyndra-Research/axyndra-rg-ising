# Axyndra RG-Ising (`4L-RG` / `v0.2.0`)

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24962918.svg)](https://doi.org/10.5281/zenodo.24962918)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957788.svg)](https://doi.org/10.5281/zenodo.24957788)
[![Version](https://img.shields.io/badge/Version-0.2.0-blue.svg)](rg_ising/__init__.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

**Multi-Level Recursive Real-Space & Correlation-Core Domain Renormalization (`4L-RG-v2`, `AEG`, `CorrTunnel-RG`) for GPU Ising / QUBO Optimization**

*Axyndra Research — Project Q-Genesis (Paper #1 Preprint: [10.5281/zenodo.24962918](https://doi.org/10.5281/zenodo.24962918) | Web Summary: [axyndra-research.org/q-genesis](https://axyndra-research.org/q-genesis/))*

> **Unified Release Available:** Looking for all four Axyndra Research GPU+Exact engines (`4L-RG-v2`/`CorrTunnel`, low-rank QP/portfolio & RAG packing, network QAP, 3D Steiner packing) behind one auto-routing Python API + local MCP server? See [**`Axyndra-Research/axyndra-opt` (`v0.1.0`)**](https://github.com/Axyndra-Research/axyndra-opt) and [**`Axyndra-Research/axyndra-papers`**](https://github.com/Axyndra-Research/axyndra-papers) (backing ZIB-QOBLIB [PR #109](https://github.com/ZIB-AOPT/QOBLIB/pull/109), [PR #110](https://github.com/ZIB-AOPT/QOBLIB/pull/110), and [PR #111](https://github.com/ZIB-AOPT/QOBLIB/pull/111)).

> **New in `v0.2.0` (Phase II Release):**
> - **`4L-RG-v2` (`rg_ising.gpu_rg`):** Anti-percolation dynamic level cap + frustration-filtered rigid-backbone Shiloach–Vishkin hooking + native CUDA CSR macro-PT+ICM + arbitrary-degree nonzero-field (`CSR+h`) kernels — delivering **`29.3×` higher gain than `v1` on NP-hard 3D `64³`** (`+2,566.65` / `+0.588%`, `100%` hit rate) and pushing the degree-preserving rewiring crossover from $p^*(v1) \approx 0.28\text{–}0.30$ to $p^*(v2) > 1.0$.
> - **100%-GPU `CorrCore` / `CorrBridge` / `CorrTunnel` (`rg_ising.corr_tunnel`):** Replaces discrete $K \to 2$ decrementing with a continuous $K=9$ full-ensemble correlation ladder directly inside GPU Shiloach–Vishkin (plus 2-hop frustrated-hub bridging and frustration-gated boundary dilation), beating `4L-RG-v2` on **`7/7` non-geometric expander & barrier panels** across RTX 4090 & Spark RTX 3090 — up to **`9.58×` v2 (`10/10`, $p=0.00195$) on `3d32_p030_dsb`**, **`+142.3` over v2 (`10/10`, $p=0.00195$) on `3reg_16k_dsb`**, and **`2.69×` v2 (`9/10`, $p=0.0195$) on zero-geometry $p=1.0$ 6-regular expanders**.
> - **Adaptive Emergent Geometry (`rg_ising.aeg.AEGSelfGate`):** Online cost-aware self-gating that automatically hands 100% of remaining wall-clock budget back to Pure `AdaptPT` / `dSB` on unstructured dense SK, dense MIS, or convex PSD QUBOs (`0/192` honest negative on real `Qwen3.5 BF16` LLM quantization Hessians).
> - **Exact Degree- & Weight-Preserving Rewiring (`rg_ising.rewiring`):** Reproducible small-world / expander phase-diagram generator.
> - **Clean Architectural Dispatch Rule:** Use `CorrCore` / `CorrTunnel` on zero-field ($h = 0$) and parity-symmetric non-geometric glasses (`expanders`, `rewired lattices`, `MAX-3XORSAT`); keep `4L-RG-v2 + AEGSelfGate` on strong-field ($h \neq 0$) antiferromagnetic MIS (`socfb-trinity100`).

`4L-RG` is a pure $O(n\Delta)$ sparse, engine-agnostic collective tunneling operator featuring **full-GPU native CUDA C++ Shiloach–Vishkin connected-component coarsening** (`GPU-4L-RG`). It accelerates **both** GPU Discrete Simulated Bifurcation (`dSB`, Goto et al. 2021) **and** thermodynamic-length Katzgraber (2006) adaptive 128-replica Parallel Tempering with Houdayer Isoenergetic Cluster Moves (`PT+ICM`, Houdayer 2001; Zhu et al. 2015) across spatially structured and modular frustrated spin glasses up to **$n = 1,048,576$ spins** in **`1.00–1.03 GiB` VRAM** (and **$n = 4,194,304$ spins** in **`2.97 GiB` VRAM**), verified across **4 GPUs, 3 NVIDIA architectures (`Ampere sm_86`, `Ada sm_89`, `Blackwell sm_121`), and both Windows `x86_64` and Linux `aarch64`**.

> **Status & Call for External Reproduction:** All results below were produced and audited internally (including a zero-shared-code Union-Find reimplementation and exact open-source solver checks). We are releasing this clean, self-contained replication package specifically to invite **independent external reproduction and adversarial stress-testing** on separate hardware.

---

## Headline Verified Results (RTX 4090, FP64-Verified, Full Wall-Clock Accounting)

### 1. Official Public Stanford G-set Max-Cut Suite (`G11`–`G81`, $n = 800\text{–}20,000$)
Matched `3–12 s` wall-clock budgets per graph comparing 37.7B-updates/s Native CUDA C++ `128-replica PT+ICM` vs `dSB + 4L-RG` vs `PT + 4L-RG`:

| Graph | $n$ | Published Record / Opt | Pure Native CUDA `PT+ICM` | `dSB + 4L-RG` | `PT + 4L-RG` | Best `4L-RG` vs Record |
|---|---:|---:|---:|---:|---:|---|
| `G11` (opt) | 800 | **564** | 564 (`100.00%`) | **564 (`100.00%`)** | **564 (`100.00%`)** | Exact Optimal |
| `G14` | 800 | **3,064** | 3,062 (`99.93%`) | 3,061 (`99.90%`) | **3,062 (`99.93%`)** | `99.93%` (`-2`) |
| `G22` | 2,000 | **13,359** | 13,358 (`99.99%`) | **13,358 (`99.99%`)** | **13,358 (`99.99%`)** | `99.99%` (`-1`) |
| `G32` (opt) | 2,000 | **1,410** | 1,410 (`100.00%`) | **1,410 (`100.00%`)** | **1,410 (`100.00%`)** | Exact Optimal |
| `G35` | 2,000 | **7,687** | **7,680 (`99.91%`)** | 7,660 (`99.65%`) | 7,677 (`99.87%`) | `99.87%` (PT `+3`) |
| `G48` (opt) | 3,000 | **6,000** | 6,000 (`100.00%`) | **6,000 (`100.00%`)** | **6,000 (`100.00%`)** | Exact Optimal |
| `G55` | 5,000 | **10,294** | 10,291 (`99.97%`) | 10,280 (`99.86%`) | **10,291 (`99.97%`)** | `99.97%` (`-3`) |
| **`G62`** (opt) | 7,000 | **4,870** | 4,858 (`99.75%`) | 4,866 (`99.92%`) | **4,868 (`99.96%`, `+10`)** | `99.96%` (`-2` in 6 s) |
| **`G65`** | 8,000 | **5,562** | 5,548 (`99.75%`) | 5,558 (`99.93%`) | **5,560 (`99.96%`, `+12`)** | `99.96%` (`-2` in 7 s) |
| **`G72`** | 10,000 | **7,008** | 6,984 (`99.66%`) | **6,996 (`99.83%`, `+12`)** | 6,988 (`99.71%`, `+4`) | `99.83%` |
| **`G77`** | 14,000 | **9,940** *(classic 9,926)* | 9,904 (`99.64%`) | **9,930 (`99.90%`, `+26`)** | 9,926 (`99.86%`, `+22`) | Exceeds classic `9,926` in 10 s |
| **`G81`** | 20,000 | **14,060** *(classic 14,030)* | 14,002 (`99.59%`) | **14,038 (`99.84%`, `+36`)** | 14,004 (`99.60%`, `+2`) | Exceeds classic `14,030` in 12 s |

### 2. Wall-Clock Time-to-Target Speedups Against 37.7B-Updates/s Native CUDA `PT+ICM`
Both `PT+4L-RG` and `Pure PT+ICM` run on the **exact same fused `sm_89` Native CUDA C++ PTX kernel** (`17,973 sweeps/s × 128 replicas = 2.30M replica-sweeps/s`, all RG time strictly charged):

| Unseen Topology | $n$ | `PT + 4L-RG` | Pure Native CUDA `PT+ICM` | Measured TTT Speedup |
|---|---:|---|---|---|
| **NP-Hard 3D Edwards–Anderson (`30³`)** | 27,000 | `45,631.74` in **`10.2 s`** | Matched in `37.1 s` (`15.3M` rep-sweeps) | **`3.66×`** |
| **Non-Planar Chimera `44×44` ($K_{4,4}$)** | 15,488 | `25,816.27` in **`6.0 s`** | Matched in `52.7 s` (`35.6M` rep-sweeps) | **`8.77×`** |
| **2D Torus `256×256`** (`380 MB` VRAM) | 65,536 | `85,976.60` in **`10.2 s`** | Failed at `100.1 s` (`41.1M` rep-sweeps, `+310.4` behind) | **`>9.80×`** |
| **10-Seed Power (3D `20³` + Chimera `32²`)** | 8k–8.2k | **8/10 wins** (`5/5` Chimera) | — | **Wilcoxon $p = 0.0098$** |

### 3. Multi-Architecture Statistical Audit: Katzgraber (2006) Adaptive CUDA `PT+ICM` & Ultra-Scale `1M–4.19M` Spins (`125 / 125` Across 4 GPUs)
Upgrading the fused native CUDA C++ `PT+ICM` engine with Predescu (2004) / Katzgraber (2006) thermodynamic-length adaptive $\beta$-scheduling beat static geometric GPU `PT+ICM` **`27/30`** on RTX 4090 and **`10/10`** on Ampere RTX 3090. Coupling `GPU-4L-RG` (`25.5×–166.0×` faster coarsening than CPU BFS; `0.85–1.31 ms` on Linux `aarch64`) to that identical adaptive engine swept **`125 / 125` multi-seed runs** across 4 GPUs (`60/60` RTX 4090, `20/20` RTX 4060 Laptop, `25/25` Linux Ampere RTX 3090, `20/20` Linux Blackwell GB10):

| Unseen Family (Budget) | $n$ | Control (Identical Native CUDA Engine) | RTX 4090 (`sm_89`, 10 seeds) | RTX 4060 (`sm_89`, 5 seeds) | RTX 3090 (`sm_86`, Linux, 5 seeds) | GB10 (`sm_121`, Linux, 5 seeds) | Peak Alloc VRAM |
|---|---:|---|---:|---:|---:|---:|---:|
| **Chimera `44×44`** (`4.5 s`) | 15,488 | Katzgraber Adaptive `PT+ICM` | **`+126.76`** (`10/10`) | **`+130.52`** (`5/5`) | **`+116.73`** (`5/5`) | **`+108.35`** (`5/5`) | `42.8–43.5 MiB` |
| **3D Cubic `30³`** (`15.0 s`, NP-hard)\* | 27,000 | Katzgraber Adaptive `PT+ICM` | **`+64.62`** (`10/10`) | — | **`+66.21`** (`5/5`) | — | `59.0–65.5 MiB` |
| **2D Torus `256²`** (`5.5 s`) | 65,536 | Katzgraber Adaptive `PT+ICM` | **`+645.70`** (`10/10`) | **`+457.28`** (`5/5`) | **`+724.64`** (`5/5`) | **`+472.99`** (`5/5`) | `123.5–130.6 MiB` |
| **2D Torus `512²`** (`10.0 s`) | 262,144 | Pure Native CUDA `dSB` | **`+1,763.96`** (`10/10`) | **`+1,705.81`** (`5/5`) | **`+1,930.55`** (`5/5`) | **`+1,781.70`** (`5/5`) | `402.0–406.4 MiB` |
| **3D Cubic `64³`** (`12.0 s`, NP-hard)\*\* | 262,144 | Pure Native CUDA `dSB` | **`+93.13`** (`+0.021%`, `10/10`) | — | — | — | `430.7 MiB` |
| **2D Torus `1024²`** (`16.0 s`) | **1,048,576** | Pure Native CUDA `dSB` | **`+5,840.05`** (`10/10`) | **`+4,955.48`** (`5/5`) | **`+5,759.24`** (`5/5`) | **`+5,746.63`** (`5/5`) | **`1,027–1,059 MiB`** |
| **2D Torus `2048²`** (`30.0 s`, 1 seed) | **4,194,304** | Pure Native CUDA `dSB` | — | — | **`+11,754.63`** (`7/7` calls, `0.33 s` RG) | — | **`3,039 MiB` (`2.97 GiB`)** |

*\*At a tighter `5.5 s` budget on 3D `30³`, `GPU-4L-RG` won `8/10` (`+19.58 ± 31.16`, $p = 0.042$); at `15.0 s`, RG overhead amortized to `4.7%` (`0.71 s`) and gain more than tripled to `+64.62` (`10/10`, $p = 0.00098$).*  
*\*\*Honest effect-size disclosure: although 10/10 consistent ($d = 2.08$, $p = 0.00098$), the relative gain on short-budget 3D `64³` is small (`+0.021%`, `181/350 = 51.7%` positive RG calls) compared to `+0.43%–0.53%` (`218/218 = 100%` positive calls at `1024²`).*

### 4. Non-Planar NP-Hard 3D Exact Tile-Planted Spin Glasses vs Exact Solvers & 1-Level Ablation
- **Vs Exact Solvers (`HiGHS` MILP & 16-Thread `OR-Tools CP-SAT`):** Native CUDA `4L-RG` solved all 5/5 non-planar 3D exact tile-planted instances ($n = 512\text{–}13,824$) to certified `0.000%` global optimum in **`0.03–0.33 s`** (`2.73×–5.14×` faster than Native CUDA `PT+ICM`), whereas HiGHS (`gap = 264` to `31,196`) and 16-thread CP-SAT (`gap = 102` to `4,552`) timed out on all 5 at `15–29 s`.
- **Causal Depth Ablation (`4L-RG` vs single-level `1L-MDR`):** On hard 2D tile-planted $p_{C2}=0.65$ (`tile_96²` $n=9,216$ & `tile_128²` $n=16,384$), `4L-RG` solved exact `0.000%` in `4.76 s` and `4.45–9.45 s` while `1L-MDR` failed at `35–45 s` (`gap = 54, 118`). At $n = 65,536$, `4L-RG` beat `1L-MDR` by **`+806` to `+982`** energy units.

---

## Quickstart (3 Commands on Any NVIDIA GPU — Linux or Windows)

```bash
pip install -r requirements.txt

# 1. Verify exact monotonicity, connectivity, & 2D/3D tile-planted optimality on CPU/GPU (~3 s)
python -m unittest test_verify.py -v

# 2. Reproduce Stanford G-set + 3D exact tile-planted (~90 s, auto-downloads G-set from Stanford)
python reproduce.py --suite quick

# 3. Reproduce Katzgraber (2006) adaptive PT+ICM & 1,048,576-spin full-GPU suites
python reproduce.py --suite katzgraber
python reproduce.py --suite million

# 4. Full suite: all 12 Stanford G-set (G11..G81), NP-hard 3D, Katzgraber PT, & 1M-spin scaling
python reproduce.py --suite full
```

*(In-memory NVRTC compiles native CUDA C++ PTX automatically on Linux/Windows whenever `libnvrtc` / `nvrtc64` is available; otherwise `rg_ising` transparently falls back to PyTorch sparse GPU kernels and logs the backend used.)*

---

## Honest Limitations & Known Failure Modes

We explicitly document where `4L-RG` does **not** help:
- **Dense all-to-all Sherrington–Kirkpatrick (SK) spin glasses:** Zero macro-domain gains (matches `dSB` within `0.01%`).
- **Random 3-SAT at the phase transition ($\alpha = 4.26$):** Higher-order 3-SAT `MDR` yielded `0/12` wins due to expander hypergraph non-locality.
- **Random 3-regular expander Max-Cut ($n \ge 4,096$):** `dSB+4L-RG` loses to Native CUDA `PT+ICM` (expander topology destroys spatial domains), though `PT+4L-RG` remains competitive (`+3.0` at $n=8,192$).
- **Short-budget 3D `64³` ($n = 262,144$):** While `10/10` consistent ($p = 0.00098$), the relative gain (`+0.021%`, `51.7%` positive RG call rate) is practically small compared to 2D and Chimera geometries.
- **Commercial MIP solvers & external third-party reproduction:** Commercial Gurobi/CPLEX, datacenter HBM GPUs (A100/H100), and **independent third-party reproduction** remain open for community verification. *(Thermodynamic-length Katzgraber 2006 adaptive GPU `PT+ICM` and 3-generation Ampere/Ada/Blackwell Linux/Windows verification are now included in Section 3 above.)*

## Prior Art Attribution
`4L-RG` builds directly on established foundations and does not claim them as new:
- Houdayer & Martin (1999), *Renormalization for Discrete Optimization*, Phys. Rev. Lett. 83, 1030.
- Hartmann (2001), *Cluster-Exact Approximation*, Phys. Rev. E 63, 016706.
- Houdayer (2001) & Zhu, Ochoa, Katzgraber (2015), *Isoenergetic Cluster Moves & PT+ICM*.
- Goto et al. (2021), *High-performance combinatorial optimization based on classical mechanics*, Science Advances 7, eabe7953.
- Perera, Hamze, Raymond, Vandelli, Novotny, Katzgraber (2020), *Computational hardness of spin-glass problems with tile-planted solutions*, Phys. Rev. E 101, 023316.

## Clean-Room Replication
See [PAPER_SPEC.md](PAPER_SPEC.md) for the complete mathematical specification, monotonicity proof, and 3D edge-disjoint cube-tiling derivation — everything required to reimplement `4L-RG` from scratch without inspecting `rg_ising/`.

## Citation

If you use this software or benchmark results, please cite the published Zenodo preprint:

```bibtex
@misc{aleman2026sparse4lrg,
  author       = {Christopher Aleman},
  title        = {Sparse Real-Space Domain Renormalization for GPU Ising Optimization: Shiloach--Vishkin Coarsening, Adaptive Parallel Tempering, and Million-Spin Scaling},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24962918},
  url          = {https://doi.org/10.5281/zenodo.24962918}
}
```

## License
MIT License — see [LICENSE](LICENSE).
