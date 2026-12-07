# Axyndra RG-Ising (`4L-RG`)

[![DOI](https://zenodo.org/badge/github/1487565918.svg)](https://doi.org/10.5281/zenodo.24957788)

**Multi-Level Recursive Real-Space Domain Renormalization for GPU Ising / QUBO Optimization**

*Axyndra Research — Project Q-Genesis (Independent External Replication Release)*

`4L-RG` is a pure $O(n\Delta)$ sparse, engine-agnostic collective tunneling operator that accelerates **both** GPU Discrete Simulated Bifurcation (`dSB`, Goto et al. 2021) **and** native CUDA C++ 128-replica Parallel Tempering with Houdayer Isoenergetic Cluster Moves (`PT+ICM`, Houdayer 2001; Zhu et al. 2015) across spatially structured and modular frustrated spin glasses up to **$n = 65,536$ spins** in `< 380 MB` VRAM.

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

### 3. Non-Planar NP-Hard 3D Exact Tile-Planted Spin Glasses vs Exact Solvers & 1-Level Ablation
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

# 3. Full suite: all 12 Stanford G-set (G11..G81), NP-hard 3D, and n=65,536 scaling
python reproduce.py --suite full
```

*(In-memory NVRTC compiles native CUDA C++ PTX automatically on Linux/Windows whenever `libnvrtc` / `nvrtc64` is available; otherwise `rg_ising` transparently falls back to PyTorch sparse GPU kernels and logs the backend used.)*

---

## Honest Limitations & Known Failure Modes

We explicitly document where `4L-RG` does **not** help:
- **Dense all-to-all Sherrington–Kirkpatrick (SK) spin glasses:** Zero macro-domain gains (matches `dSB` within `0.01%`).
- **Random 3-SAT at the phase transition ($\alpha = 4.26$):** Higher-order 3-SAT `MDR` yielded `0/12` wins due to expander hypergraph non-locality.
- **Random 3-regular expander Max-Cut ($n \ge 4,096$):** `dSB+4L-RG` loses to Native CUDA `PT+ICM` (expander topology destroys spatial domains), though `PT+4L-RG` remains competitive (`+3.0` at $n=8,192$).
- **Commercial MIP solvers & adaptive PT ladders:** Commercial Gurobi/CPLEX and Katzgraber (2006) adaptive swap-rate temperature schedules remain open comparisons for future community testing.

## Prior Art Attribution
`4L-RG` builds directly on established foundations and does not claim them as new:
- Houdayer & Martin (1999), *Renormalization for Discrete Optimization*, Phys. Rev. Lett. 83, 1030.
- Hartmann (2001), *Cluster-Exact Approximation*, Phys. Rev. E 63, 016706.
- Houdayer (2001) & Zhu, Ochoa, Katzgraber (2015), *Isoenergetic Cluster Moves & PT+ICM*.
- Goto et al. (2021), *High-performance combinatorial optimization based on classical mechanics*, Science Advances 7, eabe7953.
- Perera, Hamze, Raymond, Vandelli, Novotny, Katzgraber (2020), *Computational hardness of spin-glass problems with tile-planted solutions*, Phys. Rev. E 101, 023316.

## Clean-Room Replication
See [PAPER_SPEC.md](PAPER_SPEC.md) for the complete mathematical specification, monotonicity proof, and 3D edge-disjoint cube-tiling derivation — everything required to reimplement `4L-RG` from scratch without inspecting `rg_ising/`.

## License
MIT License — see [LICENSE](LICENSE).
