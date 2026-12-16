# Axyndra RG-Ising

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24962918.svg)](https://doi.org/10.5281/zenodo.24962918)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957788.svg)](https://doi.org/10.5281/zenodo.24957788)
[![Version](https://img.shields.io/badge/Version-0.2.0-blue.svg)](rg_ising/__init__.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

Can a solver improve a spin configuration faster by moving groups of spins together? This repository implements four-level real-space domain renormalization (`4L-RG`) for classical Ising and quadratic unconstrained binary optimization (QUBO) problems. It includes GPU solvers, graph generators and a benchmark runner.

[Mathematical specification](PAPER_SPEC.md) · [Reported results](#reported-results) · [Limitations](#where-it-falls-short) · [Q-Genesis papers](https://github.com/Axyndra-Research/axyndra-papers) · [Project overview](https://axyndra-research.org/q-genesis/)

## Start with one graph

Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform in a Python environment. Use a CUDA build for the GPU benchmarks. Run the checks from the project root.

```sh
git clone https://github.com/Axyndra-Research/axyndra-rg-ising.git
cd axyndra-rg-ising
python -m pip install -r requirements.txt
python -m unittest test_verify.py -v
```

The [unit tests](test_verify.py) include CPU checks for graph contraction, connectivity and instances with known optima. The native GPU checks skip when CUDA or NVRTC is unavailable.

On a CUDA GPU, try one Stanford G-set instance. The [loader](rg_ising/graph.py) downloads missing graphs into `data/gset/`.

```sh
python reproduce.py --suite smoke --seed 2026 --out g11-2026.json
```

Inspect the three cut values in `gset[0]`. Higher is better. The reference for G11 is 564. This run checks the installation and records the GPU, backend and scores. It cannot establish a general speed advantage.

## Choose a comparison

Use the following suite names with [`reproduce.py`](reproduce.py). Give each run a distinct output path. For example, `python reproduce.py --suite 3d --seed 2027 --out 3d-2027.json` tests generated instances without downloading G-set graphs.

| Suite | What it runs |
| --- | --- |
| `quick` | Five G-set graphs and the 3D suite. The JSON retains only the first 3D row. |
| `gset` | All 12 selected G-set graphs, from 800 to 20,000 vertices |
| `3d` | Two tile-planted instances with known optima and a 30³ cubic spin glass |
| `scale65k` | Single-level and four-level variants on Chimera and a 256² torus |
| `katzgraber` | Static PT, adaptive PT and adaptive PT with coarsening |
| `million` | Three scaling tests, up to a 1,048,576-spin torus |
| `full` | G-set, 3D and scale tests, plus the last two suites when native kernels load |

The runner requires CUDA. It can fall back to PyTorch sparse kernels for some suites. Explicitly requesting `katzgraber` or `million` requires native CUDA kernels compiled with NVRTC. Check the backend recorded in the JSON before comparing timings.

**Share a replication.** Include the command, seed, commit, OS, GPU, driver, PyTorch version and result JSON in a [GitHub issue](https://github.com/Axyndra-Research/axyndra-rg-ising/issues). Record the seed separately because the runner does not include it in the JSON. We welcome unsuccessful runs and counterexamples.

## How the solver works

The solver finds connected groups of spins that behave consistently across candidate solutions. It contracts each group into one variable, searches the smaller graph, then checks the resulting move against the original objective. The [mathematical specification](PAPER_SPEC.md) gives the construction and acceptance rule for independent implementations. Accepting only improvements does not guarantee a global optimum.

| Component | Role |
| --- | --- |
| [4L-RG-v2](rg_ising/gpu_rg.py) | Limits the size of merged domains and filters bonds before graph contraction. |
| [CorrCore, CorrBridge and CorrTunnel](rg_ising/corr_tunnel.py) | Use correlations between candidate solutions to group spins, including on graphs without a regular lattice. |
| [AEGSelfGate](rg_ising/aeg.py) | Tracks the cost and benefit of grouping, then returns the remaining time to the baseline when progress stalls. |
| [Rewiring](rg_ising/rewiring.py) | Changes connectivity while preserving degrees and the collection of coupling weights. |

For a common API covering Ising, portfolio and context packing, network design and Steiner packing, see [axyndra-opt](https://github.com/Axyndra-Research/axyndra-opt). The [paper index](https://github.com/Axyndra-Research/axyndra-papers) connects the studies to the QOBLIB submissions [#109](https://github.com/ZIB-AOPT/QOBLIB/pull/109), [#110](https://github.com/ZIB-AOPT/QOBLIB/pull/110) and [#111](https://github.com/ZIB-AOPT/QOBLIB/pull/111).

## Reported results

Axyndra ran the following experiments internally. The tables summarize historical runs across different solver versions. The runner above covers selected comparisons. Independent replication is welcome.

**What changed in v0.2.0?** In a five-seed 64³ cubic experiment, the mean improvement over discrete simulated bifurcation (dSB) rose from 0.020% with v1 to 0.588% with v2. The reported 29.3× ratio measures the size of the objective gain. Both versions had 12 seconds per run. In a separate [study of graph structure](https://doi.org/10.5281/zenodo.24985384), correlation-based variants improved on v2 across seven tested expander and barrier panels. Strong external fields and dense objectives behaved differently.

### Stanford G-set Max-Cut

The three solvers used the same per-graph time budget of 3–12 seconds on an RTX 4090. PT+ICM combines parallel tempering and isoenergetic cluster moves. The reference values come from the [benchmark script](reproduce.py). A match to a reference is distinct from a proof of optimality.

| Graph | Vertices | Reference | PT+ICM | dSB + 4L-RG | PT + 4L-RG | Gap to reference¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G11 | 800 | 564 | 564 | 564 | 564 | 0 |
| G14 | 800 | 3,064 | 3,062 | 3,061 | 3,062 | 2 |
| G22 | 2,000 | 13,359 | 13,358 | 13,358 | 13,358 | 1 |
| G32 | 2,000 | 1,410 | 1,410 | 1,410 | 1,410 | 0 |
| G35 | 2,000 | 7,687 | 7,680 | 7,660 | 7,677 | 10 |
| G48 | 3,000 | 6,000 | 6,000 | 6,000 | 6,000 | 0 |
| G55 | 5,000 | 10,294 | 10,291 | 10,280 | 10,291 | 3 |
| G62 | 7,000 | 4,870 | 4,858 | 4,866 | 4,868 | 2 |
| G65 | 8,000 | 5,562 | 5,548 | 5,558 | 5,560 | 2 |
| G72 | 10,000 | 7,008 | 6,984 | 6,996 | 6,988 | 12 |
| G77 | 14,000 | 9,940 | 9,904 | 9,930 | 9,926 | 10 |
| G81 | 20,000 | 14,060 | 14,002 | 14,038 | 14,004 | 22 |

¹ Reference cut minus the better of the two 4L-RG cuts.

On G62, adding coarsening to PT increased the cut by 10. On G35, the baseline finished three points ahead of PT with coarsening. G77 and G81 exceeded the older comparison values of 9,926 and 14,030 respectively. Both fell short of the references used here.

### Time to reach a target

The RTX 4090 runs used the same native PT+ICM kernels for both methods. The timings include coarsening. The ratios are reported by the authors and the times are rounded. The torus comparison gives only a lower bound because the control did not reach the target.

| Test case | Spins | Target | PT + 4L-RG | PT+ICM | Reported ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3D Edwards–Anderson 30³ | 27,000 | 45,631.74 | 10.2 s | 37.1 s | 3.66× |
| Chimera 44×44 | 15,488 | 25,816.27 | 6.0 s | 52.7 s | 8.77× |
| 2D torus 256² | 65,536 | 85,976.60 | 10.2 s | Target missed at 100.1 s | >9.80× |

Across ten paired comparisons on 3D 20³ and Chimera 32², PT with coarsening won eight (reported Wilcoxon p = 0.0098). It won all five Chimera comparisons.

### Scaling across four GPUs

Each device column gives the mean gain in objective value over the stated control. The first six rows use 10 seeds on RTX 4090 and five each on RTX 4060 Laptop, RTX 3090 and GB10 where tested. A dash indicates no reported result. Across the first six rows, the authors recorded positive gains in 125 paired runs. The last row is a separate single-seed experiment on an RTX 3090. All seven coarsening calls in that run improved the objective, using 0.33 seconds in total. The `million` suite stops at 1,048,576 spins.

| Instance | Time | Control | RTX 4090 | RTX 4060 | RTX 3090 | GB10 | Peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Chimera 44×44 | 4.5 s | Adaptive PT | +126.76 | +130.52 | +116.73 | +108.35 | 42.8–43.5 |
| 3D Cubic 30³ | 15.0 s | Adaptive PT | +64.62 | — | +66.21 | — | 59.0–65.5 |
| 2D Torus 256² | 5.5 s | Adaptive PT | +645.70 | +457.28 | +724.64 | +472.99 | 123.5–130.6 |
| 2D Torus 512² | 10.0 s | dSB | +1,763.96 | +1,705.81 | +1,930.55 | +1,781.70 | 402.0–406.4 |
| 3D Cubic 64³ | 12.0 s | dSB | +93.13 | — | — | — | 430.7 |
| 2D Torus 1024² | 16.0 s | dSB | +5,840.05 | +4,955.48 | +5,759.24 | +5,746.63 | 1,027–1,059 |
| 2D Torus 2048² | 30.0 s | dSB | — | — | +11,754.63 | — | 3,039 |

On the RTX 4090, the 30³ comparison changed with the time budget. At 5.5 seconds the method won 8/10 runs, with a mean gain of 19.58. At 15 seconds it won 10/10, with a mean gain of 64.62. The 64³ gain in the table is from the earlier method on a separate seed set. Its 10/10 wins amount to a relative gain of just 0.021%.

### Instances with known optima

On five 3D tile-planted instances with 512 to 13,824 spins, 4L-RG reached all five known optima in 0.03–0.33 seconds. HiGHS and 16-thread OR-Tools CP-SAT did not close the gap within the 15–29 second limits used in that comparison. These are specific solver settings and constructed instances.

On the 96² and 128² tile-planted tests with a hard-tile fraction of 0.65, four levels reached the known optima while the single-level control still had gaps of 54 and 118 at its stopping limits. The [first preprint](https://doi.org/10.5281/zenodo.24962918) gives the experimental conditions.

## Where it falls short

- **Dense spin glasses.** On the tested Sherrington–Kirkpatrick instances, grouping delivered no measurable gain over dSB.
- **Random 3-SAT.** The original higher-order method won 0 of 12 tests at a clause-to-variable ratio of 4.26.
- **Random regular graphs.** On the reported 3-regular Max-Cut tests from 4,096 vertices, dSB with the original 4L-RG fell behind native PT+ICM. Later correlation-based tests used different controls.
- **Dense weight rounding.** In four Qwen3.5 weight-rounding conditions with 48 row-level trials each, the adaptive method never improved on coordinate descent. See [Paper 2](https://doi.org/10.5281/zenodo.24985384).
- **Scope.** The tables do not cover commercial MIP solvers or datacenter GPUs such as A100 and H100.

## Related work

The design builds on the following methods. See the [manuscript bibliography](https://github.com/Axyndra-Research/axyndra-papers/blob/main/paper1/references.bib) for full citations.

- Houdayer and Martin, real-space renormalization for discrete optimization (1999), and Hartmann, spin-glass clusters.
- Houdayer (2001) and Zhu, Ochoa and Katzgraber (2015), cluster moves for spin glasses.
- Katzgraber, Trebst, Huse and Troyer (2006), feedback-optimized parallel tempering.
- Goto et al. (2021), discrete simulated bifurcation.
- Perera, Hamze, Raymond, Vandelli, Novotny and Katzgraber (2020), tile-planted spin glasses.

## Citation

Cite the [preprint](https://doi.org/10.5281/zenodo.24962918) for the original study and the [software archive](https://doi.org/10.5281/zenodo.24957788) for the archived release. Include the exact tag or commit used in a new experiment.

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
