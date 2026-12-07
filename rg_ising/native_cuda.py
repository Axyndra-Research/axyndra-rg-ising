"""Cross-platform (Linux & Windows) in-memory NVRTC CUDA C++ PTX kernels
for site-major (n, R) Graph-Colored Metropolis PT+ICM and Sparse dSB.

Auto-discovers libnvrtc / nvrtc64 and libcuda / nvcuda across CUDA 11/12/13 and PyTorch's
bundled libraries; returns None cleanly if NVRTC is unavailable so solvers fall back to PyTorch.
"""

from __future__ import annotations

import ctypes
import glob
import os
from pathlib import Path
import sys
from typing import Any

import torch

CUDA_SOURCE = r"""
extern "C" {

__device__ __forceinline__ float rand_u01(unsigned int &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (float)(state & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__global__ void pt_color_sweep_kernel(
    float* __restrict__ spins,
    const int* __restrict__ color_nodes,
    const int* __restrict__ nbr_idx,
    const float* __restrict__ nbr_w,
    const float* __restrict__ betas,
    unsigned int* __restrict__ rng_state,
    int C_len,
    int R,
    int max_deg
) {
    int c_i = blockIdx.x;
    int r = blockIdx.y * blockDim.x + threadIdx.x;
    if (c_i >= C_len || r >= R) return;

    int u = color_nodes[c_i];
    int idx_ur = u * R + r;
    float su = spins[idx_ur];

    float loc_h = 0.0f;
    int base_nb = u * max_deg;
    #pragma unroll 8
    for (int d = 0; d < max_deg; ++d) {
        float w = nbr_w[base_nb + d];
        if (w != 0.0f) {
            int v = nbr_idx[base_nb + d];
            loc_h += w * spins[v * R + r];
        }
    }

    float delta = -2.0f * su * loc_h;
    if (delta >= 0.0f) {
        spins[idx_ur] = -su;
    } else {
        unsigned int st = rng_state[idx_ur];
        float u_rand = rand_u01(st);
        rng_state[idx_ur] = st;
        if (u_rand < __expf(betas[r] * delta)) {
            spins[idx_ur] = -su;
        }
    }
}

__global__ void sparse_dsb_step_kernel(
    float* __restrict__ x,
    float* __restrict__ y,
    const float* __restrict__ s_in,
    float* __restrict__ s_out,
    const int* __restrict__ nbr_idx,
    const float* __restrict__ nbr_w,
    int n,
    int B,
    int max_deg,
    float one_minus_at,
    float c0
) {
    int u = blockIdx.x;
    int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (u >= n || b >= B) return;

    float coupling = 0.0f;
    int base_nb = u * max_deg;
    #pragma unroll 8
    for (int d = 0; d < max_deg; ++d) {
        float w = nbr_w[base_nb + d];
        if (w != 0.0f) {
            int v = nbr_idx[base_nb + d];
            coupling += w * s_in[v * B + b];
        }
    }

    int idx = u * B + b;
    float xv = x[idx];
    float yv = y[idx];
    yv = yv - one_minus_at * xv + c0 * coupling;
    xv = xv + yv;
    if (xv > 1.0f) {
        xv = 1.0f;
        yv = 0.0f;
    } else if (xv < -1.0f) {
        xv = -1.0f;
        yv = 0.0f;
    }
    x[idx] = xv;
    y[idx] = yv;
    s_out[idx] = (xv >= 0.0f) ? 1.0f : -1.0f;
}

__global__ void sparse_energy_kernel(
    const float* __restrict__ spins,
    const int* __restrict__ nbr_idx,
    const float* __restrict__ nbr_w,
    float* __restrict__ energies,
    int n,
    int B,
    int max_deg
) {
    int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int u_start = blockIdx.x * 32;
    int u_end = u_start + 32;
    if (u_end > n) u_end = n;

    float acc = 0.0f;
    for (int u = u_start; u < u_end; ++u) {
        float su = spins[u * B + b];
        float loc = 0.0f;
        int base_nb = u * max_deg;
        #pragma unroll 8
        for (int d = 0; d < max_deg; ++d) {
            float w = nbr_w[base_nb + d];
            if (w != 0.0f) {
                int v = nbr_idx[base_nb + d];
                loc += w * spins[v * B + b];
            }
        }
        acc += 0.5f * su * loc;
    }
    atomicAdd(&energies[b], acc);
}

__global__ void cc_init_sig_kernel(
    const float* __restrict__ rel_Kn,
    unsigned int* __restrict__ sig,
    int* __restrict__ parent,
    int K,
    int n
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    unsigned int s = 0u;
    for (int k = 1; k < K; ++k) {
        if (rel_Kn[k * n + u] < 0.0f) {
            s |= (1u << (k - 1));
        }
    }
    sig[u] = s;
    parent[u] = u;
}

__global__ void cc_hook_csr_kernel(
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const unsigned int* __restrict__ sig,
    int* __restrict__ parent,
    int* __restrict__ changed,
    int n
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    unsigned int su = sig[u];
    int p0 = indptr[u];
    int p1 = indptr[u + 1];
    int ru = parent[u];
    while (parent[ru] != ru) ru = parent[ru];
    int local_changed = 0;
    for (int p = p0; p < p1; ++p) {
        int v = indices[p];
        if (sig[v] != su) continue;
        int rv = parent[v];
        while (parent[rv] != rv) rv = parent[rv];
        if (ru != rv) {
            int hi = (ru > rv) ? ru : rv;
            int lo = (ru < rv) ? ru : rv;
            int old = atomicMin(&parent[hi], lo);
            if (old > lo) local_changed = 1;
            ru = lo;
        }
    }
    if (local_changed) *changed = 1;
}

__global__ void cc_compress_kernel(
    int* __restrict__ parent,
    int n
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int r = parent[u];
    while (parent[r] != r) r = parent[r];
    parent[u] = r;
}

__global__ void absorb_frontier_csr_kernel(
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const int* __restrict__ dom_in,
    int* __restrict__ dom_out,
    int* __restrict__ changed,
    int n
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int cur = dom_in[u];
    if (cur >= 0) {
        dom_out[u] = cur;
        return;
    }
    int best = 2147483647;
    int p0 = indptr[u];
    int p1 = indptr[u + 1];
    for (int p = p0; p < p1; ++p) {
        int d = dom_in[indices[p]];
        if (d >= 0 && d < best) best = d;
    }
    if (best < 2147483647) {
        dom_out[u] = best;
        *changed = 1;
    } else {
        dom_out[u] = -1;
    }
}

} // extern "C"
"""


def _find_nvrtc_and_cuda():
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    cuda_path = os.environ.get("CUDA_PATH", "")
    candidates_nvrtc: list[str] = []

    if sys.platform.startswith("win"):
        patterns = [
            str(torch_lib / "nvrtc64_*.dll"),
            str(Path(cuda_path) / "bin" / "x64" / "nvrtc64_*.dll") if cuda_path else "",
            str(Path(cuda_path) / "bin" / "nvrtc64_*.dll") if cuda_path else "",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\nvrtc64_*.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\nvrtc64_*.dll",
        ]
        for pat in patterns:
            if pat:
                candidates_nvrtc.extend(sorted(glob.glob(pat), reverse=True))
        cuda_names = ["nvcuda.dll"]
    else:
        patterns = [
            str(torch_lib / "libnvrtc.so*"),
            str(Path(cuda_path) / "lib64" / "libnvrtc.so*") if cuda_path else "",
            "/usr/local/cuda/lib64/libnvrtc.so*",
            "/usr/lib/x86_64-linux-gnu/libnvrtc.so*",
        ]
        for pat in patterns:
            if pat:
                candidates_nvrtc.extend(sorted(glob.glob(pat), reverse=True))
        candidates_nvrtc.extend(["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"])
        cuda_names = ["libcuda.so.1", "libcuda.so"]

    nvrtc_dll = None
    for p in candidates_nvrtc:
        try:
            nvrtc_dll = ctypes.CDLL(p)
            break
        except OSError:
            continue

    cuda_dll = None
    for c in cuda_names:
        try:
            cuda_dll = ctypes.CDLL(c)
            break
        except OSError:
            continue

    return nvrtc_dll, cuda_dll


class NativeCudaKernels:
    """In-memory NVRTC-compiled native CUDA C++ kernels launched on PyTorch's active stream."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        torch.cuda.set_device(device)
        _ = torch.zeros(1, device=device)

        nvrtc_dll, cuda_dll = _find_nvrtc_and_cuda()
        if nvrtc_dll is None or cuda_dll is None:
            raise RuntimeError("NVRTC or CUDA driver library not found on system")
        self._nvrtc = nvrtc_dll
        self._cuda = cuda_dll

        maj, minor = torch.cuda.get_device_capability(device)
        arch_opt = f"--gpu-architecture=compute_{maj}{minor}".encode("utf-8")
        opts = (ctypes.c_char_p * 2)(arch_opt, b"--use_fast_math")

        prog = ctypes.c_void_p()
        if self._nvrtc.nvrtcCreateProgram(ctypes.byref(prog), CUDA_SOURCE.encode("utf-8"), b"rg_ising.cu", 0, None, None) != 0:
            raise RuntimeError("nvrtcCreateProgram failed")
        if self._nvrtc.nvrtcCompileProgram(prog, 2, opts) != 0:
            log_size = ctypes.c_size_t()
            self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
            buf = ctypes.create_string_buffer(log_size.value)
            self._nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"nvrtcCompileProgram failed:\n{buf.value.decode('utf-8', errors='replace')}")

        ptx_size = ctypes.c_size_t()
        self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
        ptx_buf = ctypes.create_string_buffer(ptx_size.value)
        self._nvrtc.nvrtcGetPTX(prog, ptx_buf)
        self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self._module = ctypes.c_void_p()
        if self._cuda.cuModuleLoadData(ctypes.byref(self._module), ptx_buf) != 0:
            raise RuntimeError("cuModuleLoadData failed")

        self._fn_pt = self._get_func(b"pt_color_sweep_kernel")
        self._fn_dsb = self._get_func(b"sparse_dsb_step_kernel")
        self._fn_energy = self._get_func(b"sparse_energy_kernel")
        self._fn_cc_init = self._get_func(b"cc_init_sig_kernel")
        self._fn_cc_hook = self._get_func(b"cc_hook_csr_kernel")
        self._fn_cc_compress = self._get_func(b"cc_compress_kernel")
        self._fn_absorb = self._get_func(b"absorb_frontier_csr_kernel")
        self.sm_arch = f"sm_{maj}{minor}"

    def _get_func(self, name: bytes) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        if self._cuda.cuModuleGetFunction(ctypes.byref(fn), self._module, name) != 0:
            raise RuntimeError(f"cuModuleGetFunction({name!r}) failed")
        return fn

    def _launch(self, fn: ctypes.c_void_p, grid: tuple[int, int, int], block: tuple[int, int, int], args: list[Any]) -> None:
        c_args = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._cuda.cuLaunchKernel(
            fn,
            ctypes.c_uint(grid[0]), ctypes.c_uint(grid[1]), ctypes.c_uint(grid[2]),
            ctypes.c_uint(block[0]), ctypes.c_uint(block[1]), ctypes.c_uint(block[2]),
            ctypes.c_uint(0), stream, c_args, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed: {rc}")

    def pt_color_sweep(self, spins_nR: torch.Tensor, color_nodes: torch.Tensor, nbr_idx: torch.Tensor, nbr_w: torch.Tensor, betas: torch.Tensor, rng_state: torch.Tensor) -> None:
        C_len, R, max_deg = int(color_nodes.shape[0]), int(spins_nR.shape[1]), int(nbr_idx.shape[1])
        bx = 64
        self._launch(
            self._fn_pt,
            (C_len, (R + bx - 1) // bx, 1),
            (bx, 1, 1),
            [
                ctypes.c_uint64(spins_nR.data_ptr()),
                ctypes.c_uint64(color_nodes.data_ptr()),
                ctypes.c_uint64(nbr_idx.data_ptr()),
                ctypes.c_uint64(nbr_w.data_ptr()),
                ctypes.c_uint64(betas.data_ptr()),
                ctypes.c_uint64(rng_state.data_ptr()),
                ctypes.c_int32(C_len), ctypes.c_int32(R), ctypes.c_int32(max_deg),
            ],
        )

    def sparse_dsb_step(self, x_nB: torch.Tensor, y_nB: torch.Tensor, s_in_nB: torch.Tensor, s_out_nB: torch.Tensor, nbr_idx: torch.Tensor, nbr_w: torch.Tensor, one_minus_at: float, c0: float) -> None:
        n, B, max_deg = int(x_nB.shape[0]), int(x_nB.shape[1]), int(nbr_idx.shape[1])
        bx = 64
        self._launch(
            self._fn_dsb,
            (n, (B + bx - 1) // bx, 1),
            (bx, 1, 1),
            [
                ctypes.c_uint64(x_nB.data_ptr()),
                ctypes.c_uint64(y_nB.data_ptr()),
                ctypes.c_uint64(s_in_nB.data_ptr()),
                ctypes.c_uint64(s_out_nB.data_ptr()),
                ctypes.c_uint64(nbr_idx.data_ptr()),
                ctypes.c_uint64(nbr_w.data_ptr()),
                ctypes.c_int32(n), ctypes.c_int32(B), ctypes.c_int32(max_deg),
                ctypes.c_float(one_minus_at), ctypes.c_float(c0),
            ],
        )

    def sparse_energy(self, spins_nB: torch.Tensor, nbr_idx: torch.Tensor, nbr_w: torch.Tensor, energies_B: torch.Tensor) -> torch.Tensor:
        energies_B.zero_()
        n, B, max_deg = int(spins_nB.shape[0]), int(spins_nB.shape[1]), int(nbr_idx.shape[1])
        bx = 32
        self._launch(
            self._fn_energy,
            ((n + 31) // 32, (B + bx - 1) // bx, 1),
            (bx, 1, 1),
            [
                ctypes.c_uint64(spins_nB.data_ptr()),
                ctypes.c_uint64(nbr_idx.data_ptr()),
                ctypes.c_uint64(nbr_w.data_ptr()),
                ctypes.c_uint64(energies_B.data_ptr()),
                ctypes.c_int32(n), ctypes.c_int32(B), ctypes.c_int32(max_deg),
            ],
        )
        return energies_B

    def cc_init_sig(self, rel_Kn: torch.Tensor, sig: torch.Tensor, parent: torch.Tensor) -> None:
        K, n = int(rel_Kn.shape[0]), int(rel_Kn.shape[1])
        bx = 256
        self._launch(
            self._fn_cc_init,
            ((n + bx - 1) // bx, 1, 1),
            (bx, 1, 1),
            [
                ctypes.c_uint64(rel_Kn.data_ptr()),
                ctypes.c_uint64(sig.data_ptr()),
                ctypes.c_uint64(parent.data_ptr()),
                ctypes.c_int32(K), ctypes.c_int32(n),
            ],
        )

    def cc_hook_csr(self, indptr: torch.Tensor, indices: torch.Tensor, sig: torch.Tensor, parent: torch.Tensor, changed: torch.Tensor, n: int) -> None:
        bx = 256
        self._launch(
            self._fn_cc_hook,
            ((n + bx - 1) // bx, 1, 1),
            (bx, 1, 1),
            [
                ctypes.c_uint64(indptr.data_ptr()),
                ctypes.c_uint64(indices.data_ptr()),
                ctypes.c_uint64(sig.data_ptr()),
                ctypes.c_uint64(parent.data_ptr()),
                ctypes.c_uint64(changed.data_ptr()),
                ctypes.c_int32(n),
            ],
        )

    def cc_compress(self, parent: torch.Tensor, n: int) -> None:
        bx = 256
        self._launch(
            self._fn_cc_compress,
            ((n + bx - 1) // bx, 1, 1),
            (bx, 1, 1),
            [ctypes.c_uint64(parent.data_ptr()), ctypes.c_int32(n)],
        )

    def absorb_frontier_csr(self, indptr: torch.Tensor, indices: torch.Tensor, dom_in: torch.Tensor, dom_out: torch.Tensor, changed: torch.Tensor, n: int) -> None:
        bx = 256
        self._launch(
            self._fn_absorb,
            ((n + bx - 1) // bx, 1, 1),
            (bx, 1, 1),
            [
                ctypes.c_uint64(indptr.data_ptr()),
                ctypes.c_uint64(indices.data_ptr()),
                ctypes.c_uint64(dom_in.data_ptr()),
                ctypes.c_uint64(dom_out.data_ptr()),
                ctypes.c_uint64(changed.data_ptr()),
                ctypes.c_int32(n),
            ],
        )


def try_load_native_kernels(device: torch.device) -> NativeCudaKernels | None:
    try:
        return NativeCudaKernels(device)
    except Exception:
        return None
