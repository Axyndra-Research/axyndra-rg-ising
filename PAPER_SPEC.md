# Mathematical & Algorithmic Specification: `4L-RG` (Clean-Room Replication Guide)

**Axyndra Research — Project Q-Genesis**

This document specifies **4-Level Recursive Real-Space Domain Renormalization (`4L-RG`)** completely from first principles so an independent researcher can reimplement and verify every claim without reading `rg_ising/`.

---

## 1. Problem Formulation

Given an undirected weighted graph $G = (V, E, w)$ with $n = |V|$ vertices and symmetric couplings $J_{uv} = J_{vu} = w_{uv}$ ($J_{uu} = 0$), maximize the classical Ising Hamiltonian:
$$H(s) = \sum_{(u,v) \in E} J_{uv} s_u s_v + \sum_{i \in V} h_i s_i, \quad s \in \{-1, +1\}^n.$$
For weighted Max-Cut with edge weights $w^{\text{cut}}_{uv}$, setting $J_{uv} = -w^{\text{cut}}_{uv}$ and $h = 0$ yields the exact identity:
$$\operatorname{Cut}(s) = \sum_{(u,v) \in E} w^{\text{cut}}_{uv} \frac{1 - s_u s_v}{2} = \frac{1}{2}\left(\sum_{(u,v)\in E} w^{\text{cut}}_{uv} + H(s)\right).$$

---

## 2. Connected $K$-Way Sign-Signature Domain Partition

Let $S_{\text{elite}} = [s^{(0)}, s^{(1)}, \dots, s^{(K-1)}] \in \{-1, +1\}^{K \times n}$ be $K \in \{2,\dots,5\}$ mutually diverse low-energy spin configurations sorted by energy ($s^* = s^{(0)}$ best, pairwise normalized Hamming distance $\ge 2\text{–}3\%$ modulo global $\mathbb{Z}_2$ flip).

1. **Gauge Alignment:** For $k = 1, \dots, K-1$, define $r_{k,i} = s^{(k)}_i s^*_i \in \{-1, +1\}$; if $\sum_{i=0}^{n-1} r_{k,i} < 0$, set $r_k \leftarrow -r_k$.
2. **Signature Bitmask:** Assign each vertex $i \in V$ its $(K-1)$-bit signature:
   $$\sigma_i = \sum_{k=1}^{K-1} \mathbf{1}[r_{k,i} < 0] \, 2^{k-1} \in \{0, \dots, 2^{K-1}-1\}.$$
3. **Graph-Connected Extraction:** Partition $V$ into connected components of the subgraph $G_{\text{same}} = (V, \{(u,v) \in E : \sigma_u = \sigma_v\})$ via $O(n + |E|)$ BFS or Disjoint-Set Union (Union-Find), yielding $m$ domains $d : V \to \{0, \dots, m-1\}$.
4. **Always-Connected Adaptive Hierarchy:** Never collapse spatially disconnected components into global signature buckets. If $m > m_{\text{cap}}$, decrement $K \leftarrow K - 1$ down to $K = 2$ until $m \le m_{\text{cap}}$. If even $K = 2$ yields $m > m_{\text{cap}}$, keep the $m_{\text{cap}}$ largest connected domains as anchors and absorb remaining smaller components into adjacent anchors via multi-source BFS on $G$.

---

## 3. Exact $O(|E|)$ Contraction & Multi-Level Monotonicity Theorem

Define the sparse gauge-indicator projection $P \in \{-1, 0, +1\}^{n \times m}$ by $P_{i, d(i)} = s^*_i$. Any macro-spin assignment $\tau \in \{-1, +1\}^m$ lifts to a physical spin configuration $s(\tau) = P \tau$, i.e. $s_i(\tau) = s^*_i \tau_{d(i)}$.

Partitioning edges $(u, v) \in E$ into intra-domain ($d(u) = d(v)$) and inter-domain ($d(u) \neq d(v)$) sets gives the exact $O(|E|)$ renormalized macro-Hamiltonian without ever forming an $n \times n$ matrix:
$$H(P\tau) = E_{\text{intra}} + \sum_{0 \le a < b < m} \tilde{J}_{ab} \tau_a \tau_b + \sum_{a=0}^{m-1} \tilde{h}_a \tau_a,$$
where
$$E_{\text{intra}} = \sum_{\substack{(u,v)\in E \\ d(u)=d(v)}} J_{uv} s^*_u s^*_v, \qquad \tilde{J}_{ab} = \sum_{\substack{(u,v)\in E \\ \{d(u), d(v)\}=\{a,b\}}} J_{uv} s^*_u s^*_v, \qquad \tilde{h}_a = \sum_{i : d(i)=a} h_i s^*_i.$$

**Theorem (Exact Monotonicity):** For $\tau = \mathbf{1}_m$, $s(\mathbf{1}_m) = s^*$ identically, so $H_{\text{renorm}}(\mathbf{1}_m) = H(s^*)$. Optimizing $H_{\text{renorm}}(\tau)$ with $\mathbf{1}_m$ explicitly retained in the candidate set guarantees $H(s(\tau^*)) \ge H(s^*)$ at every renormalization level.

---

## 4. Recursive 4-Level Real-Space Renormalization Group (`4L-RG`)

Given level $\ell \in \{0, 1, 2, 3\}$ with graph $G^{(\ell)}$ of size $n_\ell$ and elite set $S^{(\ell)}$:
1. Set cap $m_{\text{cap}} = 384$ if $\ell = \ell_{\max}$ (3), else $m_{\text{cap}} = 2048$.
2. Partition $G^{(\ell)}$ into $m$ connected domains and contract to $G^{(\ell+1)}$ in $O(|E_\ell|)$.
3. **Base Case ($m \le 16$):** Exhaustively evaluate all $2^m \le 65,536$ macro-states on GPU.
4. **Medium / Leaf Case ($16 < m \le 384$ or $\ell = \ell_{\max}$):** Run batched sparse `dSB` ($B = 64$, $160$ steps, trajectory 0 anchored at $\tau = \mathbf{1}_m$) + exact greedy 1-flip polish on $G^{(\ell+1)}$.
5. **Recursive RG Case ($m > 384$ and $\ell < \ell_{\max}$):** Run batched sparse `dSB` ($B = 96$, $240$ steps, trajectory 0 anchored at $\tau = \mathbf{1}_m$) + polish on $G^{(\ell+1)}$ to extract up to $K = 5$ diverse macro-elites, then **recurse to level $\ell + 1$**.
6. **Lift & Boundary Polish:** Lift $\tau^*$ to $s_{\text{lifted}} = s^* \odot \tau^*[d]$, run 12 passes of $O(\Delta)$ sparse 1-flip boundary polish on $G^{(\ell)}$, and verify exact FP64 monotonicity $H(s_{\text{out}}) \ge H(s^*)$.

**Engine-Agnostic Coupling (`PT+4L-RG`):** Periodically (every `1.5–1.8 s`), extract the top 12 cold replicas across both chains of a 128-replica (64-temperature) graph-colored GPU PT+ICM solver, sparse-polish them into a rolling top-40 elite pool, invoke `4L-RG` on the top 5 diverse elites, and inject any strictly improving state into the coldest replica of chain 0 (leaving chain 1 diverse).

---

## 5. Non-Planar NP-Hard 3D Certified Exact Tile-Planted Construction

On an even-$L$ periodic 3D cubic torus ($n = L^3$, $|E| = 3L^3$, proven NP-hard by Barahona 1982):
- Anchor $2\times 2\times 2$ cubes at all $(x, y, z)$ with $x \equiv y \equiv z \pmod 2$. There are exactly $L^3 / 4$ cubes, and every single edge of the 3D torus belongs to **exactly one** cube ($12 \cdot L^3/4 = 3L^3$).
- Draw a hidden ground state $s^* \in \{-1, +1\}^n$. On each 12-edge cube, place 3 negative bonds ($-1$, one per axis $x, y, z$, frustrating 4–6 faces), 3 strong positive bonds ($+2$), and 6 unit positive bonds ($+1$), verified by exact $2^8 = 256$ enumeration so that $\mathbf{1}_8$ achieves the exact global maximum $E_{\max}(\text{cube}) = 3(-1) + 3(+2) + 6(+1) = +9$.
- Gauge-transform every edge by $J_{uv} = w_{uv} s^*_u s^*_v$. Because the cubes are edge-disjoint and $s^*$ achieves the exact upper bound on every cube simultaneously, $E^* = \sum_{\text{cubes}} E_{\max}(\text{cube})$ is 100% mathematically certified.

---

## 6. Full-GPU Lock-Free Shiloach–Vishkin Coarsening (`GPU-4L-RG`)

To eliminate CPU BFS and host-device spin transfers at $n \ge 65,536$:
1. **Signature & Parent Init (`cc_init_sig_kernel`):** One thread per spin computes the $(K-1)$-bit signature $\sigma_u \in \mathbb{Z}_{\ge 0}$ directly in GPU memory and sets `parent[u] = u`.
2. **Lock-Free CSR Hooking (`cc_hook_csr_kernel`):** Each thread traverses CSR neighbors $v \in N(u)$ with $\sigma_v = \sigma_u$, finds roots $r_u, r_v$, and executes `atomicMin(&parent[max(r_u, r_v)], min(r_u, r_v))`. Strict downward monotonicity guarantees cycle-free convergence to canonical minimum-ID roots, producing a partition bijectively identical to CPU BFS/DFS.
3. **Full Pointer-Jumping Compression (`cc_compress_kernel`):** Compresses every vertex directly to its root after each hook sweep until `changed == 0` (typically 4–6 sweeps).
4. **GPU Frontier Absorption (`absorb_frontier_csr_kernel`):** Whenever $m > m_{\text{cap}}$, the $m_{\text{cap}}$ largest domains are marked as anchors and unassigned vertices absorb the minimum-ID assigned neighbor label in synchronous double-buffered CSR waves.
5. **Exact FP64 GPU Contraction:** Edge energies $w_{uv} s^*_u s^*_v$ are summed in `float64` via `torch.unique` + `scatter_add_` on undirected keys `min(d_u, d_v) * m + max(d_u, d_v)`, scaling to $n = 1,048,576$ spins in `1.03 GiB` allocated VRAM (`25×–130×` faster than CPU BFS).

---

## 7. Thermodynamic-Length Katzgraber (2006) Adaptive PT+ICM Baseline

At large system sizes ($n = 15\text{k–}65\text{k}$), naive swap-rate clipping $-\log(\operatorname{clip}(p_{\text{acc}}))$ saturates where $p_{\text{acc}} \to 0$ and evacuates cold replicas (documented negative control `Q05-E021`). Instead, we use the exact Predescu (2004) / Katzgraber–Trebst–Huse–Troyer (2006) thermodynamic-length element:
$$dL_i = \sqrt{\max\!\left(\bar{E}_{i+1} - \bar{E}_i,\; \epsilon\right)\,\Delta\beta_i},$$
blended with KTHT labeled up/down walker-flow gradients $\sqrt{\max(f_i - f_{i+1}, 0)}$ whenever round-trip flow is populated, and inverted at uniform quantiles in $\log\beta$ space over 4 initial burn-in epochs (first 25% of wall-clock budget) before freezing the ladder to preserve detailed balance.
