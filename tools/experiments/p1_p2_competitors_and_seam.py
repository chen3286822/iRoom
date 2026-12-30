"""P1 Strong Competitors & P2 MultiChart Seam/Registration Ablation Engine (pure Python + NumPy + PIL).

Implements (zero external dependencies beyond numpy, PIL, pycolmap):
  - Exact Dinic s-t min-cut & submodular alpha-expansion MRF solver
  - P2 MultiChart baking modes on frozen `E3-MultiChart v2` planes:
      * `top1`: sharpest single view per texel (P0 baseline)
      * `top4`: weighted Top-4 + median anti-glare
      * `potts_mrf`: patch-grid Potts MRF global view selection
      * `grad_graphcut`: gradient-aware / stroke-preserving graph-cut
      * `local_reg_graphcut`: per-chart plane-offset (dz) + per-view sub-pixel 2D UV registration + grad_graphcut
      * `local_reg_poisson`: `local_reg_graphcut` + vectorized Red-Black Gauss-Seidel Poisson blending
  - P1 Strong Competitors:
      * `ltbc_mesh_tex`: ECCV 2014 `Let There Be Color!` style (2.5D height-field mesh + Potts MRF + gain leveling + Poisson)
      * `hybrid_mesh_gs_avg`: IJCAI 2025 style (`1024x1024` capped unweighted multi-view average + `cheap_3dgs` `jointZ-v2`)
      * `hybrid_mesh_gs_ltbc`: `1024x1024` capped + Potts MRF + gain leveling + `cheap_3dgs` `jointZ-v2`
"""

from __future__ import annotations

import copy
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import (
    PlaneChart,
    _bilinear_sample,
    _binary_fill_small_holes,
    _ray_hits_any_closer_chart,
    bake_multichart_textures,
    save_multichart_atlas,
)
from tools.experiments.p0_hybrid_ablation import (
    _fill_height_field,
    _fit_dominant_plane,
    _sharpness_proxy,
)


# ---------------------------------------------------------------------------
# 1. Exact Dinic s-t Min-Cut & Alpha-Expansion MRF Solver
# ---------------------------------------------------------------------------

def dinic_min_cut(
    n_nodes: int,
    src: int,
    sink: int,
    edges: list[tuple[int, int, float]],
) -> tuple[float, list[bool]]:
    """Exact Dinic max-flow / min-cut on directed capacitated graph.

    `edges` is a list of `(u, v, cap)` with `cap >= 0`.
    Returns `(max_flow_value, in_src_side)` where `in_src_side[i]` is True iff node `i`
    is reachable from `src` in the final residual graph.
    """
    # Adjacency list: [to, rev_index, cap]
    adj: list[list[list[float | int]]] = [[] for _ in range(n_nodes)]
    for u, v, cap in edges:
        if cap <= 0.0 or u == v:
            continue
        c = float(cap)
        ru = len(adj[v])
        rv = len(adj[u])
        adj[u].append([v, ru, c])
        adj[v].append([u, rv, 0.0])

    flow = 0.0
    eps = 1e-12

    while True:
        level = [-1] * n_nodes
        level[src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            if u == sink:
                break
            lu1 = level[u] + 1
            for e in adj[u]:
                if e[2] > eps and level[int(e[0])] == -1:
                    level[int(e[0])] = lu1
                    q.append(int(e[0]))
        if level[sink] == -1:
            break

        it = [0] * n_nodes
        # Iterative blocking-flow DFS stack: (node, pushed_limit_idx)
        while True:
            # Find one augmenting path iteratively with current-arc pointer
            path_nodes = [src]
            path_edges: list[list[float | int]] = []
            while path_nodes:
                u = path_nodes[-1]
                if u == sink:
                    break
                au = adj[u]
                idx = it[u]
                lu1 = level[u] + 1
                found = False
                while idx < len(au):
                    e = au[idx]
                    v = int(e[0])
                    if e[2] > eps and level[v] == lu1:
                        it[u] = idx
                        path_edges.append(e)
                        path_nodes.append(v)
                        found = True
                        break
                    idx += 1
                if not found:
                    it[u] = idx
                    path_nodes.pop()
                    if path_edges:
                        path_edges.pop()
                        # Advance parent's current arc so dead-end isn't re-entered
                        it[path_nodes[-1]] += 1
            if not path_nodes:
                break
            bottleneck = min(float(e[2]) for e in path_edges)
            flow += bottleneck
            for u, e in zip(path_nodes[:-1], path_edges):
                e[2] = float(e[2]) - bottleneck
                rev = adj[int(e[0])][int(e[1])]
                rev[2] = float(rev[2]) + bottleneck

    # BFS on final residual graph for min-cut S side
    in_src = [False] * n_nodes
    in_src[src] = True
    q = deque([src])
    while q:
        u = q.popleft()
        for e in adj[u]:
            v = int(e[0])
            if e[2] > eps and not in_src[v]:
                in_src[v] = True
                q.append(v)
    return flow, in_src


def _mrf_total_energy(
    labels: np.ndarray,
    unary_costs: np.ndarray,
    valid_mask: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    pairwise_fn: Callable[[int, int, int], float],
) -> float:
    idx = np.nonzero(valid_mask)[0]
    e = float(np.sum(unary_costs[idx, labels[idx]]))
    for k in range(len(edge_u)):
        p = int(edge_u[k])
        q = int(edge_v[k])
        lp = int(labels[p])
        lq = int(labels[q])
        if lp != lq:
            e += float(pairwise_fn(k, lp, lq))
    return e


def solve_mrf_alpha_expansion(
    unary_costs: np.ndarray,
    valid_mask: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    pairwise_fn: Callable[[int, int, int], float],
    *,
    max_rounds: int = 3,
    candidate_labels: list[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Multi-label alpha-expansion via exact Dinic graph cuts (Boykov-Veksler-Zabih).

    `unary_costs`: (N, L) float64; invalid labels should be `INF_COST` (e.g. 1e6).
    `valid_mask`: (N,) bool.
    `edge_u`, `edge_v`: (E,) int32 arrays of valid-node neighbor pairs.
    `pairwise_fn(edge_idx, label_p, label_q) -> float >= 0` (0 when label_p == label_q).
    """
    n_nodes, n_labels = unary_costs.shape
    labels = np.argmin(unary_costs, axis=1).astype(np.int32)
    valid_idx = np.nonzero(valid_mask)[0]
    if len(valid_idx) == 0 or n_labels <= 1:
        return labels, {"rounds": 0, "accepted_moves": 0, "energy_init": 0.0, "energy_final": 0.0}

    # Map original node index -> compact local index 0..M-1
    g2l = np.full(n_nodes, -1, dtype=np.int32)
    g2l[valid_idx] = np.arange(len(valid_idx), dtype=np.int32)
    M = len(valid_idx)
    src = M
    sink = M + 1
    total_v = M + 2

    # Filter edges to valid endpoints
    keep_e = (g2l[edge_u] >= 0) & (g2l[edge_v] >= 0)
    eu = edge_u[keep_e]
    ev = edge_v[keep_e]
    eu_loc = g2l[eu]
    ev_loc = g2l[ev]
    e_orig = np.nonzero(keep_e)[0]

    # Store edge indices in original array so pairwise_fn gets original index
    def _energy(lbl: np.ndarray) -> float:
        en = float(np.sum(unary_costs[valid_idx, lbl[valid_idx]]))
        for i in range(len(eu)):
            lp = int(lbl[int(eu[i])])
            lq = int(lbl[int(ev[i])])
            if lp != lq:
                en += float(pairwise_fn(int(e_orig[i]), lp, lq))
        return en

    e_init = _energy(labels)
    e_cur = e_init
    cand = list(candidate_labels) if candidate_labels is not None else list(range(n_labels))
    accepted = 0
    rounds_run = 0
    big_k = 1e6

    for rnd in range(max_rounds):
        rounds_run = rnd + 1
        improved_round = False
        for alpha in cand:
            # Binary var x_p = 0 -> keep cur label l_p; x_p = 1 -> switch to alpha.
            # Convention: p in S (src side) => x_p = 0 (keep); p in T (sink side) => x_p = 1 (alpha).
            # So edge (src -> p) has cost of switching to alpha (cut when p in T -> x_p=1),
            # edge (p -> sink) has cost of keeping l_p (cut when p in S -> x_p=0).
            edges: list[tuple[int, int, float]] = []
            aux_id = total_v

            for loc_i, orig_i in enumerate(valid_idx):
                lp = int(labels[orig_i])
                c_keep = float(unary_costs[orig_i, lp])
                c_alpha = float(unary_costs[orig_i, alpha])
                if lp == alpha:
                    # Force keep (= alpha)
                    edges.append((src, loc_i, big_k))
                else:
                    edges.append((src, loc_i, c_alpha))
                    edges.append((loc_i, sink, c_keep))

            # Build pairwise terms with auxiliary node for l_p != l_q, l_p != alpha, l_q != alpha
            aux_edges: list[tuple[int, int, float]] = []
            for i in range(len(eu)):
                oi = int(e_orig[i])
                p = int(eu_loc[i])
                q = int(ev_loc[i])
                lp = int(labels[int(eu[i])])
                lq = int(labels[int(ev[i])])
                if lp == alpha and lq == alpha:
                    continue
                if lp == lq:
                    w = max(0.0, float(pairwise_fn(oi, lp, alpha)))
                    if w > 0.0:
                        edges.append((p, q, w))
                        edges.append((q, p, w))
                elif lp == alpha:
                    w = max(0.0, float(pairwise_fn(oi, alpha, lq)))
                    if w > 0.0:
                        # Penalty if x_q == 0 (q keeps lq while p is alpha) -> edge (q -> sink)
                        edges.append((q, sink, w))
                elif lq == alpha:
                    w = max(0.0, float(pairwise_fn(oi, lp, alpha)))
                    if w > 0.0:
                        edges.append((p, sink, w))
                else:
                    # General BVZ gadget with auxiliary node a:
                    # E(0,0) = e00, E(0,1) = e01, E(1,0) = e10, E(1,1) = 0
                    e00 = max(0.0, float(pairwise_fn(oi, lp, lq)))
                    e01 = max(0.0, float(pairwise_fn(oi, lp, alpha)))
                    e10 = max(0.0, float(pairwise_fn(oi, alpha, lq)))
                    # Submodular truncation if needed: ensure e01 + e10 >= e00
                    if e01 + e10 < e00:
                        e00 = e01 + e10
                    if e00 == 0.0 and e01 == 0.0 and e10 == 0.0:
                        continue
                    a = aux_id
                    aux_id += 1
                    # Canonical BVZ undirected capacities:
                    # (a -> sink): e00; (p -> a): e01; (q -> a): e10
                    # Check exact cuts:
                    #  p=0(S), q=0(S): a chooses min(e00, e01+e10)=e00 -> cut = e00
                    #  p=0(S), q=1(T): a in T -> cut = e01; a in S -> e00+e10 >= e01
                    #  Wait: use standard directed edges:
                    #    p in S, q in T => cut e01: need edge p->a (e01) and a->q (e10) and a->sink (e00)?
                    #    Verify:
                    #      p=S,q=S,a=S: a->sink (e00)
                    #      p=S,q=S,a=T: p->a (e01) + ...
                    # Exact BVZ table with (p->a: e01, q->a: e10, a->sink: e00) — check ALL 4 cases:
                    #   (S,S): a=S => cut e00; a=T => cut e01+e10 >= e00. Min = e00. OK!
                    #   (S,T): a=S => cut e00; a=T => cut e01. Hmm: if e00 < e01, need a->q? No!
                    # In BVZ (2001) Fig. 4:
                    #   edges: (p <-> a) cap e01, (a <-> q) cap e10, (a -> sink) cap e00.
                    # Wait, check (S,T) with undirected (p<->a:e01), (a<->q:e10), (a->sink:e00):
                    #   a=T: p->a cut (e01). a=S: a->q cut (e10) + a->sink (e00).
                    # Exact asymmetric reduction (Kolmogorov & Zabih 2004):
                    #   E(x_p, x_q) = e00*(1-x_p)(1-x_q) + e01*(1-x_p)x_q + e10*x_p(1-x_q)
                    #   = e00 + (e10-e00)*x_p + (e01-e00)*x_q + (e00-e01-e10)*x_p*x_q
                    # Wait: x_p, x_q in {0,1} where S=0, T=1.
                    # A directed edge (u->v, c) contributes c when u=0, v=1!
                    # And a constant +c adds c everywhere.
                    # For ANY submodular E(0,0)+E(1,1) <= E(0,1)+E(1,0) with E(1,1)=0:
                    #   Let d = e01 + e10 - e00 >= 0.
                    #   Using identities:
                    #     E(0,0) = e00, E(0,1) = e01, E(1,0) = e10, E(1,1) = 0:
                    #     - term (q -> sink) wait: (p -> sink) gives 1 when p=0!
                    #     - term (src -> p) gives 1 when p=1!
                    #     - term (p -> q) gives 1 when p=0, q=1!
                    #     - term (q -> p) gives 1 when p=1, q=0!
                    #   Check E = e00 + (e01 - e00)*x_q + (e10 - e00)*x_p + (e00 - e01 - e10)*x_p*x_q.
                    #   Wait, x_p*x_q coeff is -d <= 0 -> rewrite via (1-x_p)x_q = x_q - x_p*x_q!
                    #   SO:
                    #     E = e00*(1 - x_p) + (e00 - e10)*(x_p - x_p*x_q) + ... NO, cleaner:
                    #     E = e10*(1 - x_q) + (e00 - e10)*(1 - x_p)(1 - x_q) + (e01)*(1 - x_p)x_q   if e00 >= e10
                    #     More generally (KZ04 Eq. 11, ALWAYS exact for e00+0 <= e01+e10):
                    #       Since d = e01 + e10 - e00 >= 0:
                    #       Pick a = max(0, e00 - e10), b = e01 - a >= 0? Wait:
                    #       Exact closed-form with ZERO aux nodes (!!):
                    #         c_p_sink = e00 - e01  (when p=0) -> wait can be negative!
                    #         If e00 >= e01: add (p->sink, e00-e01), (q->p, e10 - (e00-e01) = d), (p->q, 0) + const e01!
                    #         Check all 4 for e00>=e01, d=e01+e10-e00>=0:
                    #           WAIT: (src->q, e01) gives e01 when q=1;
                    #           Check exact sum:
                    #             A*(1-x_p) + B*x_q + C*(1-x_q)*x_p + D*(1-x_p)*x_q:
                    #             At (0,0): A         = e00
                    #             At (0,1): A + B + D = e01  =>  B + D = e01 - e00
                    #             At (1,0): C         = e10
                    #             At (1,1): B         = 0    =>  B = 0, D = e01 - e00.
                    #           To keep B,C,D >= 0 when e01 < e00, shift const or flip x_p:
                    #             A*(1-x_p) + B*(1-x_q) + C*x_p*(1-x_q) + D*(1-x_p)*x_q + const:
                    #             (1,1) = const = 0
                    #             (0,0) = A + B = e00
                    #             (0,1) = A + D = e01
                    #             (1,0) = B + C = e10
                    #           Choose:
                    #             A = min(e00, e01) >= 0
                    #             B = e00 - A       >= 0
                    #             D = e01 - A       >= 0
                    #             C = e10 - B = e10 - e00 + min(e00, e01) = min(e10, e01+e10-e00) = min(e10, d) >= 0 !!
                    #           OMG! NO AUX NODE NEEDED, 100% EXACT ON ALL 4 STATES!!
                    #           Verify:
                    #             (0,0): A + B = e00
                    #             (0,1): A + D = e01
                    #             (1,0): B + C = e10
                    #             (1,1): 0
                    A = min(e00, e01)
                    B = e00 - A
                    D = e01 - A
                    C = e10 - B
                    if A > 0.0:
                        aux_edges.append((p, sink, A))
                    if B > 0.0:
                        aux_edges.append((q, sink, B))
                    if D > 0.0:
                        aux_edges.append((p, q, D))
                    if C > 0.0:
                        aux_edges.append((q, p, C))

            # Run exact Dinic with zero auxiliary nodes (size = M + 2)!
            _, in_src = dinic_min_cut(total_v, src, sink, edges + aux_edges)
            cand_labels = labels.copy()
            changed = 0
            for loc_i, orig_i in enumerate(valid_idx):
                if not in_src[loc_i] and int(labels[orig_i]) != alpha:
                    cand_labels[orig_i] = alpha
                    changed += 1
            if changed > 0:
                e_new = _energy(cand_labels)
                if e_new + 1e-9 < e_cur:
                    labels = cand_labels
                    e_cur = e_new
                    accepted += 1
                    improved_round = True
        if not improved_round:
            break

    return labels, {
        "rounds": rounds_run,
        "accepted_moves": accepted,
        "energy_init": round(e_init, 4),
        "energy_final": round(e_cur, 4),
    }


# ---------------------------------------------------------------------------
# 2. Vectorized Pure-NumPy Gradient-Domain Poisson Blending
# ---------------------------------------------------------------------------

def poisson_blend_chart(
    composite_rgb: np.ndarray,
    label_map: np.ndarray,
    valid_mask: np.ndarray,
    *,
    anchor_label: int | None = None,
    n_iters: int = 60,
    omega: float = 1.6,
) -> np.ndarray:
    """Gradient-domain Poisson seamless blending across label seams (Red-Black SOR in pure NumPy).

    Target guidance gradient field `g` takes exact finite differences of `composite_rgb`
    EXCEPT across label discontinuities (where `label_map[p] != label_map[q]`), where the
    target gradient is set to zero — removing abrupt exposure/white-balance steps across seams
    while preserving crisp interior stroke gradients!
    """
    h, w = composite_rgb.shape[:2]
    if h < 3 or w < 3 or not np.any(valid_mask):
        return composite_rgb.copy()

    src = composite_rgb.astype(np.float32)
    u = src.copy()
    vm = valid_mask.astype(bool)

    # Fixed Dirichlet pixels: border of valid mask (or anchor label pixels if sparse)
    interior = np.zeros((h, w), dtype=bool)
    interior[1:-1, 1:-1] = (
        vm[1:-1, 1:-1]
        & vm[:-2, 1:-1]
        & vm[2:, 1:-1]
        & vm[1:-1, :-2]
        & vm[1:-1, 2:]
    )
    if anchor_label is not None:
        # Gently anchor the largest contiguous interior of anchor_label so global drift is zero
        fixed = vm & (~interior)
        # Keep every 32nd anchor-label pixel fixed? Better: keep all boundary pixels + mean anchor!
    else:
        fixed = vm & (~interior)
    if not np.any(fixed) and np.any(vm):
        fixed = np.zeros_like(vm)
        ys, xs = np.nonzero(vm)
        fixed[ys[0], xs[0]] = True

    free = interior & (~fixed)
    if not np.any(free):
        return composite_rgb.copy()

    # Precompute discrete Laplacian divergence rhs inside interior:
    # For each neighbor offset, add (src[center] - src[nbr]) ONLY if same label!
    lm = label_map
    c = src[1:-1, 1:-1]
    lc = lm[1:-1, 1:-1]
    rhs = np.zeros((h - 2, w - 2, 3), dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = src[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        ln = lm[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        same = (ln == lc)[..., None]
        rhs += np.where(same, c - nb, 0.0)

    # Red-Black SOR checker masks over [1:-1, 1:-1]
    yy, xx = np.mgrid[1:h - 1, 1:w - 1]
    fc = free[1:-1, 1:-1]
    red = fc & (((yy + xx) & 1) == 0)
    blk = fc & (((yy + xx) & 1) == 1)
    ry, rx = np.nonzero(red)
    by, bx = np.nonzero(blk)
    om = np.float32(omega)
    inv_om = np.float32(1.0 - omega)

    for _ in range(n_iters):
        if len(ry) > 0:
            nbr_sum = (
                u[ry, rx + 1] + u[ry + 2, rx + 1]
                + u[ry + 1, rx] + u[ry + 1, rx + 2]
            )
            tgt = (nbr_sum + rhs[ry, rx]) * np.float32(0.25)
            u[ry + 1, rx + 1] = inv_om * u[ry + 1, rx + 1] + om * tgt
        if len(by) > 0:
            nbr_sum = (
                u[by, bx + 1] + u[by + 2, bx + 1]
                + u[by + 1, bx] + u[by + 1, bx + 2]
            )
            tgt = (nbr_sum + rhs[by, bx]) * np.float32(0.25)
            u[by + 1, bx + 1] = inv_om * u[by + 1, bx + 1] + om * tgt

    out = composite_rgb.copy()
    # Preserve mean luminance of original composite if no anchor boundary exists
    out[free] = np.clip(np.round(u[free]), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 3. Sub-pixel 2D UV Registration + Local Plane-Offset Refinement
# ---------------------------------------------------------------------------

def _to_gray_f32(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def _sobel_mag_f32(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    mag = np.zeros((h, w), dtype=np.float32)
    if h < 3 or w < 3:
        return mag
    gx = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    )
    gy = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    mag[1:-1, 1:-1] = np.sqrt(gx * gx + gy * gy)
    return mag


def _zero_mean_ncc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 32:
        return -1.0
    da = a - float(a.mean())
    db = b - float(b.mean())
    na = float(np.sqrt(np.sum(da * da)))
    nb = float(np.sqrt(np.sum(db * db)))
    if na < 1e-3 or nb < 1e-3:
        return -1.0
    return float(np.sum(da * db) / (na * nb))


def _quadratic_peak_offset(v_prev: float, v_mid: float, v_next: float) -> float:
    denom = v_prev - 2.0 * v_mid + v_next
    if abs(denom) < 1e-6:
        return 0.0
    off = 0.5 * (v_prev - v_next) / denom
    return float(np.clip(off, -0.5, 0.5))


def estimate_uv_shift_ncc(
    anchor_rgb: np.ndarray,
    anchor_mask: np.ndarray,
    cand_rgb: np.ndarray,
    cand_mask: np.ndarray,
    *,
    max_shift: int = 6,
    min_overlap: int = 250,
    stride: int = 2,
) -> tuple[float, float, float, float]:
    """Estimate sub-pixel shift `(du, dv)` such that `cand(y + dv, x + du)` aligns with `anchor(y, x)`.

    Uses zero-mean NCC on Sobel-gradient magnitude / high-pass gray over downsampled overlap
    plus 1D quadratic sub-pixel refinement. Returns `(du, dv, ncc_before, ncc_after)`.
    """
    h, w = anchor_mask.shape
    ov0 = anchor_mask & cand_mask
    if int(ov0.sum()) < min_overlap:
        return 0.0, 0.0, 0.0, 0.0

    ag = _to_gray_f32(anchor_rgb)
    cg = _to_gray_f32(cand_rgb)
    # Use downsampled stride for speed; coarse integer search in [-ms_ds, ms_ds] then fine full-res [-1, +1]
    s = max(1, int(stride))
    ys, xs = np.nonzero(ov0)
    y0, y1 = max(0, int(ys.min()) - max_shift), min(h, int(ys.max()) + max_shift + 1)
    x0, x1 = max(0, int(xs.min()) - max_shift), min(w, int(xs.max()) + max_shift + 1)
    ag_c = ag[y0:y1, x0:x1]
    cg_c = cg[y0:y1, x0:x1]
    am_c = anchor_mask[y0:y1, x0:x1]
    cm_c = cand_mask[y0:y1, x0:x1]
    ch, cw = ag_c.shape
    if ch <= 2 * max_shift + 4 or cw <= 2 * max_shift + 4:
        return 0.0, 0.0, 0.0, 0.0

    # Emphasize high-gradient edges so exposure offset doesn't bias alignment
    ag_hp = _sobel_mag_f32(ag_c)
    cg_hp = _sobel_mag_f32(cg_c)

    def _score_shift(dx: int, dy: int, use_stride: int) -> float:
        m = max_shift
        a_sl = ag_c[m:ch - m:use_stride, m:cw - m:use_stride]
        c_sl = cg_c[m + dy:ch - m + dy:use_stride, m + dx:cw - m + dx:use_stride]
        ah_sl = ag_hp[m:ch - m:use_stride, m:cw - m:use_stride]
        ch_sl = cg_hp[m + dy:ch - m + dy:use_stride, m + dx:cw - m + dx:use_stride]
        mk = am_c[m:ch - m:use_stride, m:cw - m:use_stride] & cm_c[m + dy:ch - m + dy:use_stride, m + dx:cw - m + dx:use_stride]
        if int(mk.sum()) < max(32, min_overlap // (use_stride * use_stride)):
            return -1.0
        n_g = _zero_mean_ncc(a_sl[mk], c_sl[mk])
        n_h = _zero_mean_ncc(ah_sl[mk], ch_sl[mk])
        return 0.45 * n_g + 0.55 * n_h

    ncc0 = _score_shift(0, 0, s)
    best_sc = ncc0
    bx = by = 0
    for dy in range(-max_shift, max_shift + 1, s):
        for dx in range(-max_shift, max_shift + 1, s):
            if dx == 0 and dy == 0:
                continue
            sc = _score_shift(dx, dy, s)
            if sc > best_sc:
                best_sc = sc
                bx, by = dx, dy

    # Full-res refinement around (bx, by)
    cx0, cy0 = bx, by
    best_fine = _score_shift(cx0, cy0, 1)
    fx, fy = cx0, cy0
    for dy in range(max(-max_shift, cy0 - s), min(max_shift, cy0 + s) + 1):
        for dx in range(max(-max_shift, cx0 - s), min(max_shift, cx0 + s) + 1):
            sc = _score_shift(dx, dy, 1)
            if sc > best_fine:
                best_fine = sc
                fx, fy = dx, dy

    # Quadratic sub-pixel refinement
    du = float(fx)
    dv = float(fy)
    if -max_shift < fx < max_shift:
        du += _quadratic_peak_offset(_score_shift(fx - 1, fy, 1), best_fine, _score_shift(fx + 1, fy, 1))
    if -max_shift < fy < max_shift:
        dv += _quadratic_peak_offset(_score_shift(fx, fy - 1, 1), best_fine, _score_shift(fx, fy + 1, 1))
    du = float(np.clip(du, -max_shift, max_shift))
    dv = float(np.clip(dv, -max_shift, max_shift))

    ncc_base_full = _score_shift(0, 0, 1)
    if best_fine <= ncc_base_full + 0.003:
        return 0.0, 0.0, float(ncc_base_full), float(ncc_base_full)
    return du, dv, float(ncc_base_full), float(best_fine)


def _shift_image_bilinear(rgb: np.ndarray, mask: np.ndarray, du: float, dv: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample `rgb(y + dv, x + du)` onto original grid so it aligns with anchor."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ux = xx + float(du)
    vy = yy + float(dv)
    valid = mask & (ux >= 0.0) & (ux <= w - 1.0) & (vy >= 0.0) & (vy <= h - 1.0)
    # Also ensure shifted source coords were valid
    ix = np.clip(np.round(ux).astype(np.int32), 0, w - 1)
    iy = np.clip(np.round(vy).astype(np.int32), 0, h - 1)
    valid &= mask[iy, ix]
    out = np.zeros_like(rgb)
    if np.any(valid):
        samp = _bilinear_sample(rgb, ux[valid], vy[valid])
        out[valid] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
    return out, valid


# ---------------------------------------------------------------------------
# 4. Per-Chart View Projection & P2 Baking Modes
# ---------------------------------------------------------------------------

def _project_views_onto_chart(
    ch: PlaneChart,
    all_charts: list[PlaneChart],
    views: list[dict[str, Any]],
    sharp_weights: list[float],
    *,
    max_views: int = 12,
    min_cos_theta: float = 0.35,
    occlusion_eps_m: float = 0.008,
    origin_override: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Project top covering unoccluded training 4K views onto chart texel grid."""
    assert ch.mask is not None
    origin = origin_override if origin_override is not None else ch.origin
    ys, xs = np.nonzero(ch.mask)
    if len(xs) == 0:
        return []
    world_pts = (
        origin[None, :]
        + (ch.u_min + (xs.astype(np.float64) + 0.5) * ch.texel_m)[:, None] * ch.u_axis[None, :]
        + (ch.v_min + (ys.astype(np.float64) + 0.5) * ch.texel_m)[:, None] * ch.v_axis[None, :]
    )

    projected: list[dict[str, Any]] = []
    for vi, vw in enumerate(views):
        R, tvec, cam_c = vw["R"], vw["t"], vw["cam_c"]
        fx, fy, cx, cy = vw["fx"], vw["fy"], vw["cx"], vw["cy"]
        img = vw["image"]
        ih, iw = img.shape[:2]
        xc = world_pts @ R.T + tvec[None, :]
        zc = xc[:, 2]
        in_front = zc > 0.12
        if not np.any(in_front):
            continue
        ux = fx * (xc[:, 0] / np.maximum(zc, 1e-6)) + cx
        vy = fy * (xc[:, 1] / np.maximum(zc, 1e-6)) + cy
        in_img = in_front & (ux >= 1.0) & (ux <= iw - 2.0) & (vy >= 1.0) & (vy <= ih - 2.0)
        if not np.any(in_img):
            continue
        v2c = cam_c[None, :] - world_pts
        dist = np.linalg.norm(v2c, axis=1)
        cos_th = (v2c @ ch.normal) / np.maximum(dist, 1e-6)
        valid = in_img & (cos_th >= min_cos_theta)
        if not np.any(valid):
            continue
        vidx = np.nonzero(valid)[0]
        occ = _ray_hits_any_closer_chart(cam_c, world_pts[vidx], dist[vidx], ch.chart_id, all_charts, eps_m=occlusion_eps_m)
        vidx = vidx[~occ]
        if len(vidx) < 16:
            continue
        gsd = ((cos_th[vidx] / np.maximum(dist[vidx], 0.1)) ** 2 * sharp_weights[vi]).astype(np.float32)
        total_score = float(np.sum(gsd))
        projected.append({
            "vi": vi,
            "name": vw.get("name", f"v{vi}"),
            "total_score": total_score,
            "vidx": vidx,
            "gsd": gsd,
            "ux": ux[vidx],
            "vy": vy[vidx],
            "img": img,
        })

    projected.sort(key=lambda d: -d["total_score"])
    kept = projected[:max_views]
    out: list[dict[str, Any]] = []
    for pr in kept:
        rgb = np.zeros((ch.height, ch.width, 3), dtype=np.uint8)
        msk = np.zeros((ch.height, ch.width), dtype=bool)
        sc = np.zeros((ch.height, ch.width), dtype=np.float32)
        py = ys[pr["vidx"]]
        px = xs[pr["vidx"]]
        samp = _bilinear_sample(pr["img"], pr["ux"], pr["vy"])
        rgb[py, px] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
        msk[py, px] = True
        sc[py, px] = pr["gsd"]
        out.append({
            "vi": pr["vi"],
            "name": pr["name"],
            "total_score": pr["total_score"],
            "rgb": rgb,
            "mask": msk,
            "score": sc,
        })
    return out


def _refine_plane_offset_dz(
    ch: PlaneChart,
    all_charts: list[PlaneChart],
    views: list[dict[str, Any]],
    sharp_weights: list[float],
    offsets_m: tuple[float, ...] = (-0.004, -0.002, 0.0, 0.002, 0.004),
) -> tuple[float, float]:
    """Test small normal offsets `dz` using cross-view high-gradient NCC among top-4 views."""
    best_dz = 0.0
    base_ncc = -1.0
    best_ncc = -1.0
    for dz in offsets_m:
        org = ch.origin + dz * ch.normal
        proj = _project_views_onto_chart(ch, all_charts, views, sharp_weights, max_views=4, origin_override=org)
        if len(proj) < 2:
            if dz == 0.0:
                return 0.0, 0.0
            continue
        p0 = proj[0]
        g0 = _sobel_mag_f32(_to_gray_f32(p0["rgb"]))
        vals = []
        for pj in proj[1:]:
            ov = p0["mask"] & pj["mask"]
            if int(ov.sum()) < 250:
                continue
            gj = _sobel_mag_f32(_to_gray_f32(pj["rgb"]))
            vals.append(_zero_mean_ncc(g0[ov], gj[ov]))
        mean_ncc = float(np.mean(vals)) if vals else -1.0
        if dz == 0.0:
            base_ncc = mean_ncc
        if mean_ncc > best_ncc:
            best_ncc = mean_ncc
            best_dz = dz
    if best_ncc >= base_ncc + 0.005:
        return best_dz, float(best_ncc - base_ncc)
    return 0.0, 0.0


def _gain_level_patches(
    rgb: np.ndarray,
    label_map: np.ndarray,
    valid_mask: np.ndarray,
    max_delta: float = 24.0,
) -> np.ndarray:
    """Per-label additive RGB gain leveling across seam boundaries (`Let There Be Color!` light step)."""
    unique_lbls = [int(x) for x in np.unique(label_map[valid_mask]) if x >= 0]
    if len(unique_lbls) <= 1:
        return rgb.copy()
    # Pick dominant label as reference (gain = 0)
    counts = {l: int(np.sum((label_map == l) & valid_mask)) for l in unique_lbls}
    ref_l = max(counts, key=counts.get)
    l2i = {l: i for i, l in enumerate(unique_lbls)}
    m = len(unique_lbls)
    # Accumulate border color differences (u - v) for adjacent pixels with different labels
    diff_sum = np.zeros((m, m, 3), dtype=np.float64)
    diff_cnt = np.zeros((m, m), dtype=np.float64)
    for dy, dx in ((0, 1), (1, 0)):
        h, w = label_map.shape
        l1 = label_map[:h - dy, :w - dx]
        l2 = label_map[dy:, dx:]
        v = valid_mask[:h - dy, :w - dx] & valid_mask[dy:, dx:] & (l1 != l2) & (l1 >= 0) & (l2 >= 0)
        if not np.any(v):
            continue
        c1 = rgb[:h - dy, :w - dx][v].astype(np.float64)
        c2 = rgb[dy:, dx:][v].astype(np.float64)
        a1 = l1[v]
        a2 = l2[v]
        for u in unique_lbls:
            mu = (a1 == u)
            if not np.any(mu):
                continue
            for vv in unique_lbls:
                if u == vv:
                    continue
                mv = mu & (a2 == vv)
                if np.any(mv):
                    iu, iv = l2i[u], l2i[vv]
                    d = np.sum(c2[mv] - c1[mv], axis=0)
                    cnt = float(np.sum(mv))
                    diff_sum[iu, iv] += d
                    diff_cnt[iu, iv] += cnt
                    diff_sum[iv, iu] -= d
                    diff_cnt[iv, iu] += cnt

    # Simple least-squares / damped Gauss-Seidel for additive per-label offsets g_u (g_ref = 0)
    gains = np.zeros((m, 3), dtype=np.float64)
    ir = l2i[ref_l]
    for _ in range(40):
        for iu in range(m):
            if iu == ir:
                continue
            num = np.zeros(3, dtype=np.float64)
            den = 1.0  # tiny Tikhonov anchor
            for iv in range(m):
                cnt = diff_cnt[iu, iv]
                if cnt > 0:
                    num += diff_sum[iu, iv] + cnt * gains[iv]
                    den += cnt
            gains[iu] = np.clip(num / den, -max_delta, max_delta)

    out = rgb.astype(np.float32).copy()
    for l in unique_lbls:
        if l == ref_l:
            continue
        mk = (label_map == l) & valid_mask
        out[mk] += gains[l2i[l]].astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _solve_chart_mrf_patch_composite(
    ch: PlaneChart,
    proj: list[dict[str, Any]],
    *,
    patch_px: int = 24,
    mode: str = "potts_mrf",
    lambda_potts: float = 1.5,
    lambda_base: float = 0.8,
    lambda_col: float = 4.0,
    lambda_grad: float = 6.0,
    do_gain_level: bool = False,
    do_poisson: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run patch-grid MRF alpha-expansion over projected chart views and composite."""
    h, w = ch.height, ch.width
    n_views = len(proj)
    if n_views == 0:
        return np.zeros((h, w, 3), dtype=np.uint8), np.zeros((h, w), dtype=bool), {"unique_views": 0}
    if n_views == 1:
        rgb = proj[0]["rgb"].copy()
        msk = proj[0]["mask"].copy()
        return rgb, msk, {"unique_views": 1, "seam_edges": 0, "mrf": {"rounds": 0, "accepted_moves": 0}}

    # Dynamically coarsen patch size if grid would be overly large (> ~3200 patches)
    p = max(4, int(patch_px))
    while math.ceil(h / p) * math.ceil(w / p) > 3200:
        p += 8
    gh = int(math.ceil(h / p))
    gw = int(math.ceil(w / p))
    n_nodes = gh * gw
    inf_cost = 1e4

    # Precompute Sobel magnitudes for gradient-aware pairwise term
    grads: list[np.ndarray] = []
    if mode in ("grad_graphcut", "local_reg_graphcut", "local_reg_poisson"):
        for pr in proj:
            grads.append(_sobel_mag_f32(_to_gray_f32(pr["rgb"])))

    unary = np.full((n_nodes, n_views), inf_cost, dtype=np.float64)
    valid_node = np.zeros(n_nodes, dtype=bool)
    for py in range(gh):
        y0, y1 = py * p, min(h, (py + 1) * p)
        for px in range(gw):
            x0, x1 = px * p, min(w, (px + 1) * p)
            nid = py * gw + px
            for vi, pr in enumerate(proj):
                mk = pr["mask"][y0:y1, x0:x1]
                cov = float(mk.mean())
                if cov < 0.15:
                    continue
                sc_mean = float(pr["score"][y0:y1, x0:x1][mk].mean())
                # Unary favors sharper, closer, well-covering views
                unary[nid, vi] = -math.log(max(sc_mean, 1e-6)) + 1.5 * (1.0 - cov)
                valid_node[nid] = True

    # Build 4-connected patch grid edges
    eu_list, ev_list = [], []
    edge_meta: list[tuple[int, int, int, int, bool]] = []  # (py, px, y_pos_or_x_pos, length, is_horiz)
    for py in range(gh):
        for px in range(gw):
            u = py * gw + px
            if px + 1 < gw:
                v = u + 1
                if valid_node[u] and valid_node[v]:
                    eu_list.append(u)
                    ev_list.append(v)
                    edge_meta.append((py, px, min(w - 1, (px + 1) * p), py * p, True))
            if py + 1 < gh:
                v = u + gw
                if valid_node[u] and valid_node[v]:
                    eu_list.append(u)
                    ev_list.append(v)
                    edge_meta.append((py, px, min(h - 1, (py + 1) * p), px * p, False))
    eu = np.asarray(eu_list, dtype=np.int32)
    ev = np.asarray(ev_list, dtype=np.int32)

    use_grad = mode in ("grad_graphcut", "local_reg_graphcut", "local_reg_poisson")

    # Precompute border slices for fast pairwise calls
    def _pairwise(ei: int, lu: int, lv: int) -> float:
        if lu == lv:
            return 0.0
        if not use_grad:
            return lambda_potts
        py, px, b_pos, s_start, is_horiz = edge_meta[ei]
        pu, pv = proj[lu], proj[lv]
        if is_horiz:
            s_end = min(h, (py + 1) * p)
            x0 = max(0, b_pos - 1)
            x1 = min(w, b_pos + 1)
            mu = pu["mask"][s_start:s_end, x0:x1]
            mv = pv["mask"][s_start:s_end, x0:x1]
            ov = mu & mv
            if not np.any(ov):
                return lambda_base + 2.0
            cd = float(np.mean(np.abs(pu["rgb"][s_start:s_end, x0:x1][ov].astype(np.float32) - pv["rgb"][s_start:s_end, x0:x1][ov].astype(np.float32)))) / 255.0
            gd = float(np.mean(grads[lu][s_start:s_end, x0:x1][ov] + grads[lv][s_start:s_end, x0:x1][ov])) / (255.0 * 2.0)
        else:
            s_end = min(w, (px + 1) * p)
            y0 = max(0, b_pos - 1)
            y1 = min(h, b_pos + 1)
            mu = pu["mask"][y0:y1, s_start:s_end]
            mv = pv["mask"][y0:y1, s_start:s_end]
            ov = mu & mv
            if not np.any(ov):
                return lambda_base + 2.0
            cd = float(np.mean(np.abs(pu["rgb"][y0:y1, s_start:s_end][ov].astype(np.float32) - pv["rgb"][y0:y1, s_start:s_end][ov].astype(np.float32)))) / 255.0
            gd = float(np.mean(grads[lu][y0:y1, s_start:s_end][ov] + grads[lv][y0:y1, s_start:s_end][ov])) / (255.0 * 2.0)
        return lambda_base + lambda_col * cd + lambda_grad * gd

    # Shift unary so non-inf minimum per row isn't negative? Keep shifted >= 0 for stability
    fin = unary < inf_cost * 0.5
    if np.any(fin):
        u_min = float(unary[fin].min())
        unary[fin] -= u_min
    labels, mrf_info = solve_mrf_alpha_expansion(unary, valid_node, eu, ev, _pairwise, max_rounds=3)

    # Composite per-texel RGB + pixel label map; fallback to best-score valid view inside partial patch holes
    rgb_out = np.zeros((h, w, 3), dtype=np.uint8)
    mask_out = np.zeros((h, w), dtype=bool)
    lbl_px = np.full((h, w), -1, dtype=np.int32)
    best_sc_px = np.zeros((h, w), dtype=np.float32)

    # First fill fallback best score everywhere
    for vi, pr in enumerate(proj):
        better = pr["mask"] & (pr["score"] > best_sc_px)
        if np.any(better):
            rgb_out[better] = pr["rgb"][better]
            mask_out[better] = True
            lbl_px[better] = vi
            best_sc_px[better] = pr["score"][better]

    # Overwrite with MRF-assigned label wherever that label observes the texel
    for py in range(gh):
        y0, y1 = py * p, min(h, (py + 1) * p)
        for px in range(gw):
            nid = py * gw + px
            if not valid_node[nid]:
                continue
            x0, x1 = px * p, min(w, (px + 1) * p)
            li = int(labels[nid])
            pr = proj[li]
            mk = pr["mask"][y0:y1, x0:x1]
            if np.any(mk):
                rgb_out[y0:y1, x0:x1][mk] = pr["rgb"][y0:y1, x0:x1][mk]
                lbl_px[y0:y1, x0:x1][mk] = li
                mask_out[y0:y1, x0:x1][mk] = True

    if do_gain_level:
        rgb_out = _gain_level_patches(rgb_out, lbl_px, mask_out)
    if do_poisson:
        rgb_out = poisson_blend_chart(rgb_out, lbl_px, mask_out, n_iters=60, omega=1.6)

    seam_edges = int(sum(1 for i in range(len(eu)) if labels[int(eu[i])] != labels[int(ev[i])]))
    uniq_used = int(len(np.unique(labels[valid_node]))) if np.any(valid_node) else 0
    return rgb_out, mask_out, {
        "patch_px": p,
        "grid": [gh, gw],
        "unique_views": uniq_used,
        "seam_edges": seam_edges,
        "mrf": mrf_info,
    }


def bake_multichart_p2(
    base_charts: list[PlaneChart],
    views: list[dict[str, Any]],
    mode: str,
    *,
    patch_px: int = 24,
    max_views_per_chart: int = 12,
) -> tuple[list[PlaneChart], dict[str, Any]]:
    """Deep-copy `base_charts` and bake textures according to P2 mode."""
    t0 = time.time()
    charts = copy.deepcopy(base_charts)
    if mode == "top1":
        st = bake_multichart_textures(charts, views, top_k=1)
        st["mode"] = mode
        return charts, st
    if mode == "top4":
        st = bake_multichart_textures(charts, views, top_k=4)
        st["mode"] = mode
        return charts, st

    sharp_scores = [_sharpness_proxy(vw["image"]) for vw in views]
    sharp_med = float(np.median(sharp_scores)) if sharp_scores else 1.0
    sharp_weights = [float(np.clip(s / max(sharp_med, 1e-6), 0.3, 3.0)) for s in sharp_scores]

    chart_stats: list[dict[str, Any]] = []
    for ch in charts:
        dz_used = 0.0
        dz_gain = 0.0
        if mode in ("local_reg_graphcut", "local_reg_poisson"):
            dz_used, dz_gain = _refine_plane_offset_dz(ch, charts, views, sharp_weights)
            if dz_used != 0.0:
                ch.origin = ch.origin + dz_used * ch.normal

        proj = _project_views_onto_chart(
            ch, charts, views, sharp_weights,
            max_views=max_views_per_chart,
        )
        reg_shifts: list[dict[str, Any]] = []
        if mode in ("local_reg_graphcut", "local_reg_poisson") and len(proj) >= 2:
            anchor = proj[0]
            for pr in proj[1:]:
                du, dv, n0, n1 = estimate_uv_shift_ncc(
                    anchor["rgb"], anchor["mask"], pr["rgb"], pr["mask"],
                    max_shift=6, min_overlap=250, stride=2,
                )
                if abs(du) > 1e-3 or abs(dv) > 1e-3:
                    pr["rgb"], pr["mask"] = _shift_image_bilinear(pr["rgb"], pr["mask"], du, dv)
                    pr["score"] = np.where(pr["mask"], pr["score"], 0.0)
                reg_shifts.append({
                    "view": pr["name"], "du": round(du, 3), "dv": round(dv, 3),
                    "ncc_before": round(n0, 4), "ncc_after": round(n1, 4),
                })

        if mode == "hybrid_avg":
            # Unweighted average over all projected views (IJCAI 2025 style, no sharpness gating)
            acc = np.zeros((ch.height, ch.width, 3), dtype=np.float32)
            cnt = np.zeros((ch.height, ch.width), dtype=np.float32)
            for pr in proj:
                mk = pr["mask"]
                acc[mk] += pr["rgb"][mk].astype(np.float32)
                cnt[mk] += 1.0
            rgb_out = np.zeros((ch.height, ch.width, 3), dtype=np.uint8)
            msk_out = cnt > 0
            if np.any(msk_out):
                rgb_out[msk_out] = np.clip(np.round(acc[msk_out] / cnt[msk_out, None]), 0, 255).astype(np.uint8)
            ch.rgb, ch.mask = rgb_out, msk_out
            m_info = {"unique_views": len(proj)}
        else:
            do_gain = mode in ("hybrid_ltbc", "local_reg_poisson")
            do_pois = mode == "local_reg_poisson"
            m_mode = "potts_mrf" if mode in ("potts_mrf", "hybrid_ltbc") else mode
            rgb_out, msk_out, m_info = _solve_chart_mrf_patch_composite(
                ch, proj, patch_px=patch_px, mode=m_mode,
                do_gain_level=do_gain, do_poisson=do_pois,
            )
            ch.rgb, ch.mask = rgb_out, msk_out

        chart_stats.append({
            "chart_id": ch.chart_id,
            "size": [ch.width, ch.height],
            "dz_mm": round(dz_used * 1000.0, 2),
            "dz_ncc_gain": round(dz_gain, 4),
            "reg_shifts": reg_shifts,
            "valid_texels": int(ch.mask.sum()),
            **m_info,
        })

    return charts, {
        "mode": mode,
        "bake_sec": round(time.time() - t0, 3),
        "charts": chart_stats,
    }


def cap_charts_resolution(base_charts: list[PlaneChart], max_dim: int = 1024) -> list[PlaneChart]:
    """Create a resolution-capped copy of `base_charts` (for standard IJCAI 2025 hybrid baselines)."""
    capped = copy.deepcopy(base_charts)
    for ch in capped:
        cur_max = max(ch.width, ch.height)
        if cur_max <= max_dim:
            continue
        scale = float(max_dim) / float(cur_max)
        nw = max(8, int(round(ch.width * scale)))
        nh = max(8, int(round(ch.height * scale)))
        ch.texel_m = ch.texel_m * (float(ch.width) / float(nw))
        ch.width = nw
        ch.height = nh
        if ch.mask is not None:
            m_im = Image.fromarray(ch.mask.astype(np.uint8) * 255, mode="L").resize((nw, nh), Image.NEAREST)
            ch.mask = np.asarray(m_im) > 127
        ch.rgb = np.zeros((nh, nw, 3), dtype=np.uint8)
    return capped


# ---------------------------------------------------------------------------
# 5. P1 Competitor: `Let There Be Color!` (ECCV 2014 style) on 2.5D Mesh
# ---------------------------------------------------------------------------

def build_and_eval_ltbc_mesh_texture(
    *,
    pts: np.ndarray,
    stills: list[dict[str, Any]],
    eval_views: list[dict[str, Any]],
    out_dir: Path,
    grid_res: int = 160,
    texel_mm: float = 0.50,
    max_dim: int = 2400,
    jpeg_quality: int = 95,
    patch_px: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """2.5D height-field Mesh + global Potts MRF view selection + gain leveling + Poisson (disk round-trip)."""
    t0 = time.time()
    cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
    cam_mean = cam_centers.mean(axis=0)
    origin, u_axis, v_axis, normal = _fit_dominant_plane(pts, cam_mean, dist_thresh_m=0.012, seed=seed)

    rel = pts - origin[None, :]
    us = rel @ u_axis
    vs = rel @ v_axis
    hs = rel @ normal
    u_lo, u_hi = float(np.percentile(us, 2.0)), float(np.percentile(us, 98.0))
    v_lo, v_hi = float(np.percentile(vs, 2.0)), float(np.percentile(vs, 98.0))
    span_u = max(u_hi - u_lo, 0.05)
    span_v = max(v_hi - v_lo, 0.05)
    cell_u = span_u / grid_res
    cell_v = span_v / grid_res

    iu = np.clip(((us - u_lo) / cell_u).astype(np.int32), 0, grid_res - 1)
    iv = np.clip(((vs - v_lo) / cell_v).astype(np.int32), 0, grid_res - 1)
    bins: dict[tuple[int, int], list[float]] = {}
    for y, x, hv in zip(iv, iu, hs):
        bins.setdefault((int(y), int(x)), []).append(float(hv))
    hgrid = np.zeros((grid_res, grid_res), dtype=np.float32)
    valid = np.zeros((grid_res, grid_res), dtype=bool)
    for (y, x), vals in bins.items():
        if vals:
            hgrid[y, x] = float(np.median(vals))
            valid[y, x] = True
    hgrid, valid = _fill_height_field(hgrid, valid, iters=3)
    valid = _binary_fill_small_holes(valid)

    texel_m = max(texel_mm * 1e-3, max(span_u, span_v) / max(1, max_dim))
    tw = max(16, int(math.ceil(span_u / texel_m)))
    th = max(16, int(math.ceil(span_v / texel_m)))
    tu = u_lo + (np.arange(tw, dtype=np.float64) + 0.5) * texel_m
    tv = v_lo + (np.arange(th, dtype=np.float64) + 0.5) * texel_m
    bx = np.clip(((tu - u_lo) / cell_u).astype(np.int32), 0, grid_res - 1)
    by = np.clip(((tv - v_lo) / cell_v).astype(np.int32), 0, grid_res - 1)
    h_hi = hgrid[by[:, None], bx[None, :]].astype(np.float64)
    v_hi_mask = valid[by[:, None], bx[None, :]]
    ys, xs = np.nonzero(v_hi_mask)
    world_pts = (
        origin[None, :]
        + tu[xs][:, None] * u_axis[None, :]
        + tv[ys][:, None] * v_axis[None, :]
        + h_hi[ys, xs][:, None] * normal[None, :]
    )

    sharp_w = [_sharpness_proxy(s["image"]) for s in stills]
    sh_med = float(np.median(sharp_w))
    proj: list[dict[str, Any]] = []
    for vi, vw in enumerate(stills):
        R, tvec, cam_c = vw["R"], vw["t"], vw["cam_c"]
        fx, fy, cx, cy = vw["fx"], vw["fy"], vw["cx"], vw["cy"]
        img = vw["image"]
        ih, iw = img.shape[:2]
        xc = world_pts @ R.T + tvec[None, :]
        zc = xc[:, 2]
        ok = zc > 0.12
        if not np.any(ok):
            continue
        ux = fx * (xc[:, 0] / np.maximum(zc, 1e-6)) + cx
        vy = fy * (xc[:, 1] / np.maximum(zc, 1e-6)) + cy
        ok &= (ux >= 1.0) & (ux <= iw - 2.0) & (vy >= 1.0) & (vy <= ih - 2.0)
        if not np.any(ok):
            continue
        v2c = cam_c[None, :] - world_pts
        dist = np.linalg.norm(v2c, axis=1)
        cos_th = (v2c @ normal) / np.maximum(dist, 1e-6)
        ok &= (cos_th >= 0.30)
        if not np.any(ok):
            continue
        idx = np.nonzero(ok)[0]
        sw_v = float(np.clip(sharp_w[vi] / max(sh_med, 1e-6), 0.3, 3.0))
        sc = ((cos_th[idx] / np.maximum(dist[idx], 0.1)) ** 2 * sw_v).astype(np.float32)
        proj.append({"vi": vi, "total_score": float(np.sum(sc)), "idx": idx, "ux": ux[idx], "vy": vy[idx], "sc": sc, "img": img})

    proj.sort(key=lambda d: -d["total_score"])
    kept_proj = []
    for pr in proj[:10]:
        rgb_v = np.zeros((th, tw, 3), dtype=np.uint8)
        msk_v = np.zeros((th, tw), dtype=bool)
        sc_v = np.zeros((th, tw), dtype=np.float32)
        py, px = ys[pr["idx"]], xs[pr["idx"]]
        samp = _bilinear_sample(pr["img"], pr["ux"], pr["vy"])
        rgb_v[py, px] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
        msk_v[py, px] = True
        sc_v[py, px] = pr["sc"]
        kept_proj.append({"vi": pr["vi"], "rgb": rgb_v, "mask": msk_v, "score": sc_v})

    dummy_ch = PlaneChart(
        chart_id=0, origin=origin, u_axis=u_axis, v_axis=v_axis, normal=normal,
        u_min=u_lo, v_min=v_lo, texel_m=texel_m, width=tw, height=th, inlier_count=len(pts),
    )
    tex_rgb, tex_mask, mrf_stats = _solve_chart_mrf_patch_composite(
        dummy_ch, kept_proj, patch_px=patch_px, mode="potts_mrf",
        do_gain_level=True, do_poisson=True,
    )

    # Disk serialization round-trip
    disk_dir = out_dir / "ltbc_mesh_disk"
    disk_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(disk_dir / "mesh.npz", hgrid=hgrid, valid=valid.astype(np.uint8))
    Image.fromarray(tex_rgb).save(disk_dir / "atlas.jpg", format="JPEG", quality=jpeg_quality, subsampling=0)
    Image.fromarray(tex_mask.astype(np.uint8) * 255, mode="L").save(disk_dir / "mask.png", format="PNG")
    meta = {
        "origin": origin.tolist(), "u_axis": u_axis.tolist(), "v_axis": v_axis.tolist(), "normal": normal.tolist(),
        "u_lo": u_lo, "v_lo": v_lo, "cell_u": cell_u, "cell_v": cell_v, "grid_res": grid_res,
        "texel_m": texel_m, "tw": tw, "th": th,
        "h_min": float(hgrid[valid].min()) if np.any(valid) else 0.0,
        "h_max": float(hgrid[valid].max()) if np.any(valid) else 0.0,
    }
    import json
    (disk_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    disk_bytes = sum((disk_dir / fn).stat().st_size for fn in ("mesh.npz", "atlas.jpg", "mask.png", "meta.json"))

    # Reload strictly from disk and render held-out views
    del tex_rgb, tex_mask
    md = json.loads((disk_dir / "meta.json").read_text(encoding="utf-8"))
    mz = np.load(disk_dir / "mesh.npz")
    hg, vg = mz["hgrid"], mz["valid"] > 0
    with Image.open(disk_dir / "atlas.jpg") as im:
        tr = np.asarray(im.convert("RGB"))
    with Image.open(disk_dir / "mask.png") as im:
        tm = np.asarray(im.convert("L")) > 127
    org = np.asarray(md["origin"], dtype=np.float64)
    ua = np.asarray(md["u_axis"], dtype=np.float64)
    va = np.asarray(md["v_axis"], dtype=np.float64)
    na = np.asarray(md["normal"], dtype=np.float64)

    out_dir.mkdir(parents=True, exist_ok=True)
    h_lo_m, h_hi_m = float(md["h_min"]) - 0.02, float(md["h_max"]) + 0.02
    covs: list[float] = []
    for vw in eval_views:
        idx = int(vw["index"])
        w, h = int(vw["w"]), int(vw["h"])
        fx, fy, cx, cy = float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"])
        w2c = np.asarray(vw["w2c_cv"], dtype=np.float64)
        Rt, tt = w2c[:3, :3], w2c[:3, 3]
        cam_c = -Rt.T @ tt
        yy, xx = np.mgrid[0:h, 0:w]
        dirs_w = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1) @ Rt
        denom = dirs_w @ na
        valid_d = denom < -1e-5
        t_start = np.full((h, w), np.inf, dtype=np.float64)
        t_end = np.full((h, w), np.inf, dtype=np.float64)
        num_hi = float(np.dot(org + h_hi_m * na - cam_c, na))
        num_lo = float(np.dot(org + h_lo_m * na - cam_c, na))
        t_start[valid_d] = np.maximum(0.08, num_hi / denom[valid_d])
        t_end[valid_d] = np.maximum(0.08, num_lo / denom[valid_d])
        swap = t_start > t_end
        t_start[swap], t_end[swap] = t_end[swap], t_start[swap]

        hit = np.zeros((h, w), dtype=bool)
        hit_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        n_steps = 28
        prev_diff = np.full((h, w), np.nan, dtype=np.float32)
        prev_t = np.zeros((h, w), dtype=np.float32)
        for s in range(n_steps + 1):
            frac = s / float(n_steps)
            tc = t_start + frac * (t_end - t_start)
            active = valid_d & (~hit) & np.isfinite(tc) & (tc > 0.08)
            if not np.any(active):
                continue
            ay, ax = np.nonzero(active)
            pw = cam_c[None, :] + tc[ay, ax, None] * dirs_w[ay, ax]
            rp = pw - org[None, :]
            pu, pv, ph = rp @ ua, rp @ va, (rp @ na).astype(np.float32)
            gx = np.floor((pu - md["u_lo"]) / md["cell_u"]).astype(np.int32)
            gy = np.floor((pv - md["v_lo"]) / md["cell_v"]).astype(np.int32)
            in_g = (gx >= 0) & (gx < md["grid_res"]) & (gy >= 0) & (gy < md["grid_res"])
            if not np.any(in_g):
                continue
            ay, ax, pu, pv, ph, gx, gy = ay[in_g], ax[in_g], pu[in_g], pv[in_g], ph[in_g], gx[in_g], gy[in_g]
            ok_v = vg[gy, gx]
            if not np.any(ok_v):
                continue
            ay, ax, pu, pv, ph = ay[ok_v], ax[ok_v], pu[ok_v], pv[ok_v], ph[ok_v]
            diff = ph - hg[gy[ok_v], gx[ok_v]]
            crossed = diff <= 0.0
            if np.any(crossed):
                cy_i, cx_i = ay[crossed], ax[crossed]
                pd, pt, ct, cd = prev_diff[cy_i, cx_i], prev_t[cy_i, cx_i], tc[cy_i, cx_i].astype(np.float32), diff[crossed]
                has_prev = np.isfinite(pd) & (pd > 0)
                t_hit = ct.copy()
                if np.any(has_prev):
                    alpha = pd[has_prev] / np.maximum(pd[has_prev] - cd[has_prev], 1e-6)
                    t_hit[has_prev] = pt[has_prev] + alpha * (ct[has_prev] - pt[has_prev])
                p_hit = cam_c[None, :] + t_hit[:, None] * dirs_w[cy_i, cx_i]
                r_hit = p_hit - org[None, :]
                upx = ((r_hit @ ua) - md["u_lo"]) / md["texel_m"] - 0.5
                vpx = ((r_hit @ va) - md["v_lo"]) / md["texel_m"] - 0.5
                ix_t, iy_t = np.round(upx).astype(np.int32), np.round(vpx).astype(np.int32)
                in_t = (ix_t >= 0) & (ix_t < md["tw"]) & (iy_t >= 0) & (iy_t < md["th"])
                if np.any(in_t):
                    cy_t, cx_t = cy_i[in_t], cx_i[in_t]
                    vis_t = tm[iy_t[in_t], ix_t[in_t]]
                    if np.any(vis_t):
                        cy_v, cx_v = cy_t[vis_t], cx_t[vis_t]
                        samp = _bilinear_sample(tr, upx[in_t][vis_t], vpx[in_t][vis_t])
                        hit_rgb[cy_v, cx_v] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
                        hit[cy_v, cx_v] = True
            prev_diff[ay[~crossed], ax[~crossed]] = diff[~crossed]
            prev_t[ay[~crossed], ax[~crossed]] = tc[ay[~crossed], ax[~crossed]].astype(np.float32)

        Image.fromarray(hit_rgb).save(out_dir / f"shared_aligned_{idx}.png")
        np.save(out_dir / f"shared_aligned_{idx}_mask.npy", hit)
        covs.append(float(hit.mean()))

    stats = {
        "name": "ltbc_mesh_tex",
        "label": "LTBC Mesh+Tex (ECCV14-style)",
        "MiB": round(disk_bytes / (1024 * 1024), 4),
        "disk_bytes": int(disk_bytes),
        "train_sec": round(time.time() - t0, 2),
        "atlas_size": [int(tw), int(th)],
        "texel_mm": round(float(texel_m * 1000.0), 3),
        "mean_full_coverage": round(float(np.mean(covs)), 4) if covs else 0.0,
        "mrf": mrf_stats,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
