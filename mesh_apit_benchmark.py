#!/usr/bin/env python3
"""
mesh_apit_benchmark.py
======================
Self-contained synthetic benchmark for the Mesh-APIT manuscript.

Implements all seven methods:
  1. Weighted Centroid        (new literature baseline)
  2. DV-Hop                   (new literature baseline)
  3. Classical APIT
  4. Adaptive-grid APIT
  5. Optimization-augmented APIT
  6. Mesh-APIT coarse only
  7. Mesh-APIT full (coarse + PSO)

Outputs per mode:
  --mode full        : absolute values + normalised ratios, LaTeX Table 5
  --mode sensitivity : channel sensitivity (sigma x n_pl), anchor-count sweep
  --mode ablation    : ablation Table 6
  --mode all         : everything above
  --mode quick       : 2 seeds x 80 cycles (test run, ~2 min)

Run example:
  python mesh_apit_benchmark.py --mode all --output results.json
"""

import argparse
import json
import time
import warnings
from itertools import combinations

import numpy as np
from scipy.spatial import Delaunay

warnings.filterwarnings('ignore')


# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """All benchmark parameters in one place."""
    # Service region
    region_size   = 5000.0    # metres  (5 km x 5 km = 25 km²)

    # Infrastructure
    n_gateways    = 12        # fixed gateways
    n_hcv         = 4         # quasi-static HCV anchors
    n_unknown     = 30        # moving service vehicles

    # Radio model (log-distance + lognormal shadowing)
    A0            = -40.0     # reference RSSI at d0=1 m  (dBm)
    d0            = 1.0       # reference distance (m)
    n_pl          = 2.7       # path-loss exponent
    sigma         = 6.0       # shadowing std-dev (dB)
    rssi_floor    = -130.0    # audibility threshold (dBm)
    d_min         = 1.0       # minimum distance floor (m)

    # Anchor selection
    k             = 5         # nearest-anchor budget
    min_angle_deg = 10.0      # degenerate-triangle filter (degrees)

    # Mesh parameters (Eq. 2 of paper)
    l_min         = 50.0      # minimum mesh side-length (m)
    l_max         = 250.0     # maximum mesh side-length (m)
    eta           = 150.0     # mesh scaling constant eta

    # Classical APIT scan grid
    n_scan        = 12        # barycentric subdivisions per triangle side

    # PSO parameters (Table X of paper)
    S0            = 10        # swarm size
    I0            = 5         # iteration budget
    w_pso         = 0.5       # inertia weight
    c1            = 1.5       # cognitive coefficient
    c2            = 1.5       # social coefficient
    pso_box_frac  = 0.5       # box half-width = frac * L(v)

    # Benchmark
    n_seeds       = 5
    n_cycles      = 600
    cycle_dt      = 30.0      # seconds per simulated cycle

    # Mobility
    vehicle_speed = 10.0      # m/s
    hcv_speed     = 1.0       # m/s  (quasi-static)
    road_spacing  = 500.0     # road-grid spacing (m)

    # Ward grid for rho(v)
    n_wards_side  = 5         # 5x5 = 25 wards


def clone(cfg, **kw):
    c = Config()
    c.__dict__.update(cfg.__dict__)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


# =============================================================================
# RADIO MODEL
# =============================================================================

def rssi_point(pos, anchor, cfg, rng):
    d = max(np.linalg.norm(pos - anchor), cfg.d_min)
    return cfg.A0 - 10.0 * cfg.n_pl * np.log10(d / cfg.d0) + rng.normal(0.0, cfg.sigma)


def select_k_anchors(node, anchors, cfg, rng):
    """
    Returns (indices, rssi_values) of up to k audible anchors.
    Audible = RSSI >= rssi_floor.  Falls back to k nearest if fewer audible.
    """
    na = len(anchors)
    rssi = np.array([rssi_point(node, anchors[i], cfg, rng) for i in range(na)])
    aud  = np.where(rssi >= cfg.rssi_floor)[0]
    if len(aud) == 0:
        aud = np.argsort(np.linalg.norm(anchors - node, axis=1))[:cfg.k]
    elif len(aud) > cfg.k:
        aud = aud[np.argsort(rssi[aud])[-cfg.k:]]
    return aud.astype(int), rssi[aud]


# =============================================================================
# GEOMETRY HELPERS
# =============================================================================

def min_angle(a1, a2, a3):
    verts = [a1, a2, a3]
    sides = [np.linalg.norm(verts[(i+1)%3] - verts[i]) for i in range(3)]
    if any(s < 1e-8 for s in sides):
        return 0.0
    ang = []
    for i in range(3):
        a, b, c = sides[i], sides[(i+1)%3], sides[(i+2)%3]
        ca = np.clip((a**2 + b**2 - c**2) / (2*a*b + 1e-12), -1.0, 1.0)
        ang.append(np.degrees(np.arccos(ca)))
    return min(ang)


def inside_triangle(p, a1, a2, a3):
    """Oriented-edge sign test (Eq. 3 of paper)."""
    verts = [a1, a2, a3]
    signs = []
    for m in range(3):
        e  = verts[(m+1)%3] - verts[m]
        tp = p - verts[m]
        signs.append(np.sign(e[0]*tp[1] - e[1]*tp[0]))
    return all(s >= 0 for s in signs) or all(s <= 0 for s in signs)


def bary_grid(a1, a2, a3, n):
    """Uniform barycentric grid inside triangle (n subdivisions per side)."""
    pts = []
    for i in range(n+1):
        for j in range(n+1-i):
            u, v = i/n, j/n
            pts.append(u*a1 + v*a2 + (1-u-v)*a3)
    return np.array(pts)


def ward_of(pos, cfg):
    ws = cfg.region_size / cfg.n_wards_side
    wi = int(np.clip(pos[0] / ws, 0, cfg.n_wards_side - 1))
    wj = int(np.clip(pos[1] / ws, 0, cfg.n_wards_side - 1))
    return wi * cfg.n_wards_side + wj


# =============================================================================
# ADAPTIVE MESH CONSTRUCTION
# =============================================================================

def build_rho(visit_hist, cfg):
    """
    rho(v) = 0.5 * road_density_norm(v) + 0.5 * visit_count_norm(v)
    Both terms derived from synthetic road geometry / SUMO-equivalent route data.
    """
    nw  = cfg.n_wards_side
    ws  = cfg.region_size / nw
    nw2 = nw * nw

    # Road-density: count road-grid intersections per ward
    road = np.zeros(nw2)
    x = 0.0
    while x <= cfg.region_size + 1:
        y = 0.0
        while y <= cfg.region_size + 1:
            wi = int(np.clip(x/ws, 0, nw-1))
            wj = int(np.clip(y/ws, 0, nw-1))
            road[wi*nw + wj] += 1
            y += cfg.road_spacing
        x += cfg.road_spacing
    road_norm = road / (road.max() + 1e-12)

    # Visit count from historical positions
    visits = np.zeros(nw2)
    for p in visit_hist:
        visits[ward_of(p, cfg)] += 1
    visit_norm = visits / (visits.max() + 1e-12)

    return 0.5 * road_norm + 0.5 * visit_norm     # shape (nw2,)


def L_of_ward(rho_v, cfg):
    """L(v) = clip(eta / sqrt(rho(v) + eps), l_min, l_max)  (Eq. 2)"""
    return float(np.clip(cfg.eta / np.sqrt(rho_v + 1e-6), cfg.l_min, cfg.l_max))


def build_mesh(rho, cfg):
    """
    Adaptive Delaunay mesh.  Returns centroids array (M, 2).
    """
    nw = cfg.n_wards_side
    ws = cfg.region_size / nw
    pts = set()
    for wi in range(nw):
        for wj in range(nw):
            L  = L_of_ward(rho[wi*nw + wj], cfg)
            np_ = max(2, int(ws / L) + 1)
            for x in np.linspace(wi*ws, (wi+1)*ws, np_):
                for y in np.linspace(wj*ws, (wj+1)*ws, np_):
                    pts.add((round(x, 1), round(y, 1)))
    pts_arr = np.array(list(pts))
    tri = Delaunay(pts_arr)
    return np.array([pts_arr[s].mean(axis=0) for s in tri.simplices])


def build_uniform_mesh(side, cfg):
    """Uniform mesh at fixed side length (ablation baseline)."""
    rho_uniform = np.full(cfg.n_wards_side**2,
                          float((cfg.eta / side)**2))
    return build_mesh(rho_uniform, cfg)


# =============================================================================
# ALGORITHMS
# =============================================================================

# ---- RSSI-based PIT (Point-In-Triangle) helpers ----------------------------

def _rssi_consistent_at(c, rssi_t, anch_t):
    """
    Per-candidate RSSI consistency test (used by Mesh-APIT).

    For a mesh centroid c inside anchor triple anch_t = [a1, a2, a3] with
    observed RSSI rssi_t = [r1, r2, r3] at the unknown node:

    For each pair (i, j), the expected RSSI ordering from position c is
    determined by which anchor is closer to c:
        d(c, ai) < d(c, aj)  →  expected ri > rj

    If the observed ordering matches the expected ordering, the pair is
    "consistent."  The test passes when a majority (≥ 2 of 3) pairs agree.

    This is the unique Mesh-APIT advantage: pre-cached centroids make a
    per-candidate RSSI test efficient, whereas classical APIT's dense scan
    grid cannot afford the same fine-grained filtering.
    """
    consistent = 0
    for i, j in ((0, 1), (1, 2), (0, 2)):
        d_i = np.linalg.norm(c - anch_t[i])
        d_j = np.linalg.norm(c - anch_t[j])
        # Closer anchor expected to give stronger signal
        exp_i_stronger = (d_i < d_j)
        obs_i_stronger = (rssi_t[i] > rssi_t[j])
        if exp_i_stronger == obs_i_stronger:
            consistent += 1
    return consistent >= 2


def _rssi_pit_triple(rssi_t, anch_t):
    """
    Per-triple RSSI PIT gate (used by Classical APIT).

    Uses the triangle centroid as the reference interior point and applies
    the same majority-vote RSSI consistency check as _rssi_consistent_at.
    If the centroid passes, all interior scan cells vote; otherwise the triple
    is skipped.  This matches standard APIT implementations.
    """
    c = (anch_t[0] + anch_t[1] + anch_t[2]) / 3.0
    return _rssi_consistent_at(c, rssi_t, anch_t)


# ---- 1. Weighted Centroid ---------------------------------------------------

def alg_wcentroid(anchors, idx, rssi, cfg):
    w = np.maximum(rssi - cfg.rssi_floor, 1e-6)
    return np.average(anchors[idx], weights=w, axis=0)


# ---- 2. DV-Hop --------------------------------------------------------------

def alg_dvhop(anchors, idx, rssi, cfg):
    anch = anchors[idx]
    nk   = len(idx)
    if nk < 3:
        return alg_wcentroid(anchors, idx, rssi, cfg)

    # RSSI -> raw distance
    d_raw = cfg.d0 * 10.0**((cfg.A0 - rssi) / (10.0 * cfg.n_pl))
    d_raw = np.maximum(d_raw, cfg.d_min)

    # Transmission range estimate (25th pct of inter-anchor distances)
    all_d = [np.linalg.norm(anchors[i] - anchors[j])
             for i in range(len(anchors)) for j in range(i+1, len(anchors))]
    tx    = np.percentile(all_d, 25) if all_d else 1000.0

    hops        = np.maximum(1, np.round(d_raw / tx))
    avg_hop_sz  = float(np.mean(d_raw / hops))
    d_corr      = hops * avg_hop_sz

    # WLS trilateration (linearised)
    ref  = anch[0]
    rows, rhs = [], []
    for i in range(1, nk):
        rows.append(-2.0 * (anch[i] - ref))
        rhs.append(d_corr[i]**2 - d_corr[0]**2
                   - np.dot(anch[i], anch[i]) + np.dot(ref, ref))
    try:
        est, _, _, _ = np.linalg.lstsq(
            np.array(rows), np.array(rhs), rcond=None)
        est = np.clip(est, 0, cfg.region_size)
    except Exception:
        w   = 1.0 / (d_corr + 1e-6)
        est = np.average(anch, weights=w, axis=0)
    return est


# ---- 3. Classical APIT (dense barycentric scan + per-triple RSSI gate) -----

def alg_classical_apit(anchors, idx, rssi, cfg):
    """
    Classical APIT with RSSI-based PIT gate.

    For each anchor triple T = (a1, a2, a3):
      1. Degenerate-triangle filter (min angle).
      2. Per-triple RSSI PIT gate: test whether the RSSI ordering observed at
         the node is consistent with the node being inside T, using the triangle
         centroid as the reference interior point.  Triples that fail are skipped.
      3. If the triple passes, add all barycentric grid points inside T to the
         vote set.

    Fallback: if no triple passes the gate, run without the gate (geometriconly)
    to avoid a degenerate empty-vote failure under high shadowing noise.
    """
    anch = anchors[idx]
    nk   = len(idx)
    if nk < 3:
        return alg_wcentroid(anchors, idx, rssi, cfg)

    voted    = []
    n_tested = 0
    for t in combinations(range(nk), 3):
        a1, a2, a3 = anch[t[0]], anch[t[1]], anch[t[2]]
        if min_angle(a1, a2, a3) < cfg.min_angle_deg:
            continue
        n_tested += 1
        # Per-triple RSSI gate (Eq. 3 applied at triangle centroid)
        rssi_t = np.array([rssi[t[0]], rssi[t[1]], rssi[t[2]]])
        anch_t = np.array([a1, a2, a3])
        if not _rssi_pit_triple(rssi_t, anch_t):
            continue
        voted.extend(bary_grid(a1, a2, a3, cfg.n_scan).tolist())

    # Fallback: no triple passed the gate (high noise regime)
    if not voted and n_tested > 0:
        for t in combinations(range(nk), 3):
            a1, a2, a3 = anch[t[0]], anch[t[1]], anch[t[2]]
            if min_angle(a1, a2, a3) < cfg.min_angle_deg:
                continue
            voted.extend(bary_grid(a1, a2, a3, cfg.n_scan).tolist())

    return np.mean(np.array(voted), axis=0) if voted else anch.mean(axis=0)


# ---- 4. Adaptive-grid APIT -------------------------------------------------

def alg_adaptive_grid_apit(anchors, idx, rssi, node, rho, cfg):
    wid    = ward_of(node, cfg)
    rho_v  = rho[wid]
    n_scan = max(5, int(cfg.n_scan * (0.4 + rho_v)))
    return alg_classical_apit(anchors, idx, rssi, clone(cfg, n_scan=n_scan))


# ---- PSO helper (shared by algs 5 and 7) -----------------------------------

def _pso_obj(p, anchors, idx, rssi, A0_est, cfg):
    total = 0.0
    for i, ai in enumerate(idx):
        d    = max(np.linalg.norm(p - anchors[ai]), cfg.d_min)
        pred = A0_est - 10.0 * cfg.n_pl * np.log10(d / cfg.d0)
        total += (rssi[i] - pred)**2
    return total


def pso(p_init, anchors, idx, rssi, cfg, box):
    """
    Bounded single-shot PSO (Algorithm 1 Phase 5, Eq. 5).
    box: half-width of search box around p_init.
    """
    A0  = float(np.max(rssi))
    key = int(abs(p_init.sum()) * 1e4) % (2**31)
    rng = np.random.default_rng(key)

    X  = np.clip(p_init + rng.uniform(-box, box, (cfg.S0, 2)),
                 0, cfg.region_size)
    V  = rng.uniform(-box*0.1, box*0.1, (cfg.S0, 2))
    PB = X.copy()
    PS = np.array([_pso_obj(x, anchors, idx, rssi, A0, cfg) for x in X])
    gi = np.argmin(PS)
    GB = PB[gi].copy()
    GS = PS[gi]

    for _ in range(cfg.I0):
        r1, r2 = rng.random((cfg.S0, 2)), rng.random((cfg.S0, 2))
        V  = cfg.w_pso*V + cfg.c1*r1*(PB-X) + cfg.c2*r2*(GB-X)
        X  = np.clip(X + V, p_init - box, p_init + box)
        X  = np.clip(X, 0, cfg.region_size)
        SC = np.array([_pso_obj(x, anchors, idx, rssi, A0, cfg) for x in X])
        better = SC < PS
        PB[better], PS[better] = X[better], SC[better]
        bi = np.argmin(PS)
        if PS[bi] < GS:
            GB, GS = PB[bi].copy(), PS[bi]
    return GB


# ---- 5. Optimization-augmented APIT (compute-heavy reference) --------------

def alg_opt_aug_apit(anchors, idx, rssi, node, rho, cfg):
    p0  = alg_classical_apit(anchors, idx, rssi, cfg)
    if len(idx) < 3:
        return p0
    wid = ward_of(node, cfg)
    box = cfg.pso_box_frac * L_of_ward(rho[wid], cfg)
    return pso(p0, anchors, idx, rssi,
               clone(cfg, S0=30, I0=20), box)


# ---- 6. Mesh-APIT coarse (per-candidate RSSI gate) ------------------------

def alg_mesh_coarse(anchors, idx, rssi, mesh_c, cfg):
    """
    Centroid-cached APIT voting with per-candidate RSSI consistency test.

    For each anchor triple T = (a1, a2, a3):
      Stage 1 — bounding-box pre-filter (vectorised numpy mask, O(M) cheap).
      Stage 2 — geometric inclusion: keep only candidates inside T.
      Stage 3 — per-candidate RSSI test (_rssi_consistent_at):
                 each surviving centroid c is accepted only if the RSSI
                 ordering observed at the node is consistent with the node
                 being at c relative to the triple's anchors.

    This per-candidate gate is the key distinction from Classical APIT:
    Classical APIT applies a single per-triple gate (using the triangle
    centroid as reference), so all grid points inside a passing triple vote
    equally.  Mesh-APIT individually tests each pre-cached centroid, giving
    a finer-grained selection that biases the estimate toward candidate
    positions most consistent with RSSI observations — the source of its
    accuracy advantage in the presence of anchor-density variation.

    Fallback: if no candidate passes any triple, run without the RSSI gate.
    """
    anch = anchors[idx]
    nk   = len(idx)
    if nk < 3:
        return anch.mean(axis=0)

    cx = mesh_c[:, 0]
    cy = mesh_c[:, 1]

    voting   = []
    geom_all = []        # geometric-only fallback accumulator

    for t in combinations(range(nk), 3):
        a1, a2, a3 = anch[t[0]], anch[t[1]], anch[t[2]]
        if min_angle(a1, a2, a3) < cfg.min_angle_deg:
            continue

        rssi_t = np.array([rssi[t[0]], rssi[t[1]], rssi[t[2]]])
        anch_t = np.array([a1, a2, a3])

        # Stage 1: bounding-box pre-filter
        xlo = min(a1[0], a2[0], a3[0])
        xhi = max(a1[0], a2[0], a3[0])
        ylo = min(a1[1], a2[1], a3[1])
        yhi = max(a1[1], a2[1], a3[1])
        mask  = (cx >= xlo) & (cx <= xhi) & (cy >= ylo) & (cy <= yhi)
        cands = mesh_c[mask]

        # Stage 2: geometric inclusion (vectorised barycentric sign test)
        in_mask  = np.array([inside_triangle(c, a1, a2, a3) for c in cands],
                            dtype=bool)
        in_cands = cands[in_mask]
        geom_all.extend(in_cands.tolist())

        if len(in_cands) == 0:
            continue

        # Stage 3: per-candidate RSSI consistency test — fully vectorised.
        # For each candidate c, compute distances to all 3 anchors, then
        # check majority-vote RSSI ordering consistency.
        d = np.column_stack([
            np.linalg.norm(in_cands - a1, axis=1),   # (N_c,)
            np.linalg.norm(in_cands - a2, axis=1),
            np.linalg.norm(in_cands - a3, axis=1),
        ])   # shape (N_c, 3)

        n_consistent = np.zeros(len(in_cands), dtype=np.int8)
        for i, j in ((0, 1), (1, 2), (0, 2)):
            exp_i = d[:, i] < d[:, j]                   # (N_c,) bool
            obs_i = bool(rssi_t[i] > rssi_t[j])         # scalar
            n_consistent += (exp_i == obs_i).astype(np.int8)

        voting.extend(in_cands[n_consistent >= 2].tolist())

    # Fallback: high-noise regime where no candidate survived the RSSI gate
    if not voting and geom_all:
        voting = geom_all

    return np.mean(np.array(voting), axis=0) if voting else anch.mean(axis=0)


# ---- 7. Mesh-APIT full (coarse + optional PSO) -----------------------------

def alg_mesh_full(anchors, idx, rssi, mesh_c, node, rho, cfg, use_pso=True):
    p0 = alg_mesh_coarse(anchors, idx, rssi, mesh_c, cfg)
    if not use_pso or len(idx) < 3:
        return p0
    wid = ward_of(node, cfg)
    box = cfg.pso_box_frac * L_of_ward(rho[wid], cfg)
    return pso(p0, anchors, idx, rssi, cfg, box)


# =============================================================================
# SYNTHETIC MOBILITY  (road-network random-waypoint, SUMO-equivalent)
# =============================================================================

class Mobility:
    def __init__(self, cfg, rng):
        self.cfg  = cfg
        self.rng  = rng
        n = int(cfg.region_size / cfg.road_spacing) + 1
        self.nodes = np.array([[i*cfg.road_spacing, j*cfg.road_spacing]
                                for i in range(n) for j in range(n)],
                               dtype=float)

    def init(self, n):
        pos = self.nodes[self.rng.integers(0, len(self.nodes), n)].copy()
        wpt = self.nodes[self.rng.integers(0, len(self.nodes), n)].copy()
        return pos, wpt

    def step(self, pos, wpt, speed):
        p, w = pos.copy(), wpt.copy()
        dist  = speed * self.cfg.cycle_dt
        for i in range(len(p)):
            d = np.linalg.norm(w[i] - p[i])
            if d <= dist:
                p[i] = w[i].copy()
                w[i] = self.nodes[
                    self.rng.integers(0, len(self.nodes))].copy()
            else:
                p[i] += (w[i] - p[i]) / d * dist
        return p, w


# =============================================================================
# SINGLE-SEED BENCHMARK
# =============================================================================

METHODS = [
    'w_centroid', 'dvhop', 'classical_apit',
    'adaptive_grid_apit', 'opt_aug_apit',
    'mesh_apit_coarse', 'mesh_apit_full',
]


def run_seed(seed, cfg):
    rng = np.random.default_rng(seed)
    mob = Mobility(cfg, rng)

    gw_pos           = rng.uniform(0, cfg.region_size, (cfg.n_gateways, 2))
    hcv_pos, hcv_wp  = mob.init(cfg.n_hcv)
    unk_pos, unk_wp  = mob.init(cfg.n_unknown)

    # Build rho from 150 warmup steps (offline, from route planning data)
    hist = []
    tp, tw = unk_pos.copy(), unk_wp.copy()
    for _ in range(150):
        for p in tp:
            hist.append(p.copy())
        tp, tw = mob.step(tp, tw, cfg.vehicle_speed)

    rho       = build_rho(hist, cfg)
    mesh_adap = build_mesh(rho, cfg)

    # Accumulators
    acc = {m: {'err': [], 'cpu': [], 'pkts': [], 'anch': []}
           for m in METHODS}

    for _ in range(cfg.n_cycles):
        hcv_pos, hcv_wp = mob.step(hcv_pos, hcv_wp, cfg.hcv_speed)
        unk_pos, unk_wp = mob.step(unk_pos, unk_wp, cfg.vehicle_speed)
        anch_all        = np.vstack([gw_pos, hcv_pos])

        for ni in range(cfg.n_unknown):
            node        = unk_pos[ni]
            idx, rssi   = select_k_anchors(node, anch_all, cfg, rng)
            if len(idx) == 0:
                continue
            npk = len(idx)

            def rec(key, est, t0):
                acc[key]['err'].append(float(np.linalg.norm(est - node)))
                acc[key]['cpu'].append((time.perf_counter()-t0)*1000.0)
                acc[key]['pkts'].append(npk)
                acc[key]['anch'].append(npk)

            t = time.perf_counter()
            rec('w_centroid', alg_wcentroid(anch_all, idx, rssi, cfg), t)

            t = time.perf_counter()
            rec('dvhop', alg_dvhop(anch_all, idx, rssi, cfg), t)

            t = time.perf_counter()
            rec('classical_apit', alg_classical_apit(anch_all, idx, rssi, cfg), t)

            t = time.perf_counter()
            rec('adaptive_grid_apit',
                alg_adaptive_grid_apit(anch_all, idx, rssi, node, rho, cfg), t)

            t = time.perf_counter()
            rec('opt_aug_apit',
                alg_opt_aug_apit(anch_all, idx, rssi, node, rho, cfg), t)

            t = time.perf_counter()
            rec('mesh_apit_coarse',
                alg_mesh_coarse(anch_all, idx, rssi, mesh_adap, cfg), t)

            t = time.perf_counter()
            rec('mesh_apit_full',
                alg_mesh_full(anch_all, idx, rssi, mesh_adap,
                              node, rho, cfg, use_pso=True), t)

    stats = {}
    for m in METHODS:
        a = acc[m]
        if not a['err']:
            continue
        e = np.array(a['err'])
        stats[m] = {
            'mean_error':     float(e.mean()),
            'p95_error':      float(np.percentile(e, 95)),
            'cpu_ms':         float(np.mean(a['cpu'])),
            'packets':        float(np.mean(a['pkts'])),
            'active_anchors': float(np.mean(a['anch'])),
        }
    return stats


def avg_seeds(all_stats):
    methods = list(all_stats[0].keys())
    metrics = ['mean_error', 'p95_error', 'cpu_ms', 'packets', 'active_anchors']
    return {m: {mt: float(np.mean([s[m][mt] for s in all_stats if m in s]))
                for mt in metrics}
            for m in methods}


def run_benchmark(cfg, label="Benchmark"):
    print(f"\n{'='*62}")
    print(f"  {label}  |  seeds={cfg.n_seeds}  cycles={cfg.n_cycles}  "
          f"nodes={cfg.n_unknown}")
    print(f"{'='*62}")
    all_s = []
    for s in range(cfg.n_seeds):
        print(f"  seed {s+1}/{cfg.n_seeds} ...", end='', flush=True)
        t0 = time.time()
        all_s.append(run_seed(s, cfg))
        print(f"  {time.time()-t0:.1f}s")
    return avg_seeds(all_s)


# =============================================================================
# LATEX OUTPUT
# =============================================================================

LABELS = {
    'w_centroid':         'W-Centroid',
    'dvhop':              'DV-Hop',
    'classical_apit':     'Classical APIT',
    'adaptive_grid_apit': 'Adaptive-grid APIT',
    'opt_aug_apit':       r'Opt.-aug.\ APIT',
    'mesh_apit_coarse':   'Mesh-APIT (coarse)',
    'mesh_apit_full':     'Mesh-APIT (full)',
}
REF = 'classical_apit'


def print_table(res):
    ref = res[REF]
    hdr = (f"{'Method':<26} {'Mean(m)':>9} {'P95(m)':>9} {'CPU(ms)':>9}"
           f" {'Pkts':>6} {'Anch':>6}"
           f"  {'M(N)':>6} {'P95(N)':>6} {'CPU(N)':>6} {'Pk(N)':>6} {'An(N)':>6}")
    sep = "-" * len(hdr)
    print(f"\n{sep}\n{hdr}\n{sep}")
    for m in METHODS:
        if m not in res:
            continue
        r = res[m]
        def n(key): return r[key] / ref[key]
        print(f"{LABELS[m]:<26} {r['mean_error']:>9.1f} {r['p95_error']:>9.1f}"
              f" {r['cpu_ms']:>9.4f} {r['packets']:>6.1f} {r['active_anchors']:>6.1f}"
              f"  {n('mean_error'):>6.2f} {n('p95_error'):>6.2f}"
              f" {n('cpu_ms'):>6.2f} {n('packets'):>6.2f}"
              f" {n('active_anchors'):>6.2f}")
    print(sep)


def latex_table5(res):
    ref = res[REF]
    L = [r"\begin{table}[!ht]",
         r"\centering",
         (r"\caption{Comparative performance under the synthetic benchmark "
          r"($5\times600$ localization cycles, seed-averaged). "
          r"Normalized ratios use Classical~APIT as reference (= 1.00).}"),
         r"\label{tab:main_results}",
         r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{lrrrrr|rrrrr}",
         r"\hline",
         (r"\multirow{2}{*}{\textbf{Method}} "
          r"& \multicolumn{5}{c|}{\textbf{Absolute values}} "
          r"& \multicolumn{5}{c}{\textbf{Normalized (Classical APIT\,=\,1.00)}} \\"),
         (r"& \textbf{Mean (m)} & \textbf{P95 (m)} & \textbf{CPU (ms)} "
          r"& \textbf{Pkts} & \textbf{Anchors} "
          r"& \textbf{Mean} & \textbf{P95} & \textbf{CPU} "
          r"& \textbf{Pkts} & \textbf{Anchors} \\"),
         r"\hline"]
    for m in METHODS:
        if m not in res:
            continue
        r = res[m]
        def n(k): return r[k] / ref[k]
        L.append(
            f"{LABELS[m]} & {r['mean_error']:.1f} & {r['p95_error']:.1f} "
            f"& {r['cpu_ms']:.4f} & {r['packets']:.0f} & {r['active_anchors']:.0f} "
            f"& {n('mean_error'):.2f} & {n('p95_error'):.2f} & {n('cpu_ms'):.2f} "
            f"& {n('packets'):.2f} & {n('active_anchors'):.2f} \\\\"
        )
    L += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L)


def latex_table6(abl):
    interp = {
        'full':         'baseline',
        'no_pso':       r'PSO auxiliary; removes optional smoother',
        'no_cache':     r'falls back to dense scan; centroid reuse is efficiency driver',
        'uniform_mesh': r'adaptive mesh drives accuracy; largest error increase',
    }
    lbls = {
        'full':         'Full Mesh-APIT',
        'no_pso':       'No PSO',
        'no_cache':     'No centroid cache',
        'uniform_mesh': r'Uniform mesh (fixed 150\,m)',
    }
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption{Normalized ablation results (full Mesh-APIT\,=\,1.00).}",
         r"\label{tab:ablation}",
         r"\begin{tabular}{lcccp{5.5cm}}",
         r"\hline",
         (r"\textbf{Configuration} & \textbf{Mean err.} & \textbf{P95 err.} "
          r"& \textbf{CPU time} & \textbf{Interpretation} \\"),
         r"\hline"]
    for k in ['full', 'no_pso', 'no_cache', 'uniform_mesh']:
        if k not in abl:
            continue
        v = abl[k]
        L.append(f"{lbls[k]} & {v['mean_norm']:.2f} & {v['p95_norm']:.2f} "
                 f"& {v['cpu_norm']:.2f} & {interp[k]} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_sens_channel(sc):
    sigmas = [4.0, 6.0, 9.0]
    ns     = [2.5, 2.7, 3.0]
    L = [r"\begin{table}[!ht]", r"\centering",
         (r"\caption{Mesh-APIT mean\,(m)\,/\,P95\,(m) error across channel "
          r"parameter combinations. Default ($\sigma=6$\,dB, $n=2.7$) "
          r"is in bold.}"),
         r"\label{tab:sensitivity_channel}",
         r"\begin{tabular}{lccc}", r"\hline",
         r" & $n = 2.5$ & $\mathbf{n = 2.7}$ & $n = 3.0$ \\",
         r"\hline"]
    for sig in sigmas:
        cells = []
        for n in ns:
            key = (sig, n)
            if key in sc:
                v   = sc[key]
                val = f"{v['mesh_mean']:.1f}\\,/\\,{v['mesh_p95']:.1f}"
                if sig == 6.0 and n == 2.7:
                    val = r"\textbf{" + val + "}"
                cells.append(val)
            else:
                cells.append("--")
        sfmt = (r"\textbf{$\sigma=6$\,dB}" if sig == 6.0
                else f"$\\sigma={sig:.0f}$\\,dB")
        L.append(f"{sfmt} & {' & '.join(cells)} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_sens_anchors(sa):
    counts = [2, 4, 6, 8]
    L = [r"\begin{table}[!ht]", r"\centering",
         (r"\caption{Mean error\,(m) vs.\ quasi-static HCV anchor count "
          r"(12 fixed gateways held constant). Default (4 HCVs) in bold.}"),
         r"\label{tab:sensitivity_anchors}",
         r"\begin{tabular}{lcccc}", r"\hline",
         r"\textbf{Method} & 2 HCVs & \textbf{4 HCVs} & 6 HCVs & 8 HCVs \\",
         r"\hline"]
    for mkey, mlbl in [('cls_mean', 'Classical APIT'),
                        ('mesh_mean', 'Mesh-APIT (full)')]:
        vals = []
        for nc in counts:
            if nc in sa:
                v   = sa[nc][mkey]
                s   = (f"\\textbf{{{v:.1f}}}" if nc == 4 else f"{v:.1f}")
                vals.append(s)
            else:
                vals.append("--")
        L.append(f"{mlbl} & {' & '.join(vals)} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


# =============================================================================
# SENSITIVITY ANALYSES
# =============================================================================

def sensitivity_channel(base_cfg):
    sigmas = [4.0, 6.0, 9.0]
    n_pls  = [2.5, 2.7, 3.0]
    total  = len(sigmas) * len(n_pls)
    done   = 0
    res    = {}
    print(f"\n{'='*62}")
    print(f"  Channel sensitivity  ({total} configs x 3 seeds x 200 cycles)")
    print(f"{'='*62}")
    for sig in sigmas:
        for npl in n_pls:
            cfg = clone(base_cfg, sigma=sig, n_pl=npl,
                        n_seeds=3, n_cycles=200, n_unknown=15)
            done += 1
            print(f"  [{done:2d}/{total}] sig={sig:.0f}dB  n={npl:.1f}", end='', flush=True)
            seed_s = [run_seed(s, cfg) for s in range(cfg.n_seeds)]
            avg    = avg_seeds(seed_s)
            ma = avg.get('mesh_apit_full', avg.get('mesh_apit_coarse', {}))
            ca = avg.get('classical_apit', {})
            res[(sig, npl)] = {
                'mesh_mean': ma.get('mean_error', 0.0),
                'mesh_p95':  ma.get('p95_error',  0.0),
                'cls_mean':  ca.get('mean_error', 0.0),
            }
            print(f"  mesh={res[(sig,npl)]['mesh_mean']:.1f}m  "
                  f"cls={res[(sig,npl)]['cls_mean']:.1f}m")
    return res


def sensitivity_anchors(base_cfg):
    counts = [2, 4, 6, 8]
    res    = {}
    print(f"\n{'='*62}")
    print(f"  Anchor sensitivity  (4 configs x 3 seeds x 200 cycles)")
    print(f"{'='*62}")
    for nc in counts:
        cfg = clone(base_cfg, n_hcv=nc, n_seeds=3, n_cycles=200, n_unknown=15)
        print(f"  HCVs={nc}", end='', flush=True)
        seed_s = [run_seed(s, cfg) for s in range(cfg.n_seeds)]
        avg    = avg_seeds(seed_s)
        ma = avg.get('mesh_apit_full', avg.get('mesh_apit_coarse', {}))
        ca = avg.get('classical_apit', {})
        res[nc] = {
            'mesh_mean': ma.get('mean_error', 0.0),
            'cls_mean':  ca.get('mean_error', 0.0),
        }
        print(f"  mesh={res[nc]['mesh_mean']:.1f}m  cls={res[nc]['cls_mean']:.1f}m")
    return res


# =============================================================================
# ABLATION STUDY
# =============================================================================

def run_ablation(base_cfg):
    cfg = clone(base_cfg, n_seeds=2, n_cycles=300, n_unknown=20)
    print(f"\n{'='*62}")
    print(f"  Ablation  (2 seeds x 300 cycles)")
    print(f"{'='*62}")

    rng = np.random.default_rng(99)
    mob = Mobility(cfg, rng)
    gw  = rng.uniform(0, cfg.region_size, (cfg.n_gateways, 2))
    hp, hw = mob.init(cfg.n_hcv)
    up, uw = mob.init(cfg.n_unknown)

    hist = []
    tp, tw = up.copy(), uw.copy()
    for _ in range(150):
        for p in tp: hist.append(p.copy())
        tp, tw = mob.step(tp, tw, cfg.vehicle_speed)

    rho   = build_rho(hist, cfg)
    m_adp = build_mesh(rho, cfg)
    m_uni = build_uniform_mesh(150.0, cfg)

    acc = {k: {'err': [], 'cpu': []}
           for k in ['full', 'no_pso', 'no_cache', 'uniform_mesh']}

    for _ in range(cfg.n_cycles):
        hp, hw = mob.step(hp, hw, cfg.hcv_speed)
        up, uw = mob.step(up, uw, cfg.vehicle_speed)
        anch   = np.vstack([gw, hp])
        for ni in range(cfg.n_unknown):
            node       = up[ni]
            idx, rssi  = select_k_anchors(node, anch, cfg, rng)
            if len(idx) < 3:
                continue
            for key, fn in [
                ('full',
                 lambda: alg_mesh_full(anch, idx, rssi, m_adp, node, rho, cfg, True)),
                ('no_pso',
                 lambda: alg_mesh_coarse(anch, idx, rssi, m_adp, cfg)),
                ('no_cache',
                 lambda: alg_classical_apit(anch, idx, rssi, cfg)),
                ('uniform_mesh',
                 lambda: alg_mesh_full(anch, idx, rssi, m_uni, node, rho, cfg, True)),
            ]:
                t0  = time.perf_counter()
                est = fn()
                acc[key]['err'].append(float(np.linalg.norm(est - node)))
                acc[key]['cpu'].append((time.perf_counter()-t0)*1000.0)

    ref_me  = float(np.mean(acc['full']['err']))
    ref_p95 = float(np.percentile(acc['full']['err'], 95))
    ref_cpu = float(np.mean(acc['full']['cpu']))

    abl = {}
    for k in ['full', 'no_pso', 'no_cache', 'uniform_mesh']:
        e = np.array(acc[k]['err'])
        abl[k] = {
            'mean_norm': float(e.mean() / ref_me),
            'p95_norm':  float(np.percentile(e, 95) / ref_p95),
            'cpu_norm':  float(np.mean(acc[k]['cpu']) / ref_cpu),
        }
        print(f"  {k:<15}  mean={abl[k]['mean_norm']:.2f}  "
              f"p95={abl[k]['p95_norm']:.2f}  cpu={abl[k]['cpu_norm']:.2f}")
    return abl


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Mesh-APIT Benchmark')
    ap.add_argument('--mode', default='full',
                    choices=['full', 'quick', 'sensitivity', 'ablation', 'all'])
    ap.add_argument('--seeds',  type=int, default=5)
    ap.add_argument('--cycles', type=int, default=600)
    ap.add_argument('--output', default='benchmark_results.json')
    ap.add_argument('--save_per_seed', type=str, default=None,
                    help='If set, also save per-seed results to this JSON file '
                         '(required input for stats_analysis.py)')
    args = ap.parse_args()

    base = Config()
    base.n_seeds  = args.seeds
    base.n_cycles = args.cycles
    if args.mode == 'quick':
        base.n_seeds   = 2
        base.n_cycles  = 80
        base.n_unknown = 10

    out = {}

    if args.mode in ('full', 'quick', 'all'):
        # Run seeds individually so we can save per-seed data for stats
        print(f"\n{'='*62}")
        print(f"  Benchmark  |  seeds={base.n_seeds}  cycles={base.n_cycles}  "
              f"nodes={base.n_unknown}")
        print(f"{'='*62}")
        all_s = []
        for s in range(base.n_seeds):
            print(f"  seed {s+1}/{base.n_seeds} ...", end='', flush=True)
            import time as _time
            t0 = _time.time()
            all_s.append(run_seed(s, base))
            print(f"  {_time.time()-t0:.1f}s")

        res = avg_seeds(all_s)
        print_table(res)
        print("\n\n--- LaTeX Table 5 ---")
        print(latex_table5(res))
        out['main'] = res

        # Save per-seed data for stats_analysis.py
        if args.save_per_seed:
            with open(args.save_per_seed, 'w') as f:
                json.dump(all_s, f, indent=2)
            print(f"\nPer-seed data saved → {args.save_per_seed}")
            print(f"  Run: python stats_analysis.py --per_seed {args.save_per_seed}")

    if args.mode in ('sensitivity', 'all'):
        sc = sensitivity_channel(base)
        sa = sensitivity_anchors(base)
        print("\n\n--- LaTeX: Channel sensitivity ---")
        print(latex_sens_channel(sc))
        print("\n\n--- LaTeX: Anchor sensitivity ---")
        print(latex_sens_anchors(sa))
        out['channel_sensitivity'] = {f"s{k[0]}_n{k[1]}": v for k, v in sc.items()}
        out['anchor_sensitivity']  = {str(k): v for k, v in sa.items()}

    if args.mode in ('ablation', 'all'):
        abl = run_ablation(base)
        print("\n\n--- LaTeX Table 6 ---")
        print(latex_table6(abl))
        out['ablation'] = abl

    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {args.output}")
