#!/usr/bin/env python3
"""
aernouts_eval.py  (v2)
======================
Evaluates Mesh-APIT coarse, Classical APIT, Weighted Centroid, and DV-Hop
on the Aernouts et al. LoRaWAN / Sigfox dataset (Antwerp 2019 and similar).

Supported column formats
------------------------
Format A — Antwerp 2019 (typical):
    bs 1, bs 2, …, bs N,  lat,  lon
    "bs X" = RSSI from base-station X  (NaN / empty = not received)

Format B — 2018 Zenodo release:
    lat, lon, bs_id_1, rssi_1, bs_id_2, rssi_2, …

Format C — any CSV with columns whose names contain 'rssi', 'signal', or 'snr'

The loader auto-detects the format.  Always run --inspect first to confirm.

Usage
-----
    python aernouts_eval.py --lorawan lorawan_antwerp_2019_dataset.csv --inspect
    python aernouts_eval.py --lorawan lorawan_antwerp_2019_dataset.csv
    python aernouts_eval.py --sigfox  sigfox_antwerp.csv
    python aernouts_eval.py --lorawan lorawan.csv --max_gw 12 --k 5 --output out.json
"""

import argparse
import csv
import json
import re
import sys
import time
from itertools import combinations

import numpy as np

# ── import algorithm implementations ─────────────────────────────────────────
try:
    from mesh_apit_benchmark import (
        Config, clone,
        build_rho, build_mesh,
        alg_wcentroid, alg_dvhop,
        alg_classical_apit, alg_mesh_coarse,
        inside_triangle, min_angle,
        L_of_ward, ward_of,
    )
    _BENCH = True
except ImportError:
    _BENCH = False


# ── embedded fallback algorithms (if benchmark file not present) ──────────────
if not _BENCH:
    class Config:
        region_size=None; n_gateways=12; n_hcv=0; n_unknown=0
        A0=-120.0; d0=1.0; n_pl=3.0; sigma=8.0; rssi_floor=-160.0; d_min=1.0
        k=5; min_angle_deg=10.0
        l_min=100.0; l_max=2000.0; eta=800.0; n_scan=10
        S0=10; I0=5; w_pso=0.5; c1=1.5; c2=1.5; pso_box_frac=0.5
        n_wards_side=5; road_spacing=1000.0; cycle_dt=30.0

    def clone(cfg, **kw):
        c=Config(); c.__dict__.update(cfg.__dict__)
        for k,v in kw.items(): setattr(c,k,v)
        return c

    def min_angle(a1, a2, a3):
        vs=[a1,a2,a3]; ss=[np.linalg.norm(vs[(i+1)%3]-vs[i]) for i in range(3)]
        if any(s<1e-8 for s in ss): return 0.0
        ang=[]
        for i in range(3):
            a,b,c=ss[i],ss[(i+1)%3],ss[(i+2)%3]
            ang.append(np.degrees(np.arccos(np.clip((a**2+b**2-c**2)/(2*a*b+1e-12),-1,1))))
        return min(ang)

    def inside_triangle(p, a1, a2, a3):
        vs=[a1,a2,a3]; sg=[]
        for m in range(3):
            e=vs[(m+1)%3]-vs[m]; t=p-vs[m]
            sg.append(np.sign(e[0]*t[1]-e[1]*t[0]))
        return all(s>=0 for s in sg) or all(s<=0 for s in sg)

    def ward_of(pos, cfg):
        ws=cfg.region_size/cfg.n_wards_side
        wi=int(np.clip(pos[0]/ws,0,cfg.n_wards_side-1))
        wj=int(np.clip(pos[1]/ws,0,cfg.n_wards_side-1))
        return wi*cfg.n_wards_side+wj

    def L_of_ward(rv, cfg):
        return float(np.clip(cfg.eta/np.sqrt(rv+1e-6),cfg.l_min,cfg.l_max))

    def build_rho(hist, cfg):
        from scipy.spatial import Delaunay as _D
        nw=cfg.n_wards_side; nw2=nw*nw
        v=np.zeros(nw2)
        for p in hist: v[ward_of(p,cfg)]+=1
        return 0.5*np.ones(nw2)/1.0 + 0.5*v/(v.max()+1e-12)

    def build_mesh(rho, cfg):
        from scipy.spatial import Delaunay
        nw=cfg.n_wards_side; ws=cfg.region_size/nw; pts=set()
        for wi in range(nw):
            for wj in range(nw):
                L=L_of_ward(rho[wi*nw+wj],cfg); np_=max(2,int(ws/L)+1)
                for x in np.linspace(wi*ws,(wi+1)*ws,np_):
                    for y in np.linspace(wj*ws,(wj+1)*ws,np_):
                        pts.add((round(x,1),round(y,1)))
        pa=np.array(list(pts)); tri=Delaunay(pa)
        return np.array([pa[s].mean(axis=0) for s in tri.simplices])

    def alg_wcentroid(anchors, idx, rssi, cfg):
        w=np.maximum(rssi-cfg.rssi_floor,1e-6)
        return np.average(anchors[idx],weights=w,axis=0)

    def alg_classical_apit(anchors, idx, rssi, cfg):
        anch=anchors[idx]; nk=len(idx)
        if nk<3: return alg_wcentroid(anchors,idx,rssi,cfg)
        voted=[]
        for t in combinations(range(nk),3):
            a1,a2,a3=anch[t[0]],anch[t[1]],anch[t[2]]
            if min_angle(a1,a2,a3)<cfg.min_angle_deg: continue
            n=cfg.n_scan
            for i in range(n+1):
                for j in range(n+1-i):
                    u,v=i/n,j/n; voted.append(u*a1+v*a2+(1-u-v)*a3)
        return np.mean(np.array(voted),axis=0) if voted else anch.mean(axis=0)

    def alg_mesh_coarse(anchors, idx, rssi, mesh_c, cfg):
        anch=anchors[idx]; nk=len(idx)
        if nk<3: return anch.mean(axis=0)
        cx,cy=mesh_c[:,0],mesh_c[:,1]; voting=[]
        for t in combinations(range(nk),3):
            a1,a2,a3=anch[t[0]],anch[t[1]],anch[t[2]]
            if min_angle(a1,a2,a3)<cfg.min_angle_deg: continue
            xlo,xhi=min(a1[0],a2[0],a3[0]),max(a1[0],a2[0],a3[0])
            ylo,yhi=min(a1[1],a2[1],a3[1]),max(a1[1],a2[1],a3[1])
            mask=(cx>=xlo)&(cx<=xhi)&(cy>=ylo)&(cy<=yhi)
            for c in mesh_c[mask]:
                if inside_triangle(c,a1,a2,a3): voting.append(c)
        return np.mean(np.array(voting),axis=0) if voting else anch.mean(axis=0)

    def alg_dvhop(anchors, idx, rssi, cfg):
        anch=anchors[idx]; nk=len(idx)
        if nk<3: return alg_wcentroid(anchors,idx,rssi,cfg)
        d_raw=cfg.d0*10.0**((cfg.A0-rssi)/(10.0*cfg.n_pl))
        d_raw=np.maximum(d_raw,cfg.d_min)
        all_d=[np.linalg.norm(anchors[i]-anchors[j])
               for i in range(len(anchors)) for j in range(i+1,len(anchors))]
        tx=np.percentile(all_d,25) if all_d else 1e6
        hops=np.maximum(1,np.round(d_raw/tx))
        dc=hops*float(np.mean(d_raw/hops))
        ref=anch[0]; rows,rhs=[],[]
        for i in range(1,nk):
            rows.append(-2.0*(anch[i]-ref))
            rhs.append(dc[i]**2-dc[0]**2-np.dot(anch[i],anch[i])+np.dot(ref,ref))
        try:
            est,_,_,_=np.linalg.lstsq(np.array(rows),np.array(rhs),rcond=None)
            est=np.clip(est,0,cfg.region_size)
        except Exception:
            est=np.average(anch,weights=1.0/(dc+1e-6),axis=0)
        return est


# =============================================================================
# COORDINATE PROJECTION
# =============================================================================

def ll_to_xy(lat, lon, lat0, lon0):
    """Equirectangular projection → metres.  Accurate to < 0.1% for < 100 km."""
    R = 6_371_000.0
    x = R * np.radians(lon - lon0) * np.cos(np.radians(lat0))
    y = R * np.radians(lat - lat0)
    return x, y


# =============================================================================
# CSV LOADER  — handles Antwerp 2019 format and 2018 Zenodo format
# =============================================================================

_BS_RE  = re.compile(r'^bs\s*\d+$', re.I)      # matches "bs 1", "BS1", "bs10", …
_LAT_RE = re.compile(r'lat(itude)?$', re.I)
_LON_RE = re.compile(r'lon(gitude)?$|lng$', re.I)


def _find_col(header, pattern):
    for i, h in enumerate(header):
        if pattern.match(h.strip()):
            return i
    return None


def _find_col_substr(header, *substrings):
    for i, h in enumerate(header):
        hl = h.strip().lower()
        if any(s in hl for s in substrings):
            return i
    return None


def load_csv(path, max_gw=None, inspect=False):
    """
    Load an Aernouts-style CSV.

    Returns
    -------
    node_xy    : (N, 2) float  node positions in metres (equirectangular)
    gw_xy      : (G, 2) float  gateway positions in metres (RSSI-weighted centroid
                               estimate, since the dataset does not include GW coords)
    rssi_mat   : (N, G) float  RSSI matrix;  NaN = not received
    origin     : (lat0, lon0)  projection origin
    bs_names   : list[str]     column header for each gateway
    """
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows   = list(reader)

    header_raw = header
    header     = [h.strip() for h in header]
    header_lo  = [h.lower() for h in header]

    # ---- print inspection info -----------------------------------------------
    if inspect:
        print(f"\n{'='*60}")
        print(f"  FILE:    {path}")
        print(f"  ROWS:    {len(rows)}")
        print(f"  COLUMNS: {len(header)}")
        print(f"\n  FULL HEADER:")
        for i, h in enumerate(header):
            print(f"    {i:3d}: {repr(h)}")
        # show first 2 data rows
        print(f"\n  FIRST 2 DATA ROWS:")
        for r in rows[:2]:
            print(f"    {r}")
        print(f"{'='*60}")
        return None, None, None, None, None

    # ---- locate lat / lon columns -------------------------------------------
    lat_col = _find_col(header, _LAT_RE)
    lon_col = _find_col(header, _LON_RE)

    if lat_col is None:
        lat_col = _find_col_substr(header, 'lat', 'latitude')
    if lon_col is None:
        lon_col = _find_col_substr(header, 'lon', 'lng', 'longitude')

    # Last-resort: check last few columns for plausible lat/lon values
    if lat_col is None or lon_col is None:
        for col_idx in reversed(range(len(header))):
            try:
                vals = [float(rows[r][col_idx])
                        for r in range(min(50, len(rows)))
                        if col_idx < len(rows[r]) and rows[r][col_idx].strip()]
                if not vals:
                    continue
                mean_v = float(np.mean(vals))
                # latitude: -90..90
                if lat_col is None and -90 < mean_v < 90 and abs(mean_v) > 1:
                    lat_col = col_idx
                # longitude: -180..180
                elif lon_col is None and -180 < mean_v < 180 and abs(mean_v) > 1:
                    lon_col = col_idx
            except (ValueError, IndexError):
                pass

    if lat_col is None or lon_col is None:
        sys.exit(
            f"[ERROR] Cannot locate lat/lon columns.\n"
            f"  lat_col={lat_col}  lon_col={lon_col}\n"
            f"  Run with --inspect to see all column names and specify manually.")

    # ---- locate RSSI (base-station) columns ---------------------------------
    # Priority 1: columns matching "bs X" pattern
    bs_cols = [i for i, h in enumerate(header) if _BS_RE.match(h)]

    # Priority 2: columns containing 'rssi', 'signal', or 'snr'
    if not bs_cols:
        bs_cols = [i for i, h in enumerate(header_lo)
                   if any(s in h for s in ('rssi', 'signal', 'snr'))]

    # Priority 3: columns that are neither lat nor lon and contain mostly floats
    # (fallback: treat every numeric column except lat/lon as RSSI)
    if not bs_cols:
        skip = {lat_col, lon_col}
        numeric_cols = []
        for ci in range(len(header)):
            if ci in skip:
                continue
            try:
                vals = [float(rows[r][ci])
                        for r in range(min(50, len(rows)))
                        if ci < len(rows[r]) and rows[r][ci].strip() not in ('', 'nan', 'NaN')]
                if len(vals) >= 5:
                    numeric_cols.append(ci)
            except ValueError:
                pass
        bs_cols = numeric_cols

    if max_gw is not None and len(bs_cols) > max_gw:
        # Keep the max_gw columns with the most REAL receptions.
        # Sentinel values (-200, -999, -9999) mean "not received" and must
        # not be counted as valid observations.
        SENTINELS = {'', 'nan', 'NaN', 'NULL', 'null', '-200', '-999', '-9999'}
        SENTINEL_THRESH = -180.0   # any value below this is a sentinel float
        coverage = []
        for ci in bs_cols:
            n_real = 0
            for r in rows:
                if ci >= len(r):
                    continue
                v = r[ci].strip()
                if v in SENTINELS:
                    continue
                try:
                    fv = float(v)
                    if fv > SENTINEL_THRESH:   # real RSSI (e.g. -130, -115, …)
                        n_real += 1
                except ValueError:
                    pass
            coverage.append((ci, n_real))
        coverage.sort(key=lambda x: -x[1])
        bs_cols = sorted([c for c, _ in coverage[:max_gw]])
        print(f"  Top-{max_gw} BS by real reception count:")
        for ci, cnt in sorted(coverage[:max_gw], key=lambda x: x[0]):
            print(f"    col {ci:3d} ({header[ci]:<8}): {cnt:>7} real obs")

    G        = len(bs_cols)
    bs_names = [header[i] for i in bs_cols]

    # ---- parse all rows ------------------------------------------------------
    node_lat, node_lon, rssi_rows = [], [], []

    for row in rows:
        if len(row) < 2:
            continue
        try:
            nlat = float(row[lat_col])
            nlon = float(row[lon_col])
        except (ValueError, IndexError):
            continue
        # sanity check
        if not (-90 < nlat < 90) or not (-180 < nlon < 180):
            continue

        rssi_row = []
        for ci in bs_cols:
            try:
                v = row[ci].strip()
                if v in ('', 'nan', 'NaN', 'NULL', 'null'):
                    rssi_row.append(np.nan)
                else:
                    fv = float(v)
                    # Some datasets store positive RSSI; flip if needed
                    if fv > 10:
                        fv = -fv
                    rssi_row.append(fv)
            except (ValueError, IndexError):
                rssi_row.append(np.nan)

        node_lat.append(nlat)
        node_lon.append(nlon)
        rssi_rows.append(rssi_row)

    if len(node_lat) == 0:
        sys.exit("[ERROR] No valid rows found. Run --inspect to debug column indices.")

    node_lat = np.array(node_lat)
    node_lon = np.array(node_lon)
    rssi_mat = np.array(rssi_rows, dtype=float)   # (N, G)

    # ---- equirectangular projection ------------------------------------------
    lat0, lon0 = float(node_lat.mean()), float(node_lon.mean())
    nx, ny     = ll_to_xy(node_lat, node_lon, lat0, lon0)
    node_xy    = np.column_stack([nx, ny])

    # ---- gateway position estimation -----------------------------------------
    # The Antwerp / Aernouts dataset does NOT provide gateway coordinates.
    # We estimate each gateway's position as the RSSI-weighted centroid of the
    # measurement points that heard it.  Stronger RSSI → closer to the gateway.
    gw_xy = _estimate_gw(node_xy, rssi_mat, G)

    # ---- summary (exclude -200 sentinel from coverage count) ---------------
    real_mask = ~np.isnan(rssi_mat) & (rssi_mat > -180.0)
    coverage  = 100.0 * real_mask.sum() / rssi_mat.size
    avg_bs    = float(real_mask.sum(axis=1).mean())
    print(f"  Lat/lon columns : {lat_col} ({header[lat_col]}), "
          f"{lon_col} ({header[lon_col]})")
    print(f"  BS columns      : {G} columns  [{bs_names[0]} … {bs_names[-1]}]")
    print(f"  Nodes loaded    : {len(node_xy)}")
    print(f"  RSSI coverage   : {coverage:.1f}% real "
          f"(avg {avg_bs:.1f} non-sentinel BS per node)")

    return node_xy, gw_xy, rssi_mat, (lat0, lon0), bs_names


def _estimate_gw(node_xy, rssi_mat, G):
    """
    RSSI-weighted centroid estimation for each gateway.
    Nodes hearing a gateway with stronger RSSI are spatially closer to it.
    """
    gw_xy = np.zeros((G, 2))
    for gi in range(G):
        col   = rssi_mat[:, gi]
        valid = np.where(~np.isnan(col))[0]
        if len(valid) == 0:
            gw_xy[gi] = node_xy.mean(axis=0)
            continue
        r     = col[valid]
        r_min = r.min()
        # Weight: exp(alpha * (RSSI - RSSI_min)); alpha=0.2 gives ~4.5x range
        w     = np.exp(0.2 * (r - r_min))
        gw_xy[gi] = np.average(node_xy[valid], weights=w, axis=0)
    return gw_xy


# =============================================================================
# CONFIG TUNED FOR REAL LPWAN DATA
# =============================================================================

def make_cfg(node_xy, G, k):
    cfg             = Config()
    xs, ys          = node_xy[:, 0], node_xy[:, 1]
    span            = max(xs.max() - xs.min(), ys.max() - ys.min())
    cfg.region_size = float(span * 1.1)
    cfg.n_gateways  = G
    cfg.n_hcv       = 0
    cfg.n_unknown   = len(node_xy)
    # LoRa in Antwerp: typical A0 ≈ -110 dBm at 100 m, n ≈ 2.8–3.2
    cfg.A0          = -110.0
    cfg.d0          = 100.0
    cfg.n_pl        = 3.0
    cfg.sigma       = 8.0
    cfg.rssi_floor  = -160.0    # permissive — real data already pre-filtered
    cfg.k           = k
    cfg.l_min       = max(50.0, cfg.region_size / 300.0)
    cfg.l_max       = cfg.region_size / 8.0
    cfg.eta         = cfg.region_size / 25.0
    cfg.n_scan      = 10
    cfg.n_wards_side = 5
    cfg.road_spacing = cfg.region_size / 8.0
    return cfg


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate(node_xy, gw_xy, rssi_mat, cfg, label="Dataset"):
    """
    Run all four methods on every node in the dataset.
    Uses observed RSSI directly — no synthetic shadowing added.
    """
    N    = len(node_xy)
    rho  = build_rho(list(node_xy[::max(1, N//5000)]), cfg)  # sample for speed
    mesh = build_mesh(rho, cfg)

    methods = ['w_centroid', 'dvhop', 'classical_apit', 'mesh_apit_coarse']
    acc     = {m: {'err': [], 'cpu': []} for m in methods}

    skipped = 0
    for ni in range(N):
        node   = node_xy[ni]
        row_r  = rssi_mat[ni]
        valid  = np.where(~np.isnan(row_r) & (row_r > cfg.rssi_floor))[0]

        if len(valid) < 2:
            skipped += 1
            continue

        # k nearest by RSSI (strongest = closest)
        if len(valid) > cfg.k:
            valid = valid[np.argsort(row_r[valid])[-cfg.k:]]

        idx  = valid.astype(int)
        rssi = row_r[idx]

        for key, fn in [
            ('w_centroid',       lambda: alg_wcentroid(gw_xy, idx, rssi, cfg)),
            ('dvhop',            lambda: alg_dvhop(gw_xy, idx, rssi, cfg)),
            ('classical_apit',   lambda: alg_classical_apit(gw_xy, idx, rssi, cfg)),
            ('mesh_apit_coarse', lambda: alg_mesh_coarse(gw_xy, idx, rssi, mesh, cfg)),
        ]:
            t0  = time.perf_counter()
            est = fn()
            acc[key]['err'].append(float(np.linalg.norm(est - node)))
            acc[key]['cpu'].append((time.perf_counter() - t0) * 1000.0)

        if (ni + 1) % 10000 == 0:
            print(f"    {ni+1:>7d}/{N} nodes …", flush=True)

    print(f"  Evaluated {N - skipped}/{N} nodes  ({skipped} skipped, < 2 BS)")

    results = {}
    for m in methods:
        a = acc[m]
        if not a['err']:
            continue
        e = np.array(a['err'])
        results[m] = {
            'mean_error':   float(e.mean()),
            'median_error': float(np.median(e)),
            'p95_error':    float(np.percentile(e, 95)),
            'cpu_ms':       float(np.mean(a['cpu'])),
            'n_nodes':      int(len(e)),
        }
    return results


# =============================================================================
# OUTPUT
# =============================================================================

_LBLS = {
    'w_centroid':       'W-Centroid',
    'dvhop':            'DV-Hop',
    'classical_apit':   'Classical APIT',
    'mesh_apit_coarse': 'Mesh-APIT (coarse)',
}


def print_table(results, label):
    print(f"\n{'='*64}")
    print(f"  {label}")
    print(f"{'='*64}")
    print(f"{'Method':<22} {'Mean(m)':>9} {'Median(m)':>10} "
          f"{'P95(m)':>9} {'CPU(ms)':>9} {'Nodes':>7}")
    print("-" * 64)
    for m, r in results.items():
        lbl = _LBLS.get(m, m)
        print(f"{lbl:<22} {r['mean_error']:>9.1f} {r['median_error']:>10.1f} "
              f"{r['p95_error']:>9.1f} {r['cpu_ms']:>9.4f} {r['n_nodes']:>7d}")
    print("=" * 64)


def latex_table(res_lora, res_sfx=None, note=""):
    methods = list(res_lora.keys())
    has_sfx = res_sfx is not None and len(res_sfx) > 0

    def cell(r, k): return f"{r.get(k, 0.0):.1f}"

    L = [r"\begin{table}[!ht]", r"\centering",
         (r"\caption{Localization performance on the Aernouts~et~al.\ "
          r"\cite{aernouts2018} real-world LoRaWAN dataset"
          + (" and Sigfox dataset" if has_sfx else "")
          + r". GW positions estimated via RSSI-weighted centroid "
          r"(coordinates not provided in dataset). Errors in metres." + note + r"}"),
         r"\label{tab:aernouts_results}"]

    if has_sfx:
        L += [r"\begin{tabular}{lrrr|rrr}", r"\hline",
              (r"\multirow{2}{*}{\textbf{Method}} "
               r"& \multicolumn{3}{c|}{\textbf{LoRaWAN}} "
               r"& \multicolumn{3}{c}{\textbf{Sigfox}} \\"),
              r"& Mean & Median & P95 & Mean & Median & P95 \\",
              r"\hline"]
        for m in methods:
            rl, rs = res_lora.get(m, {}), res_sfx.get(m, {})
            L.append(f"{_LBLS.get(m,m)} "
                     f"& {cell(rl,'mean_error')} & {cell(rl,'median_error')} & {cell(rl,'p95_error')} "
                     f"& {cell(rs,'mean_error')} & {cell(rs,'median_error')} & {cell(rs,'p95_error')} \\\\")
    else:
        L += [r"\begin{tabular}{lrrr}", r"\hline",
              r"\textbf{Method} & \textbf{Mean (m)} & \textbf{Median (m)} & \textbf{P95 (m)} \\",
              r"\hline"]
        for m in methods:
            r = res_lora.get(m, {})
            L.append(f"{_LBLS.get(m,m)} & {cell(r,'mean_error')} "
                     f"& {cell(r,'median_error')} & {cell(r,'p95_error')} \\\\")

    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Evaluate Mesh-APIT on Aernouts LoRaWAN/Sigfox dataset')
    ap.add_argument('--lorawan', type=str, default=None)
    ap.add_argument('--sigfox',  type=str, default=None)
    ap.add_argument('--max_gw',  type=int, default=12,
                    help='Max gateways (default 12)')
    ap.add_argument('--k',       type=int, default=5,
                    help='Nearest-anchor budget k (default 5)')
    ap.add_argument('--inspect', action='store_true',
                    help='Print CSV structure and exit')
    ap.add_argument('--output',  type=str, default='aernouts_results.json')
    args = ap.parse_args()

    if args.lorawan is None and args.sigfox is None:
        ap.print_help(); sys.exit(1)

    output = {}
    res_lora, res_sfx = {}, {}

    # ── LoRaWAN ───────────────────────────────────────────────────────────────
    if args.lorawan:
        print(f"\nLoading LoRaWAN: {args.lorawan}")
        node_xy, gw_xy, rssi_mat, origin, bs_names = \
            load_csv(args.lorawan, max_gw=args.max_gw, inspect=args.inspect)

        if args.inspect:
            sys.exit(0)

        cfg = make_cfg(node_xy, len(gw_xy), args.k)
        print(f"  Region span: {cfg.region_size/1000:.1f} km")

        # shift to non-negative coordinates
        ox = min(node_xy[:, 0].min(), gw_xy[:, 0].min())
        oy = min(node_xy[:, 1].min(), gw_xy[:, 1].min())
        node_xy -= [ox, oy]
        gw_xy   -= [ox, oy]
        cfg.region_size = float(max(node_xy[:, 0].max(), gw_xy[:, 0].max(),
                                    node_xy[:, 1].max(), gw_xy[:, 1].max()) * 1.05)

        print("  Running evaluation …")
        res_lora = evaluate(node_xy, gw_xy, rssi_mat, cfg, label="LoRaWAN")
        print_table(res_lora, "LoRaWAN results")
        output['lorawan'] = res_lora

    # ── Sigfox ────────────────────────────────────────────────────────────────
    if args.sigfox:
        print(f"\nLoading Sigfox: {args.sigfox}")
        node_xy_s, gw_xy_s, rssi_mat_s, origin_s, bs_names_s = \
            load_csv(args.sigfox, max_gw=args.max_gw, inspect=args.inspect)

        if args.inspect:
            sys.exit(0)

        cfg_s = make_cfg(node_xy_s, len(gw_xy_s), args.k)
        ox = min(node_xy_s[:, 0].min(), gw_xy_s[:, 0].min())
        oy = min(node_xy_s[:, 1].min(), gw_xy_s[:, 1].min())
        node_xy_s -= [ox, oy]
        gw_xy_s   -= [ox, oy]
        cfg_s.region_size = float(
            max(node_xy_s[:, 0].max(), gw_xy_s[:, 0].max(),
                node_xy_s[:, 1].max(), gw_xy_s[:, 1].max()) * 1.05)

        print("  Running evaluation …")
        res_sfx = evaluate(node_xy_s, gw_xy_s, rssi_mat_s, cfg_s, label="Sigfox")
        print_table(res_sfx, "Sigfox results")
        output['sigfox'] = res_sfx

    # ── LaTeX ─────────────────────────────────────────────────────────────────
    if res_lora or res_sfx:
        print("\n\n--- LaTeX: real-dataset table (paste into manuscript) ---")
        print(latex_table(res_lora, res_sfx if res_sfx else None))

    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {args.output}")
