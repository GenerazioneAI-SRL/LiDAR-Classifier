"""
LiDAR Classifier v4.1  —  ASPRS-Aware + Cell-First Fallback
============================================================
Strategia:
  Se il file LAZ contiene classi ASPRS ricche (3=veg_b, 4=veg_m,
  5=veg_a, 6=edificio) le usa come VERITA' ASSOLUTA per quei punti.
  I punti unclassified (class 1) vicini ad edifici ASPRS-6 diventano
  edificio (pareti). Il resto viene classificato con cell-first.

  Se il file ha solo class 1+2 usa tutto cell-first.
"""

import numpy as np
import collections
import laspy
import scipy.ndimage as ndi

try:
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling as RIOResampling
    _HAS_RASTERIO = True
except ImportError:
    _HAS_RASTERIO = False

# ---------------------------------------------------------------------------
CATEGORY_NAMES = {
    "suolo":             "Suolo",
    "strada":            "Strada",
    "vegetazione_bassa": "Vegetazione Bassa",
    "vegetazione_media": "Vegetazione Media",
    "vegetazione_alta":  "Vegetazione Alta",
    "edificio":          "Edificio",
    "acqua":             "Acqua",
    "ponte":             "Ponte",
}

CATEGORY_COLORS = {
    "suolo":             [210, 180, 140],
    "strada":            [160, 160, 160],
    "vegetazione_bassa": [144, 238, 144],
    "vegetazione_media": [ 34, 180,  34],
    "vegetazione_alta":  [  0, 120,   0],
    "edificio":          [255, 140,   0],
    "acqua":             [ 59, 130, 246],
    "ponte":             [160,  32, 240],
}

_UNDEF     = 0
_SUOLO     = 1
_STRADA    = 2
_VEG_B     = 3
_VEG_M     = 4
_VEG_A     = 5
_EDIFICIO  = 6
_ACQUA     = 7
_PONTE     = 8
_ROOF_CAND = 9

_CODE2NAME = {
    _SUOLO: "suolo", _STRADA: "strada",
    _VEG_B: "vegetazione_bassa", _VEG_M: "vegetazione_media",
    _VEG_A: "vegetazione_alta",  _EDIFICIO: "edificio",
    _ACQUA: "acqua",             _PONTE: "ponte",
}

# Mappa ASPRS standard -> nostro codice
_ASPRS2CODE = {3: _VEG_B, 4: _VEG_M, 5: _VEG_A, 6: _EDIFICIO}

# ---------------------------------------------------------------------------
#  DTM da punti ASPRS class-2
# ---------------------------------------------------------------------------
def _dtm(rx, ry, rz, is_gnd, nx, ny):
    gx = rx[is_gnd].astype(np.float64)
    gy = ry[is_gnd].astype(np.float64)
    gz = rz[is_gnd].astype(np.float64)
    if len(gx) == 0:
        return None
    cx = np.clip(gx.astype(np.int32), 0, nx-1)
    cy = np.clip(gy.astype(np.int32), 0, ny-1)
    s = np.zeros((ny, nx), dtype=np.float64)
    c = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(s, (cy, cx), gz)
    np.add.at(c, (cy, cx), 1)
    has = c > 0
    mean_z = np.where(has, s / np.maximum(c, 1), 0.0)
    sl = np.zeros((ny, nx), dtype=np.float64)
    cl = np.zeros((ny, nx), dtype=np.int32)
    low = gz <= mean_z[cy, cx] + 0.10
    np.add.at(sl, (cy[low], cx[low]), gz[low])
    np.add.at(cl, (cy[low], cx[low]), 1)
    dtm = np.full((ny, nx), np.nan)
    hl = cl > 0
    dtm[hl] = sl[hl] / cl[hl]
    empty = np.isnan(dtm)
    if np.any(empty) and not np.all(empty):
        _, idx = ndi.distance_transform_edt(empty, return_indices=True)
        dtm = dtm[tuple(idx)]
    return ndi.uniform_filter(dtm, size=3, mode="nearest")

# ---------------------------------------------------------------------------
#  Ortofoto -> NDVI grid
# ---------------------------------------------------------------------------
def _ndvi_grid(ortho_path, xmin, xmax, ymin, ymax, nx, ny):
    if not _HAS_RASTERIO or not ortho_path:
        return None
    try:
        with rasterio.open(ortho_path) as src:
            tb = src.bounds
            if xmax < tb.left or xmin > tb.right or ymax < tb.bottom or ymin > tb.top:
                print("  [ortho] fuori bounds")
                return None
            x0 = max(xmin, tb.left);  x1 = min(xmax, tb.right)
            y0 = max(ymin, tb.bottom); y1 = min(ymax, tb.top)
            win = from_bounds(x0, y0, x1, y1, src.transform)
            data = src.read(
                out_shape=(src.count, ny, nx),
                resampling=RIOResampling.average,
                window=win,
            ).astype(np.float32)
        nb = data.shape[0]
        R = data[0]
        NIR = data[3] if nb > 3 else None
        if NIR is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                ndvi = np.where(NIR + R > 1, (NIR - R) / (NIR + R), 0.0).astype(np.float32)
        else:
            G = data[1] if nb > 1 else data[0]
            ndvi = np.clip((G - R) / np.maximum(G + R, 1) * 2.0, -1.0, 1.0).astype(np.float32)
        pct = float(np.mean(ndvi > 0.25)) * 100
        print(f"  [ortho] {nx}x{ny}  NDVI>0.25={pct:.1f}%")
        return ndvi
    except Exception as e:
        print(f"  [ortho] errore: {e}")
        return None

# ---------------------------------------------------------------------------
#  Feature grid per cella 1m
# ---------------------------------------------------------------------------
def _feature_grids(rx, ry, rz, intensity, num_returns, hag, is_gnd, nx, ny,
                   mask=None):
    if mask is None:
        mask = np.ones(len(rx), dtype=bool)
    mr_ = rx[mask]; my_ = ry[mask]; mz_ = rz[mask]
    mn_ = num_returns[mask]; mi_ = intensity[mask]; mh_ = hag[mask]
    mg_ = is_gnd[mask]

    cx = np.clip(mr_.astype(np.int32), 0, nx-1)
    cy = np.clip(my_.astype(np.int32), 0, ny-1)
    is_multi = mn_ > 1
    in_air   = mh_ >= 0.5

    n_total  = np.zeros((ny, nx), dtype=np.int32)
    n_mr     = np.zeros((ny, nx), dtype=np.int32)
    n_gnd    = np.zeros((ny, nx), dtype=np.int32)
    sum_hag  = np.zeros((ny, nx), dtype=np.float64)
    max_hag  = np.zeros((ny, nx), dtype=np.float32)
    sum_int  = np.zeros((ny, nx), dtype=np.float64)
    sum_z    = np.zeros((ny, nx), dtype=np.float64)
    sum_z2   = np.zeros((ny, nx), dtype=np.float64)
    n_air    = np.zeros((ny, nx), dtype=np.int32)

    np.add.at(n_total, (cy, cx), 1)
    np.add.at(sum_hag, (cy, cx), mh_.astype(np.float64))
    np.maximum.at(max_hag, (cy, cx), mh_.astype(np.float32))
    if np.any(is_multi):
        np.add.at(n_mr, (cy[is_multi], cx[is_multi]), 1)
    if np.any(mg_):
        np.add.at(n_gnd,   (cy[mg_], cx[mg_]), 1)
        np.add.at(sum_int, (cy[mg_], cx[mg_]), mi_[mg_].astype(np.float64))
    if np.any(in_air):
        np.add.at(sum_z,  (cy[in_air], cx[in_air]), mz_[in_air].astype(np.float64))
        np.add.at(sum_z2, (cy[in_air], cx[in_air]), mz_[in_air].astype(np.float64)**2)
        np.add.at(n_air,  (cy[in_air], cx[in_air]), 1)

    has = n_total > 0
    col_mr   = np.where(has, n_mr / np.maximum(n_total, 1), 0.0).astype(np.float32)
    mean_hag = np.where(has, sum_hag / np.maximum(n_total, 1), 0.0).astype(np.float32)
    mean_int = np.where(n_gnd > 0, sum_int / np.maximum(n_gnd, 1), np.nan).astype(np.float32)
    var = np.where(n_air > 1,
                   sum_z2 / np.maximum(n_air, 1) - (sum_z / np.maximum(n_air, 1))**2,
                   0.0)
    z_std = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
    col_mr_s = ndi.uniform_filter(col_mr.astype(np.float64), size=3, mode="nearest").astype(np.float32)

    return {
        "n_total": n_total, "n_gnd": n_gnd, "n_mr": n_mr,
        "col_mr": col_mr_s, "max_hag": max_hag, "mean_hag": mean_hag,
        "z_std_air": z_std, "mean_int_gnd": mean_int,
        "cx": cx, "cy": cy,
    }

# ---------------------------------------------------------------------------
#  Acqua da void LiDAR
# ---------------------------------------------------------------------------
def _water_cells(n_total_all, nx, ny, min_cells=20):
    void     = n_total_all == 0
    interior = void & ndi.binary_dilation(n_total_all > 0, iterations=3)
    lbl, nb  = ndi.label(interior)
    if nb == 0:
        return np.zeros((ny, nx), dtype=bool)
    sz = np.bincount(lbl.ravel(), minlength=nb+1); sz[0] = 0
    big = np.isin(lbl, np.where(sz >= min_cells)[0])
    valid_n = int(np.sum(sz >= min_cells))
    print(f"  [water] {int(np.sum(big))} celle ({valid_n} blob validi)")
    return ndi.binary_dilation(ndi.binary_closing(big, iterations=2), iterations=2)

# ---------------------------------------------------------------------------
#  Ponte
# ---------------------------------------------------------------------------
def _bridge_cells(cell, water_mask, nx, ny):
    bld = cell == _EDIFICIO
    water_wide  = ndi.binary_dilation(water_mask, iterations=8)
    bridge_zone = ndi.binary_closing(bld & water_wide, iterations=3)
    road_mask   = cell == _STRADA
    lbl, nb = ndi.label(bridge_zone)
    bridge_ids = []
    for bid in range(1, nb+1):
        bm = lbl == bid
        bsz = int(np.sum(bm))
        if bsz < 6: continue
        dil = ndi.binary_dilation(bm, iterations=8)
        road_touch = int(np.sum(dil & road_mask))
        bys, bxs = np.where(bm)
        bh = int(bys.max()-bys.min()+1); bw = int(bxs.max()-bxs.min()+1)
        asp = max(bh, bw) / max(min(bh, bw), 1)
        if road_touch > 5 and asp > 1.3:
            bridge_ids.append(bid)
    if bridge_ids:
        bg = ndi.binary_fill_holes(np.isin(lbl, bridge_ids))
        cell[bg & bld] = _PONTE
        print(f"  [ponti] {int(np.sum(bg & bld))} celle -> ponte")
    else:
        print("  [ponti] nessuno")
    return cell

# ---------------------------------------------------------------------------
#  Smooth celle
# ---------------------------------------------------------------------------
def _smooth_cells(cell, nx, ny, window=5):
    N = 10
    STABLE     = {_ACQUA, _PONTE}
    NO_BLD_VEG = {_VEG_B, _VEG_M, _VEG_A}

    has_code = np.zeros((N, ny, nx), dtype=np.float32)
    for cd in range(1, N):
        if cd == _ROOF_CAND: continue
        m = cell == cd
        if np.any(m):
            has_code[cd][m] = 1.0

    sm = np.zeros_like(has_code)
    for cd in range(1, N):
        if cd == _ROOF_CAND: continue
        sm[cd] = ndi.uniform_filter(has_code[cd], size=window, mode="nearest")

    neigh    = np.argmax(sm, axis=0).astype(np.uint8)
    strength = np.max(sm, axis=0)
    new_cell = cell.copy()
    change   = (neigh != cell) & (strength > 0.60) & (neigh > 0)

    for s in STABLE:
        change[cell == s] = False
        change[neigh == s] = False
    for v in {_VEG_B, _VEG_M, _VEG_A}:
        change[(cell == v) & (neigh == _STRADA)] = False
        change[(cell == _STRADA) & (neigh == v)] = False  # strade non diventano veg
    for v in NO_BLD_VEG:
        change[(cell == _EDIFICIO) & (neigh == v)] = False

    new_cell[change] = neigh[change]
    nc = int(np.sum(change))
    if nc: print(f"  [smooth] {nc} celle reclassificate")
    return new_cell

# ---------------------------------------------------------------------------
#  MODALITA' ASPRS-RICCA  (file con classi 3/4/5/6)
# ---------------------------------------------------------------------------
def _asprs_rich_classify(rx, ry, rz, intensity, num_returns, class_asprs,
                          hag, is_gnd, dtm, ndvi, nx, ny, oz):
    n = len(rx)
    pt_code = np.zeros(n, dtype=np.uint8)

    # 1. Assegna ASPRS 3/4/5/6 direttamente
    for asprs_cls, code in _ASPRS2CODE.items():
        m = class_asprs == asprs_cls
        if np.any(m):
            pt_code[m] = code

    print(f"  [asprs] edificio={np.sum(pt_code==_EDIFICIO):,}  "
          f"veg={np.sum(np.isin(pt_code,[_VEG_B,_VEG_M,_VEG_A])):,}")

    # 2. Griglia edifici da ASPRS-6, espandi footprint per pareti
    bld_seed = class_asprs == 6
    bld_grid = np.zeros((ny, nx), dtype=bool)
    bld_dilated = np.zeros((ny, nx), dtype=bool)
    if np.any(bld_seed):
        bx = np.clip(rx[bld_seed].astype(np.int32), 0, nx-1)
        by = np.clip(ry[bld_seed].astype(np.int32), 0, ny-1)
        bld_grid[by, bx] = True
        bld_filled  = ndi.binary_fill_holes(bld_grid)
        bld_dilated = ndi.binary_dilation(bld_filled, iterations=6)

        unc_mask = class_asprs == 1
        if np.any(unc_mask):
            ux = np.clip(rx[unc_mask].astype(np.int32), 0, nx-1)
            uy = np.clip(ry[unc_mask].astype(np.int32), 0, ny-1)
            in_wall = bld_dilated[uy, ux] & (hag[unc_mask] > 0.3)
            unc_idx = np.where(unc_mask)[0]
            pt_code[unc_idx[in_wall]] = _EDIFICIO
            print(f"  [pareti] {np.sum(in_wall):,} punti class-1 -> edificio")

    # 3. Punti class-2 -> suolo / strada
    gnd_mask = class_asprs == 2
    if np.any(gnd_mask):
        gx = np.clip(rx[gnd_mask].astype(np.int32), 0, nx-1)
        gy = np.clip(ry[gnd_mask].astype(np.int32), 0, ny-1)
        gi = intensity[gnd_mask].astype(np.float64)
        s_int = np.zeros((ny, nx), dtype=np.float64)
        c_int = np.zeros((ny, nx), dtype=np.int32)
        np.add.at(s_int, (gy, gx), gi)
        np.add.at(c_int, (gy, gx), 1)
        cell_int   = np.where(c_int > 0, s_int / np.maximum(c_int, 1), np.nan).astype(np.float32)
        cell_int_f = np.where(np.isnan(cell_int), 0.0, cell_int)
        local_mean = ndi.uniform_filter(cell_int_f, size=40, mode="nearest")
        dark = (c_int > 0) & ~np.isnan(cell_int) & (cell_int < local_mean * 0.91)
        road_c = ndi.binary_closing(dark, iterations=4)
        rl, rn = ndi.label(road_c)
        if rn > 0:
            rsz = np.bincount(rl.ravel(), minlength=rn+1); rsz[0] = 0
            road_c = np.isin(rl, np.where(rsz >= 12)[0])
            # Connetti segmenti stradali vicini, poi limita a celle con punti reali
            road_c = ndi.binary_dilation(road_c, iterations=2) & (c_int > 0) & ~np.isnan(cell_int)
        gnd_idx = np.where(gnd_mask)[0]
        pt_code[gnd_idx] = _SUOLO
        pt_code[gnd_idx[road_c[gy, gx]]] = _STRADA

    # 4. Punti class-1 rimasti (non parete, non assegnati)
    still_unc = (class_asprs == 1) & (pt_code == _UNDEF)
    print(f"  [unc rimanenti] {np.sum(still_unc):,}")
    if np.any(still_unc):
        fg = _feature_grids(rx, ry, rz, intensity, num_returns, hag, is_gnd,
                             nx, ny, mask=still_unc)
        is_veg_g = (ndvi > 0.25) if ndvi is not None else np.zeros((ny, nx), dtype=bool)
        col_mr   = fg["col_mr"]
        max_hag_ = fg["max_hag"]
        mean_hag_= fg["mean_hag"]
        has_c    = fg["n_total"] > 0

        ceil_c = np.zeros((ny, nx), dtype=np.uint8)
        gc2 = has_c & (max_hag_ < 0.5)
        ceil_c[gc2 & is_veg_g] = _VEG_B
        ceil_c[gc2 & ~is_veg_g & (ceil_c == _UNDEF)] = _SUOLO

        ac2 = has_c & (max_hag_ >= 0.5) & (ceil_c == _UNDEF)
        vs2 = (col_mr > 0.20) | is_veg_g
        ceil_c[ac2 & vs2 & (mean_hag_ < 2.0)]                       = _VEG_B
        ceil_c[ac2 & vs2 & (mean_hag_ >= 2.0) & (mean_hag_ < 5.0)] = _VEG_M
        ceil_c[ac2 & vs2 & (mean_hag_ >= 5.0)]                      = _VEG_A
        nv_air = ac2 & ~vs2 & (ceil_c == _UNDEF)
        ceil_c[nv_air & bld_dilated]  = _EDIFICIO
        ceil_c[nv_air & ~bld_dilated & (ceil_c == _UNDEF)] = _SUOLO

        # Balconi/facciate con piante: veg bassa/media dentro zona edificio → edificio
        # col_mr alto da foglie su balcone non deve segnalare vegetazione
        bld_veg_over = bld_dilated & has_c & np.isin(ceil_c, [_VEG_B, _VEG_M])
        ceil_c[bld_veg_over] = _EDIFICIO

        unc_idx2 = np.where(still_unc)[0]
        ux2 = np.clip(rx[still_unc].astype(np.int32), 0, nx-1)
        uy2 = np.clip(ry[still_unc].astype(np.int32), 0, ny-1)
        assigned = ceil_c[uy2, ux2]
        assigned[assigned == _UNDEF] = _SUOLO
        pt_code[unc_idx2] = assigned

    # 5. HAG per vegetazione
    is_veg_pt = np.isin(pt_code, [_VEG_B, _VEG_M, _VEG_A])
    pt_code[is_veg_pt & (hag <  2.0)] = _VEG_B
    pt_code[is_veg_pt & (hag >= 2.0) & (hag < 5.0)] = _VEG_M
    pt_code[is_veg_pt & (hag >= 5.0)] = _VEG_A

    # 6. Acqua + smooth + ponte
    all_cx = np.clip(rx.astype(np.int32), 0, nx-1)
    all_cy = np.clip(ry.astype(np.int32), 0, ny-1)
    n_total_all = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(n_total_all, (all_cy, all_cx), 1)
    water_mask = _water_cells(n_total_all, nx, ny)

    cell_grid = np.zeros((ny, nx), dtype=np.uint8)
    for cd in range(1, 10):
        if cd == _ROOF_CAND: continue
        m = pt_code == cd
        if np.any(m):
            cell_grid[all_cy[m], all_cx[m]] = cd
    cell_grid[water_mask & ~np.isin(cell_grid, [_EDIFICIO, _PONTE])] = _ACQUA
    cell_grid = _bridge_cells(cell_grid, water_mask, nx, ny)
    cell_grid = _smooth_cells(cell_grid, nx, ny)

    new_code = cell_grid[all_cy, all_cx]
    changed  = new_code != pt_code
    changed[class_asprs == 6] = False      # proteggi edifici ASPRS-6
    for v in [_VEG_B, _VEG_M, _VEG_A]:   # veg non -> edificio per smooth
        changed[(pt_code == v) & (new_code == _EDIFICIO)] = False
    pt_code[changed] = new_code[changed]

    wy_idx, wx_idx = np.where(n_total_all == 0)
    ww = cell_grid[wy_idx, wx_idx] == _ACQUA
    wy_w, wx_w = wy_idx[ww], wx_idx[ww]
    if len(wy_w) > 0:
        syn_rx = wx_w.astype(np.float32) + 0.5
        syn_ry = wy_w.astype(np.float32) + 0.5
        syn_rz = dtm[np.clip(wy_w, 0, ny-1), np.clip(wx_w, 0, nx-1)].astype(np.float32) - oz
    else:
        syn_rx = syn_ry = syn_rz = np.array([], dtype=np.float32)

    return pt_code, (syn_rx, syn_ry, syn_rz)

# ---------------------------------------------------------------------------
#  MODALITA' CELL-FIRST  (file con solo class 1+2)
# ---------------------------------------------------------------------------
def _cell_first_classify(rx, ry, rz, intensity, num_returns, class_asprs,
                          hag, is_gnd, dtm, ndvi, nx, ny, oz):
    fg = _feature_grids(rx, ry, rz, intensity, num_returns, hag, is_gnd, nx, ny)
    is_veg  = (ndvi > 0.25) if ndvi is not None else np.zeros((ny, nx), dtype=bool)
    col_mr  = fg["col_mr"]
    max_hag = fg["max_hag"]
    mean_hag= fg["mean_hag"]
    z_std   = fg["z_std_air"]
    mean_int= fg["mean_int_gnd"]
    n_gnd   = fg["n_gnd"]
    n_total = fg["n_total"]
    has     = n_total > 0

    cell = np.zeros((ny, nx), dtype=np.uint8)

    gc = has & (max_hag < 0.5)
    # Celle semi-ground: max_hag fino a 1.5m ma media bassa (cordoli, pali, segnali)
    road_gc = has & (max_hag < 1.5) & (mean_hag < 0.40) & (col_mr < 0.30)
    cell[gc & is_veg] = _VEG_B
    mif = np.where(np.isnan(mean_int), 0.0, mean_int)
    lm  = ndi.uniform_filter(mif, size=40, mode="nearest")
    dark = (~np.isnan(mean_int)) & (mean_int < lm * 0.91)
    rc = ndi.binary_closing(road_gc & dark & ~is_veg & (n_gnd > 0) & (cell == _UNDEF), iterations=4)
    rl, rn = ndi.label(rc)
    if rn > 0:
        rsz = np.bincount(rl.ravel(), minlength=rn+1); rsz[0] = 0
        rc = np.isin(rl, np.where(rsz >= 12)[0])
        # Dilata per connettere segmenti adiacenti, poi limita a celle reali
        rc = ndi.binary_dilation(rc, iterations=2) & road_gc & ~is_veg
    cell[rc & (cell == _UNDEF)] = _STRADA
    cell[gc & (cell == _UNDEF)] = _SUOLO

    ac = has & (max_hag >= 0.5) & (cell == _UNDEF)
    vs = (col_mr > 0.20) | is_veg
    cell[ac & vs & (mean_hag <  2.0)] = _VEG_B
    cell[ac & vs & (mean_hag >= 2.0) & (mean_hag < 5.0)] = _VEG_M
    cell[ac & vs & (mean_hag >= 5.0)] = _VEG_A
    roof_c = ac & ~vs & (col_mr < 0.12) & (z_std < 1.0) & (mean_hag > 1.5)
    cell[roof_c] = _ROOF_CAND
    cell[ac & (cell == _UNDEF)] = _VEG_B

    roof_mask = cell == _ROOF_CAND
    lbl, nb = ndi.label(roof_mask)
    if nb > 0:
        sz = np.bincount(lbl.ravel(), minlength=nb+1); sz[0] = 0
        valid_ids = np.where(sz >= 8)[0]
        print(f"  [building blob] {nb} blob roof, {len(valid_ids)} >= 8 celle")
        if len(valid_ids) > 0:
            filled   = ndi.binary_fill_holes(np.isin(lbl, valid_ids))
            cell[filled] = _EDIFICIO
            expanded = ndi.binary_dilation(filled, iterations=4)
            wall_z   = expanded & ~filled
            re_ok    = np.isin(cell, [_UNDEF, _VEG_B, _VEG_M, _SUOLO])
            cell[wall_z & re_ok] = _EDIFICIO
    cell[cell == _ROOF_CAND] = _VEG_B

    water_mask = _water_cells(n_total, nx, ny)
    cell[water_mask & ~np.isin(cell, [_EDIFICIO, _PONTE])] = _ACQUA
    cell = _bridge_cells(cell, water_mask, nx, ny)
    cell = _smooth_cells(cell, nx, ny)

    all_cx = np.clip(rx.astype(np.int32), 0, nx-1)
    all_cy = np.clip(ry.astype(np.int32), 0, ny-1)
    pt_code = cell[all_cy, all_cx].astype(np.uint8)
    is_veg_pt = np.isin(pt_code, [_VEG_B, _VEG_M, _VEG_A])
    pt_code[is_veg_pt & (hag <  2.0)] = _VEG_B
    pt_code[is_veg_pt & (hag >= 2.0) & (hag < 5.0)] = _VEG_M
    pt_code[is_veg_pt & (hag >= 5.0)] = _VEG_A
    pt_code[pt_code == _UNDEF] = _SUOLO

    wy_idx, wx_idx = np.where(n_total == 0)
    ww = cell[wy_idx, wx_idx] == _ACQUA
    wy_w, wx_w = wy_idx[ww], wx_idx[ww]
    if len(wy_w) > 0:
        syn_rx = wx_w.astype(np.float32) + 0.5
        syn_ry = wy_w.astype(np.float32) + 0.5
        syn_rz = dtm[np.clip(wy_w, 0, ny-1), np.clip(wx_w, 0, nx-1)].astype(np.float32) - oz
    else:
        syn_rx = syn_ry = syn_rz = np.array([], dtype=np.float32)

    return pt_code, (syn_rx, syn_ry, syn_rz)

# ---------------------------------------------------------------------------
#  ENTRY POINT
# ---------------------------------------------------------------------------
def process_point_cloud(filepath, max_points=999_999_999, ortho_path=None):
    import time
    t0 = time.time()
    print(f"\nLoading {filepath} ...")
    las = laspy.read(filepath)

    x_abs       = np.array(las.x,                 dtype=np.float64)
    y_abs       = np.array(las.y,                 dtype=np.float64)
    z_abs       = np.array(las.z,                 dtype=np.float64)
    intensity   = np.array(las.intensity,         dtype=np.float32)
    num_returns = np.array(las.number_of_returns, dtype=np.uint8)
    class_asprs = np.array(las.classification,    dtype=np.uint8)

    epsg_code = None
    for vlr in las.vlrs:
        if hasattr(vlr, "geo_keys"):
            for gk in vlr.geo_keys:
                if gk.id == 3072:                          epsg_code = gk.value_offset
                elif gk.id == 2048 and epsg_code is None: epsg_code = gk.value_offset
    if epsg_code: print(f"  CRS: EPSG:{epsg_code}")

    total_points = len(x_abs)
    print(f"  Punti totali: {total_points:,}")

    if total_points > max_points:
        rng = np.random.RandomState(42)
        idx = np.sort(rng.choice(total_points, max_points, replace=False))
        x_abs       = x_abs[idx];      y_abs       = y_abs[idx]
        z_abs       = z_abs[idx];      intensity   = intensity[idx]
        num_returns = num_returns[idx]; class_asprs = class_asprs[idx]
    n = len(x_abs)

    ox, oy, oz = x_abs.min(), y_abs.min(), z_abs.min()
    rx = (x_abs - ox).astype(np.float32)
    ry = (y_abs - oy).astype(np.float32)
    rz = (z_abs - oz).astype(np.float32)

    unique_asprs = set(np.unique(class_asprs).tolist())
    has_rich = bool(unique_asprs & {3, 4, 5, 6})
    print(f"  ASPRS classi: {sorted(unique_asprs)}  modalita={'ricca' if has_rich else 'cell-first'}")

    is_gnd = class_asprs == 2
    if not np.any(is_gnd):
        is_gnd = np.ones(n, dtype=bool)
        print("  [warn] nessuna ASPRS-2, uso tutti come ground")
    print(f"  Ground: {int(np.sum(is_gnd)):,}  ({np.sum(is_gnd)/n*100:.1f}%)")

    nx_ = int(np.ceil(rx.max())) + 2
    ny_ = int(np.ceil(ry.max())) + 2
    dtm = _dtm(rx, ry, rz, is_gnd, nx_, ny_)
    if dtm is None:
        return _make_result(rx, ry, rz, ["suolo"]*n, total_points, n,
                            x_abs, y_abs, z_abs, intensity, epsg_code)
    print(f"  DTM: {ny_}x{nx_}  ({time.time()-t0:.1f}s)")

    cxi = np.clip(rx.astype(np.int32), 0, nx_-1)
    cyi = np.clip(ry.astype(np.int32), 0, ny_-1)
    hag = np.maximum(rz - dtm[cyi, cxi], 0.0).astype(np.float32)

    ndvi = _ndvi_grid(
        ortho_path,
        float(x_abs.min()), float(x_abs.max()),
        float(y_abs.min()), float(y_abs.max()),
        nx_, ny_,
    ) if ortho_path else None

    print("  Classificazione ...")
    if has_rich:
        pt_code, syns = _asprs_rich_classify(
            rx, ry, rz, intensity, num_returns, class_asprs,
            hag, is_gnd, dtm, ndvi, nx_, ny_, oz,
        )
    else:
        pt_code, syns = _cell_first_classify(
            rx, ry, rz, intensity, num_returns, class_asprs,
            hag, is_gnd, dtm, ndvi, nx_, ny_, oz,
        )
    syn_rx, syn_ry, syn_rz = syns

    cats = np.full(n, "suolo", dtype="U22")
    for cd, nm in _CODE2NAME.items():
        cats[pt_code == cd] = nm
    cats_list = cats.tolist()

    counts = collections.Counter(cats_list)
    print(f"\n  Risultati v4.1  ({time.time()-t0:.1f}s):")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"    {k:22s}: {v:8,d}  ({v/n*100:.2f}%)")

    return _make_result(rx, ry, rz, cats_list, total_points, n,
                        x_abs, y_abs, z_abs, intensity, epsg_code,
                        syn_rx, syn_ry, syn_rz)

# ---------------------------------------------------------------------------
def _make_result(rx, ry, rz, cats_list, total_points, n,
                 x_abs, y_abs, z_abs, intensity, epsg_code=None,
                 syn_rx=None, syn_ry=None, syn_rz=None):
    xyz = np.vstack((rx, ry, rz)).T

    if intensity is not None and len(intensity) > 0:
        p2, p98 = np.percentile(intensity, 2), np.percentile(intensity, 98)
        gray = (np.clip((intensity - p2) / max(p98-p2, 1) * 255, 0, 255)
                .astype(np.uint8)) if p98 > p2 else np.full(n, 128, np.uint8)
    else:
        gray = np.full(n, 128, dtype=np.uint8)

    if syn_rx is not None and len(syn_rx) > 0:
        xyz       = np.vstack([xyz, np.vstack([syn_rx, syn_ry, syn_rz]).T])
        cats_list = cats_list + ["acqua"] * len(syn_rx)
        gray      = np.concatenate([gray, np.full(len(syn_rx), 70, np.uint8)])

    alpha    = 0.50
    cats_arr = np.array(cats_list)
    cat_col  = np.full((len(cats_list), 3), 128, dtype=np.float32)
    for nm, rgb in CATEGORY_COLORS.items():
        m = cats_arr == nm
        if np.any(m): cat_col[m] = rgb
    gray3  = np.stack([gray, gray, gray], axis=1).astype(np.float32)
    colors = np.clip(gray3*(1-alpha) + cat_col*alpha, 0, 255).astype(np.uint8).tolist()

    return {
        "total_points":     total_points,
        "displayed_points": len(cats_list),
        "positions":        xyz.tolist(),
        "colors":           colors,
        "categories":       cats_list,
        "category_counts":  collections.Counter(cats_list),
        "box_center":       [float((x_abs.max()+x_abs.min())/2),
                             float((y_abs.max()+y_abs.min())/2),
                             float((z_abs.max()+z_abs.min())/2)],
        "origin":           [float(x_abs.min()), float(y_abs.min()), float(z_abs.min())],
        "method":           "v4.1 asprs-rich+cell-first",
        "epsg":             epsg_code,
    }
