"""
LiDAR Point Cloud Classifier v3
Uses ASPRS ground classification (class 2) as foundation.
Produces: suolo, strada, acqua, edificio, vegetazione_bassa/media/alta, rumore_basso/alto
"""

import numpy as np
import collections
import laspy
import scipy.ndimage as ndi

# ─── Category definitions ───
CATEGORY_NAMES = {
    'suolo': 'Suolo',
    'vegetazione_bassa': 'Vegetazione Bassa',
    'vegetazione_media': 'Vegetazione Media',
    'vegetazione_alta': 'Vegetazione Alta',
    'edificio': 'Edificio',
    'rumore_basso': 'Rumore Basso',
    'acqua': 'Acqua',
    'strada': 'Strada',
    'rumore_alto': 'Rumore Alto',
}

CATEGORY_COLORS = {
    'suolo': [210, 180, 140],
    'vegetazione_bassa': [144, 238, 144],
    'vegetazione_media': [34, 180, 34],
    'vegetazione_alta': [0, 120, 0],
    'edificio': [255, 140, 0],
    'rumore_basso': [255, 80, 80],
    'acqua': [59, 130, 246],
    'strada': [160, 160, 160],
    'rumore_alto': [255, 50, 50],
    'non_assegnato': [128, 128, 128],
}


def build_dtm_from_ground(x, y, z, ground_mask, cell_size=1.0):
    """
    Build a Digital Terrain Model from ASPRS ground points.
    Uses the ground truth classification for accurate elevation.
    """
    gx = x[ground_mask]
    gy = y[ground_mask]
    gz = z[ground_mask]
    
    if len(gx) == 0:
        return None, 0, 0
    
    nx = int(np.ceil(np.max(x) / cell_size)) + 1
    ny = int(np.ceil(np.max(y) / cell_size)) + 1
    
    # Grid ground points — use MEAN z per cell (more robust than min)
    dtm = np.full((ny, nx), np.nan, dtype=np.float64)
    count = np.zeros((ny, nx), dtype=np.int32)
    sum_z = np.zeros((ny, nx), dtype=np.float64)
    
    cx = np.clip((gx / cell_size).astype(np.int32), 0, nx - 1)
    cy = np.clip((gy / cell_size).astype(np.int32), 0, ny - 1)
    
    np.add.at(sum_z, (cy, cx), gz)
    np.add.at(count, (cy, cx), 1)
    
    has_data = count > 0
    dtm[has_data] = sum_z[has_data] / count[has_data]
    
    # Fill gaps via nearest-neighbor interpolation
    empty = np.isnan(dtm)
    if np.any(empty) and not np.all(empty):
        _, nn = ndi.distance_transform_edt(empty, return_distances=True, return_indices=True)
        dtm = dtm[tuple(nn)]
    
    # Gentle smooth to remove noise
    dtm = ndi.uniform_filter(dtm, size=3, mode='nearest')
    
    return dtm, nx, ny


def compute_hag(x, y, z, dtm, cell_size=1.0):
    """Compute Height Above Ground for all points using DTM."""
    ny, nx = dtm.shape
    cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
    cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)
    ground_z = dtm[cy, cx]
    hag = z - ground_z
    return np.maximum(hag, 0)


def build_intensity_grid(x, y, intensity, cell_size=1.0):
    """Build mean intensity grid from all points."""
    nx = int(np.ceil(np.max(x) / cell_size)) + 1
    ny = int(np.ceil(np.max(y) / cell_size)) + 1
    
    sum_int = np.zeros((ny, nx), dtype=np.float64)
    count = np.zeros((ny, nx), dtype=np.int32)
    
    cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
    cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)
    
    np.add.at(sum_int, (cy, cx), intensity.astype(np.float64))
    np.add.at(count, (cy, cx), 1)
    
    mean_int = np.full((ny, nx), np.nan)
    has_data = count > 0
    mean_int[has_data] = sum_int[has_data] / count[has_data]
    
    return mean_int, count, nx, ny


def classify_ground_points(x, y, z, hag, intensity, is_ground, dtm, cell_size=1.0):
    """
    Classify ground points (ASPRS class 2) into:
    - strada (road): flat + dark intensity (asphalt)
    - acqua: void regions
    - suolo: everything else
    """
    ny, nx = dtm.shape
    n = len(x)
    cats = np.full(n, '', dtype='U20')
    
    # All ground points start as 'suolo'
    cats[is_ground] = 'suolo'
    
    # ── ROAD DETECTION on ground ──
    # Build intensity grid from GROUND-ONLY points for better road/soil contrast
    gx, gy = x[is_ground], y[is_ground]
    g_int = intensity[is_ground]
    
    g_sum = np.zeros((ny, nx), dtype=np.float64)
    g_count = np.zeros((ny, nx), dtype=np.int32)
    gcx = np.clip((gx / cell_size).astype(np.int32), 0, nx - 1)
    gcy = np.clip((gy / cell_size).astype(np.int32), 0, ny - 1)
    np.add.at(g_sum, (gcy, gcx), g_int.astype(np.float64))
    np.add.at(g_count, (gcy, gcx), 1)
    
    g_mean_int = np.full((ny, nx), np.nan)
    has = g_count > 0
    g_mean_int[has] = g_sum[has] / g_count[has]
    
    # Fill NaN for filtering
    filled = g_mean_int.copy()
    filled[np.isnan(filled)] = np.nanmedian(g_mean_int) if np.any(has) else 0
    
    # Slope from DTM
    dy, dx_g = np.gradient(dtm, cell_size)
    slope = np.degrees(np.arctan(np.sqrt(dx_g**2 + dy**2)))
    flat_cells = slope < 8.0
    
    # Road criteria (on ground):
    # 1. Local adaptive: darker than 50-cell neighborhood
    local_mean = ndi.uniform_filter(filled, size=50, mode='nearest')
    locally_dark = has & (g_mean_int < local_mean * 0.90)
    
    # 2. Globally dark: bottom 20th percentile of GROUND intensity
    if np.any(has):
        int_p20 = np.nanpercentile(g_mean_int, 20)
        globally_dark = has & (g_mean_int < int_p20)
    else:
        globally_dark = np.zeros_like(has)
    
    # Combine: flat AND (locally dark OR globally dark)
    road_raw = flat_cells & (locally_dark | globally_dark) & has
    
    # Morphology
    road_grid = ndi.binary_closing(road_raw, iterations=3)
    road_grid = ndi.binary_opening(road_grid, iterations=1)
    
    # Blob filter: keep > 30 cells
    labels, num_blobs = ndi.label(road_grid)
    if num_blobs > 0:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        big = np.where(sizes > 30)[0]
        if len(big) > 0:
            road_final = np.isin(labels, big)
            
            # Map to points
            all_cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
            all_cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)
            pt_on_road = road_final[all_cy, all_cx]
            
            road_mask = is_ground & pt_on_road & (hag < 2.0)
            cats[road_mask] = 'strada'
            
            print(f"  Roads: {np.sum(road_final)} cells, {np.sum(road_mask)} points")
    
    return cats


def detect_water_voids(x, y, z, intensity, dtm, cell_size=1.0):
    """
    Detect water as void areas using a COARSE grid (3m).
    At 3m resolution, small voids under buildings/trees are filled.
    Only real water bodies (canals, rivers) remain as voids.
    """
    water_cell = 2.0  # 2m resolution for water detection
    
    # Build coarse count grid
    w_nx = int(np.ceil(np.max(x) / water_cell)) + 1
    w_ny = int(np.ceil(np.max(y) / water_cell)) + 1
    w_count = np.zeros((w_ny, w_nx), dtype=np.int32)
    
    wcx = np.clip((x / water_cell).astype(np.int32), 0, w_nx - 1)
    wcy = np.clip((y / water_cell).astype(np.int32), 0, w_ny - 1)
    np.add.at(w_count, (wcy, wcx), 1)
    
    void_cells = w_count == 0
    has_data = w_count > 0
    
    # Only interior voids
    data_extent = ndi.binary_dilation(has_data, iterations=2)
    interior_voids = void_cells & data_extent
    
    # Light morphology
    water_grid = ndi.binary_closing(interior_voids, iterations=1)
    water_grid = ndi.binary_opening(water_grid, iterations=1)
    
    # Blob > 50 cells at 3m = 450 m²
    w_labels, num_w = ndi.label(water_grid)
    if num_w > 0:
        w_sizes = np.bincount(w_labels.ravel())
        w_sizes[0] = 0
        big = np.where(w_sizes > 25)[0]
        if len(big) > 0:
            water_mask = np.isin(w_labels, big)
            
            # Generate synthetic points at 1m density within each 3m water cell
            wy_cells, wx_cells = np.where(water_mask)
            syn_x_list, syn_y_list, syn_z_list = [], [], []
            
            dtm_ny, dtm_nx = dtm.shape
            for wy_c, wx_c in zip(wy_cells, wx_cells):
                # 4 points per 2m cell (2x2 at 1m)
                for dx in [0.5, 1.5]:
                    for dy in [0.5, 1.5]:
                        px = wx_c * water_cell + dx
                        py = wy_c * water_cell + dy
                        # Get z from DTM at 1m res
                        dtm_cx = min(int(px / cell_size), dtm_nx - 1)
                        dtm_cy = min(int(py / cell_size), dtm_ny - 1)
                        pz = dtm[dtm_cy, dtm_cx]
                        syn_x_list.append(px)
                        syn_y_list.append(py)
                        syn_z_list.append(pz)
            
            syn_x = np.array(syn_x_list, dtype=np.float32)
            syn_y = np.array(syn_y_list, dtype=np.float32)
            syn_z = np.array(syn_z_list, dtype=np.float32)
            
            # Also build a 1m-res water mask for edge point classification
            water_mask_1m = np.zeros((dtm_ny, dtm_nx), dtype=bool)
            for wy_c, wx_c in zip(wy_cells, wx_cells):
                x0 = int(wx_c * water_cell / cell_size)
                y0 = int(wy_c * water_cell / cell_size)
                x1 = min(x0 + int(water_cell / cell_size), dtm_nx)
                y1 = min(y0 + int(water_cell / cell_size), dtm_ny)
                water_mask_1m[y0:y1, x0:x1] = True
            
            print(f"  Water: {np.sum(water_mask)} cells @3m, {len(syn_x)} synthetic pts")
            return water_mask_1m, syn_x, syn_y, syn_z
    
    return None, np.array([]), np.array([]), np.array([])


def classify_nonground_points(x, y, z, hag, intensity, num_returns, return_num,
                              is_ground, cats, dtm, cell_size=1.0):
    """
    Classify non-ground points into:
    - edificio: single-return + elevated + in stable elevated area
    - vegetazione_bassa/media/alta: multi-return or remaining by height
    """
    ny, nx = dtm.shape
    n = len(x)
    
    non_ground = ~is_ground
    is_single = num_returns == 1
    is_multi = num_returns > 1
    is_first = return_num == 1
    
    # ── VEGETATION: multi-return points above ground ──
    # Multi-return means laser penetrated the canopy → vegetation
    veg_mask = non_ground & is_multi & (cats == '')
    
    cats[(veg_mask) & (hag >= 0.3) & (hag < 2.0)] = 'vegetazione_bassa'
    cats[(veg_mask) & (hag >= 2.0) & (hag < 5.0)] = 'vegetazione_media'
    cats[(veg_mask) & (hag >= 5.0)] = 'vegetazione_alta'
    cats[(veg_mask) & (hag < 0.3)] = 'suolo'  # too low = ground
    
    # ── BUILDINGS: single-return + elevated + FLAT + low multi-return ratio ──
    all_cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
    all_cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)
    
    # HAG grid: max HAG per cell for non-ground single-return points
    hag_grid = np.zeros((ny, nx), dtype=np.float32)
    ng_single = non_ground & is_single
    if np.any(ng_single):
        np.maximum.at(hag_grid, (all_cy[ng_single], all_cx[ng_single]), hag[ng_single])
    
    # Smooth to find neighborhoods with consistent elevation
    hag_smooth = ndi.uniform_filter(hag_grid.astype(np.float64), size=3, mode='nearest')
    elevated_area = hag_smooth > 2.0

    # HEIGHT VARIANCE grid: distinguishes flat roofs from irregular tree canopies
    # Compute per-cell z variance for non-ground points
    ng_mask = non_ground & (hag > 2.0)
    z_sum = np.zeros((ny, nx), dtype=np.float64)
    z_sum2 = np.zeros((ny, nx), dtype=np.float64)
    z_count = np.zeros((ny, nx), dtype=np.int32)
    if np.any(ng_mask):
        np.add.at(z_sum, (all_cy[ng_mask], all_cx[ng_mask]), z[ng_mask].astype(np.float64))
        np.add.at(z_sum2, (all_cy[ng_mask], all_cx[ng_mask]), (z[ng_mask].astype(np.float64))**2)
        np.add.at(z_count, (all_cy[ng_mask], all_cx[ng_mask]), 1)
    
    z_var = np.zeros((ny, nx), dtype=np.float64)
    has_pts = z_count > 1
    z_safe = np.where(has_pts, z_count, 1)  # avoid /0
    z_mean = np.where(has_pts, z_sum / z_safe, 0)
    z_var[has_pts] = z_sum2[has_pts] / z_count[has_pts] - z_mean[has_pts]**2
    z_std = np.sqrt(np.maximum(z_var, 0))
    
    # Smooth std over neighborhood — buildings have low std in area
    z_std_smooth = ndi.uniform_filter(z_std, size=5, mode='nearest')
    flat_roof_area = z_std_smooth < 1.5  # < 1.5m std = flat (building)
    
    # MULTI-RETURN RATIO: vegetation areas have many multi-return points
    mr_count = np.zeros((ny, nx), dtype=np.int32)
    all_count = np.zeros((ny, nx), dtype=np.int32)
    ng_all = non_ground & (hag > 2.0)
    ng_multi_elevated = non_ground & is_multi & (hag > 2.0)
    if np.any(ng_all):
        np.add.at(all_count, (all_cy[ng_all], all_cx[ng_all]), 1)
    if np.any(ng_multi_elevated):
        np.add.at(mr_count, (all_cy[ng_multi_elevated], all_cx[ng_multi_elevated]), 1)
    
    mr_ratio = np.zeros((ny, nx), dtype=np.float32)
    has_any = all_count > 0
    mr_ratio[has_any] = mr_count[has_any] / all_count[has_any]
    mr_ratio_smooth = ndi.uniform_filter(mr_ratio.astype(np.float64), size=5, mode='nearest')
    low_multireturn = mr_ratio_smooth < 0.4  # < 40% multi-return = building
    
    # Buildings: elevated + flat roof + low multi-return ratio
    pt_in_elevated = elevated_area[all_cy, all_cx]
    pt_flat_roof = flat_roof_area[all_cy, all_cx]
    pt_low_mr = low_multireturn[all_cy, all_cx]
    
    building_mask = (
        non_ground & is_single & 
        (hag > 2.5) & 
        pt_in_elevated &
        pt_flat_roof &
        pt_low_mr &
        (cats == '') &
        (cats != 'strada')
    )
    cats[building_mask] = 'edificio'
    
    # ── POST-PROCESS: Reclassify elongated building blobs as ROAD ──
    # Elevated roads (highways, viaducts) are elongated; buildings are compact
    bld_grid = np.zeros((ny, nx), dtype=bool)
    bld_pts = cats == 'edificio'
    if np.any(bld_pts):
        bld_grid[all_cy[bld_pts], all_cx[bld_pts]] = True
    
    # Close small gaps in building grid 
    bld_closed = ndi.binary_closing(bld_grid, iterations=2)
    b_labels, b_num = ndi.label(bld_closed)
    
    if b_num > 0:
        # Build road grid flag from ground-classified roads
        road_grid_flag = np.zeros((ny, nx), dtype=bool)
        road_pts_existing = cats == 'strada'
        if np.any(road_pts_existing):
            road_grid_flag[all_cy[road_pts_existing], all_cx[road_pts_existing]] = True
        
        # Build GROUND DENSITY grid — key for bridge detection
        ground_count = np.zeros((ny, nx), dtype=np.int32)
        if np.any(is_ground):
            np.add.at(ground_count, (all_cy[is_ground], all_cx[is_ground]), 1)
        has_ground = ground_count > 0
        
        # Also build intensity grid for buildings
        bld_int_sum = np.zeros((ny, nx), dtype=np.float64)
        bld_count = np.zeros((ny, nx), dtype=np.int32)
        if np.any(bld_pts):
            np.add.at(bld_int_sum, (all_cy[bld_pts], all_cx[bld_pts]), 
                      intensity[bld_pts].astype(np.float64))
            np.add.at(bld_count, (all_cy[bld_pts], all_cx[bld_pts]), 1)
        
        # Global intensity threshold for "dark" (road-like)
        ground_int = intensity[is_ground]
        int_p20 = np.percentile(ground_int, 25) if len(ground_int) > 0 else 0
        
        road_blobs = []
        for blob_id in range(1, b_num + 1):
            blob_mask = b_labels == blob_id
            blob_size = np.sum(blob_mask)
            if blob_size < 5:
                continue
            
            # Bounding box aspect ratio
            ys, xs = np.where(blob_mask)
            height = ys.max() - ys.min() + 1
            width = xs.max() - xs.min() + 1
            aspect = max(height, width) / max(min(height, width), 1)
            
            # Mean intensity of this blob
            blob_int_sum = np.sum(bld_int_sum[blob_mask])
            blob_count_sum = np.sum(bld_count[blob_mask])
            blob_mean_int = blob_int_sum / max(blob_count_sum, 1)
            
            # Fill ratio
            fill_ratio = blob_size / (height * width) if (height * width) > 0 else 1.0
            
            # ── GROUND VOID RATIO: key bridge indicator ──
            # Buildings sit ON ground → many ground points underneath
            # Bridges span OVER voids → almost no ground points underneath
            ground_cells_in_blob = np.sum(has_ground & blob_mask)
            ground_ratio = ground_cells_in_blob / blob_size
            
            # Road connection check (shared across tiers)
            blob_dilated = ndi.binary_dilation(blob_mask, iterations=5)
            road_touch = np.sum(blob_dilated & road_grid_flag)
            connected_to_road = road_touch > 10
            
            # Perimeter ring for road density check
            blob_ring = ndi.binary_dilation(blob_mask, iterations=3) & ~blob_mask
            ring_size = np.sum(blob_ring)
            road_adj = np.sum(road_grid_flag & blob_ring)
            road_density = road_adj / max(ring_size, 1)
            
            # Tier 1: Extremely elongated + thin (obvious road, no context needed)
            tier1 = aspect > 6.0 and fill_ratio < 0.25
            
            # Tier 2: Moderately elongated + connected to ground roads
            tier2 = aspect > 3.0 and fill_ratio < 0.5 and connected_to_road
            
            # Tier 3: LARGE SPARSE BLOB — road/bridge/highway  
            tier3 = fill_ratio < 0.20 and blob_size > 100
            
            # Tier 4: BRIDGE — high road density + sparse building area
            neighborhood = ndi.binary_dilation(blob_mask, iterations=50)
            neighbor_bld_cells = np.sum(bld_grid & neighborhood & ~blob_mask)
            is_sparse = neighbor_bld_cells < 100
            tier4 = road_density > 0.20 and blob_size >= 10 and is_sparse
            
            # NOTE: Ground-void bridge detection is handled separately in STEP 7b.
            # Tier 5 was removed from here because it caused urban building loss.
            
            match = tier1 or tier2 or tier3 or tier4
            if match:
                road_blobs.append(blob_id)
                tier_name = (
                    'T1:elongated' if tier1 else
                    'T2:moderate+road' if tier2 else
                    'T3:large_sparse' if tier3 else
                    'T4:road_density'
                )
                print(f"    Blob {blob_id}: size={blob_size} aspect={aspect:.1f} "
                      f"fill={fill_ratio:.2f} ground_ratio={ground_ratio:.2f} "
                      f"road_conn={connected_to_road} sparse={is_sparse} → {tier_name}")
        
        if road_blobs:
            road_blob_mask = np.isin(b_labels, road_blobs)
            pt_in_road_blob = road_blob_mask[all_cy, all_cx]
            reclassify = bld_pts & pt_in_road_blob
            cats[reclassify] = 'strada'
            print(f"  Elongated buildings→road: {np.sum(reclassify)} points in {len(road_blobs)} blobs")
    
    # ── REMAINING: single-return elevated not in building area ──
    remaining = non_ground & (cats == '')
    cats[remaining & (hag >= 0.3) & (hag < 2.0)] = 'vegetazione_bassa'
    cats[remaining & (hag >= 2.0) & (hag < 5.0)] = 'vegetazione_media'
    cats[remaining & (hag >= 5.0)] = 'vegetazione_alta'
    cats[remaining & (hag < 0.3)] = 'suolo'
    
    return cats



def process_point_cloud(filepath, max_points=999999999):
    """Main entry point: load file, classify, return data for visualization."""
    
    print(f"Loading {filepath} ...")
    las = laspy.read(filepath)
    
    # Extract arrays
    x = np.array(las.x, dtype=np.float64)
    y = np.array(las.y, dtype=np.float64)
    z = np.array(las.z, dtype=np.float64)
    intensity = np.array(las.intensity, dtype=np.float32)
    num_returns = np.array(las.number_of_returns, dtype=np.uint8)
    return_num = np.array(las.return_number, dtype=np.uint8)
    class_asprs = np.array(las.classification, dtype=np.uint8)
    
    # Detect EPSG from GeoKey VLRs
    epsg_code = None
    for vlr in las.vlrs:
        if hasattr(vlr, 'geo_keys'):
            for gk in vlr.geo_keys:
                if gk.id == 3072:  # ProjectedCSTypeGeoKey
                    epsg_code = gk.value_offset
                elif gk.id == 2048 and epsg_code is None:  # GeographicTypeGeoKey
                    epsg_code = gk.value_offset
    if epsg_code:
        print(f"  CRS: EPSG:{epsg_code}")
    
    total_points = len(x)
    print(f"Total points: {total_points}")
    
    # Subsample if needed (but classify using FULL density grids)
    if total_points > max_points:
        indices = np.random.RandomState(42).choice(total_points, max_points, replace=False)
        indices.sort()
        x = x[indices]
        y = y[indices]
        z = z[indices]
        intensity = intensity[indices]
        num_returns = num_returns[indices]
        return_num = return_num[indices]
        class_asprs = class_asprs[indices]
    
    n = len(x)
    
    # Convert to relative coordinates
    x_min, y_min, z_min = x.min(), y.min(), z.min()
    rel_x = (x - x_min).astype(np.float32)
    rel_y = (y - y_min).astype(np.float32)
    rel_z = (z - z_min).astype(np.float32)
    
    print("Classifying...")
    cell_size = 1.0  # Higher resolution than before (was 2.0)
    
    # ═══ STEP 1: Use ASPRS ground classification ═══
    is_ground = class_asprs == 2
    has_asprs_ground = np.any(is_ground)
    
    if has_asprs_ground:
        print(f"  Using ASPRS ground: {np.sum(is_ground)} pts ({np.sum(is_ground)/n*100:.1f}%)")
    else:
        # Fallback: use simple grid-based ground detection
        print("  No ASPRS ground — using heuristic DTM")
        is_ground = np.ones(n, dtype=bool)  # will be refined by DTM
    
    # ═══ STEP 2: Build DTM from ground points ═══
    dtm, grid_nx, grid_ny = build_dtm_from_ground(
        rel_x, rel_y, rel_z, is_ground, cell_size=cell_size
    )
    
    if dtm is None:
        # Can't classify without DTM
        cats = ['suolo'] * n
        return _build_result(rel_x, rel_y, rel_z, cats, total_points, n, x, y, z)
    
    print(f"  DTM: {grid_ny}x{grid_nx} cells at {cell_size}m resolution")
    
    # ═══ STEP 3: Compute HAG for ALL points ═══
    hag = compute_hag(rel_x, rel_y, rel_z, dtm, cell_size=cell_size)
    
    # If no ASPRS ground, infer it from HAG
    if not has_asprs_ground:
        is_ground = hag < 0.5
    
    # ═══ STEP 4: Build intensity + count grids ═══
    mean_int, count_grid, _, _ = build_intensity_grid(
        rel_x, rel_y, intensity, cell_size=cell_size
    )
    
    # ═══ STEP 5: Classify ground (suolo, strada) ═══
    cats = classify_ground_points(
        rel_x, rel_y, rel_z, hag, intensity, is_ground, dtm, cell_size=cell_size
    )
    
    # ═══ STEP 6: Detect water voids ═══
    water_mask, syn_wx, syn_wy, syn_wz = detect_water_voids(
        rel_x, rel_y, rel_z, intensity, dtm, cell_size=cell_size
    )
    
    # Classify edge-of-water points — water overrides ALL categories
    if water_mask is not None:
        water_expanded = ndi.binary_dilation(water_mask, iterations=1)
        wcx = np.clip((rel_x / cell_size).astype(np.int32), 0, grid_nx - 1)
        wcy = np.clip((rel_y / cell_size).astype(np.int32), 0, grid_ny - 1)
        pt_near_water = water_expanded[wcy, wcx]
        # Override any category in water cells (strada, suolo, etc.)
        water_pts = is_ground & pt_near_water
        cats[water_pts] = 'acqua'
    
    # ═══ STEP 7: Classify non-ground (edificio, vegetazione) ═══
    cats = classify_nonground_points(
        rel_x, rel_y, rel_z, hag, intensity, num_returns, return_num,
        is_ground, cats, dtm, cell_size=cell_size
    )
    # ═══ STEP 7b: DEDICATED BRIDGE DETECTION ═══
    # Strategy: Find large ground-void regions (rivers/ravines), distinguish them
    # from urban building voids using a COVERAGE RATIO, then reclassify elevated
    # non-ground points near natural voids as road (bridge deck).
    #
    # Key insight:
    # - River void (1000 cells): only 100 covered by bridge deck → 10% coverage
    # - Urban building void (1000 cells): 800 covered by roofs → 80% coverage
    # So coverage < 30% → natural void (river/ravine) → look for bridges
    
    print("  Bridge detection...")
    grid_ny_b, grid_nx_b = dtm.shape
    all_cx = np.clip((rel_x / cell_size).astype(np.int32), 0, grid_nx_b - 1)
    all_cy = np.clip((rel_y / cell_size).astype(np.int32), 0, grid_ny_b - 1)
    
    # 1. Build ground presence grid
    ground_count = np.zeros((grid_ny_b, grid_nx_b), dtype=np.int32)
    if np.any(is_ground):
        np.add.at(ground_count, (all_cy[is_ground], all_cx[is_ground]), 1)
    has_ground_grid = ground_count > 0
    
    # 2a. Build elevated point grid (ALL non-ground elevated — for void computation)
    #     Used to exclude forest canopy voids from river detection
    elevated_mask = ~is_ground & (hag > 2.0) & (hag < 25.0)
    elevated_grid = np.zeros((grid_ny_b, grid_nx_b), dtype=np.int32)
    if np.any(elevated_mask):
        np.add.at(elevated_grid, (all_cy[elevated_mask], all_cx[elevated_mask]), 1)
    has_elevated = elevated_grid > 0
    
    # 2b. Build SINGLE-RETURN elevated grid (bridge deck candidates only)
    #     Trees are multi-return → excluded. Bridge decks are single-return → included.
    is_single_ret = num_returns == 1
    deck_mask = ~is_ground & is_single_ret & (hag > 2.0) & (hag < 25.0)
    deck_grid = np.zeros((grid_ny_b, grid_nx_b), dtype=np.int32)
    if np.any(deck_mask):
        np.add.at(deck_grid, (all_cy[deck_mask], all_cx[deck_mask]), 1)
    has_deck = deck_grid > 0
    
    # 3. Find truly-empty void regions (no ground AND no elevated points)
    #    These are rivers, water bodies, bare ravines
    #    Forest canopy voids (no ground but HAVE tree-top elevated points) are excluded
    truly_empty = ~has_ground_grid & ~has_elevated
    empty_labels, empty_num = ndi.label(truly_empty)
    
    large_empty = np.zeros((grid_ny_b, grid_nx_b), dtype=bool)
    if empty_num > 0:
        empty_sizes = np.bincount(empty_labels.ravel(), minlength=empty_num + 1)
        empty_sizes[0] = 0
        large_ids = np.where(empty_sizes >= 30)[0]  # ≥ 30m²
        if len(large_ids) > 0:
            large_empty = np.isin(empty_labels, large_ids)
            for lid in large_ids:
                print(f"    Empty void {lid}: size={empty_sizes[lid]}")
    
    print(f"    Total truly-empty void cells: {np.sum(large_empty)}")
    
    # 4. Bridge zone: SINGLE-RETURN elevated cells near the empty voids
    #    Dilation of 5 cells: bridge deck is directly adjacent to river void
    #    Trees (multi-return) are filtered out by using has_deck instead of has_elevated
    void_expanded = ndi.binary_dilation(large_empty, iterations=5)
    bridge_zone = void_expanded & has_deck
    
    # 5. Morphology: close gaps in bridge deck, remove noise
    bridge_grid = ndi.binary_closing(bridge_zone, iterations=3)
    bridge_grid = ndi.binary_opening(bridge_grid, iterations=1)
    
    # 6. Label bridge blobs and filter by road connectivity
    br_labels, br_num = ndi.label(bridge_grid)
    if br_num > 0:
        road_grid_br = np.zeros((grid_ny_b, grid_nx_b), dtype=bool)
        road_pts_br = cats == 'strada'
        if np.any(road_pts_br):
            road_grid_br[all_cy[road_pts_br], all_cx[road_pts_br]] = True
        
        bridge_blobs = []
        for bid in range(1, br_num + 1):
            bmask = br_labels == bid
            bsize = np.sum(bmask)
            if bsize < 8:
                continue
            
            # Road connectivity check
            bdilated = ndi.binary_dilation(bmask, iterations=5)
            road_touch = np.sum(bdilated & road_grid_br)
            
            # Aspect ratio
            bys, bxs = np.where(bmask)
            bh = bys.max() - bys.min() + 1
            bw = bxs.max() - bxs.min() + 1
            baspect = max(bh, bw) / max(min(bh, bw), 1)
            
            # Accept if connected to road OR elongated
            if road_touch > 5 or baspect > 2.5:
                bridge_blobs.append(bid)
                print(f"    Bridge blob {bid}: size={bsize} aspect={baspect:.1f} "
                      f"road_touch={road_touch}")
        
        if bridge_blobs:
            bridge_blob_mask = np.isin(br_labels, bridge_blobs)
            # Dilate 2 cells for guardrails/edges
            bridge_blob_mask = ndi.binary_dilation(bridge_blob_mask, iterations=2)
            pt_in_bridge = bridge_blob_mask[all_cy, all_cx]
            bridge_reclass = ~is_ground & pt_in_bridge
            cats[bridge_reclass] = 'strada'
            print(f"  Bridge detection: {np.sum(bridge_reclass)} points in "
                  f"{len(bridge_blobs)} bridge blobs")
    
    # ═══ STEP 8: Final water cleanup — override ANY point in/near water cells ═══
    if water_mask is not None:
        # Dilate water mask to cover banks and surface returns
        water_cleanup = ndi.binary_dilation(water_mask, iterations=5)
        wcx = np.clip((rel_x / cell_size).astype(np.int32), 0, grid_nx - 1)
        wcy = np.clip((rel_y / cell_size).astype(np.int32), 0, grid_ny - 1)
        pt_in_water = water_cleanup[wcy, wcx]
        cats[pt_in_water] = 'acqua'
    
    # ═══ STEP 9: Catch-all ═══
    cats[cats == ''] = 'suolo'
    
    cats_list = cats.tolist()
    
    # Print summary
    cat_counts = collections.Counter(cats_list)
    print("\n  Classification results:")
    for k, v in sorted(cat_counts.items(), key=lambda x: -x[1]):
        if v > 0:
            print(f"    {k:20s}: {v:8d} ({v/n*100:.2f}%)")
    
    return _build_result(rel_x, rel_y, rel_z, cats_list, total_points, n, x, y, z,
                         intensity, syn_wx, syn_wy, syn_wz, epsg_code=epsg_code)


def _build_result(rel_x, rel_y, rel_z, cats_list, total_points, n, x, y, z,
                  intensity=None, syn_wx=None, syn_wy=None, syn_wz=None,
                  epsg_code=None):
    """Build the result dict for the API. Blends intensity grayscale with category colors."""
    xyz = np.vstack((rel_x, rel_y, rel_z)).transpose()
    
    # Normalize intensity to 0-255 using percentile clipping
    if intensity is not None and len(intensity) > 0:
        p2 = np.percentile(intensity, 2)
        p98 = np.percentile(intensity, 98)
        if p98 > p2:
            gray = np.clip((intensity - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)
        else:
            gray = np.full(len(intensity), 128, dtype=np.uint8)
    else:
        gray = np.full(n, 128, dtype=np.uint8)
    
    # Add synthetic water points
    if syn_wx is not None and len(syn_wx) > 0:
        syn_xyz = np.vstack((syn_wx, syn_wy, syn_wz)).transpose()
        xyz = np.vstack((xyz, syn_xyz))
        cats_list = cats_list + ['acqua'] * len(syn_wx)
        # Synthetic water has no intensity — use dark value
        gray = np.concatenate([gray, np.full(len(syn_wx), 80, dtype=np.uint8)])
    
    # Blend: grayscale * (1-alpha) + category_color * alpha (vectorized)
    alpha = 0.45
    
    # Build category color array efficiently
    cat_color_arr = np.zeros((len(cats_list), 3), dtype=np.float32)
    for cat_name, rgb in CATEGORY_COLORS.items():
        mask = np.array([c == cat_name for c in cats_list])
        if np.any(mask):
            cat_color_arr[mask] = rgb
    # Default for unknown categories
    unknown = np.array([c not in CATEGORY_COLORS for c in cats_list])
    if np.any(unknown):
        cat_color_arr[unknown] = [128, 128, 128]
    
    gray_3ch = np.stack([gray, gray, gray], axis=1).astype(np.float32)
    blended = np.clip(gray_3ch * (1 - alpha) + cat_color_arr * alpha, 0, 255).astype(np.uint8)
    colors = blended.tolist()
    
    cat_counts = collections.Counter(cats_list)
    
    box_center = [
        float((np.max(x) + np.min(x)) / 2),
        float((np.max(y) + np.min(y)) / 2),
        float((np.max(z) + np.min(z)) / 2),
    ]
    
    # Origin = min coordinates for reconstructing absolute coords
    origin = [float(np.min(x)), float(np.min(y)), float(np.min(z))]
    
    return {
        'total_points': total_points,
        'displayed_points': len(cats_list),
        'positions': xyz.tolist(),
        'colors': colors,
        'categories': cats_list,
        'category_counts': cat_counts,
        'box_center': box_center,
        'origin': origin,
        'method': 'ASPRS+Heuristic',
        'epsg': epsg_code,
    }
