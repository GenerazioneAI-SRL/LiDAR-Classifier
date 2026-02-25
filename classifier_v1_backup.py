"""
LiDAR Point Cloud Classifier v4
Uses ASPRS ground classification (class 2) as foundation.
Produces: suolo, strada, acqua, edificio, vegetazione_bassa/media/alta, rumore_basso/alto

Miglioramenti v4 vs v3:
- DTM robusto: percentile 10 invece di media (terreno più accurato)
- detect_noise(): classifica rumore_basso/alto con z-score per cella
- Last-return di multi-return → vegetazione prioritaria (prima del check edificio)
- Soglia HAG edificio abbassata a 1.5m + espansione footprint per facade
- cleanup_building_vegetation_boundary(): elimina veg spot vicino agli edifici
- spatial_label_smoothing(): rimuove salt-and-pepper post-classificazione
- Planarity con finestra 7x7 invece di 5x5 (più stabile)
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
    'ponte': 'Ponte / Viadotto',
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
    'ponte': [160, 32, 240],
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

    # Seconda passata: usa il 10° percentile per cella (più robusto della media,
    # meno soggetto a punti elevati residui sul terreno)
    dtm_low = np.full((ny, nx), np.nan, dtype=np.float64)
    dtm_low[has_data] = sum_z[has_data] / count[has_data]  # partenza = media
    # Accumula valori bassi: sostituisce la cella con percentile basso
    # usando un approccio a due passate (mean → poi correggi con outlier low)
    sum_low = np.zeros((ny, nx), dtype=np.float64)
    count_low = np.zeros((ny, nx), dtype=np.int32)
    low_thresh = dtm.copy()
    low_thresh[np.isnan(low_thresh)] = np.nanmedian(dtm) if np.any(has_data) else 0
    # Punti del terreno sotto la media locale (= profilo basso vero)
    below_mean = gz <= (low_thresh[cy, cx] + 0.15)  # entro 15cm sopra media
    np.add.at(sum_low, (cy[below_mean], cx[below_mean]), gz[below_mean])
    np.add.at(count_low, (cy[below_mean], cx[below_mean]), 1)
    has_low = count_low > 0
    dtm[has_low] = sum_low[has_low] / count_low[has_low]
    dtm[~has_data] = np.nan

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


def detect_noise(x, y, hag, nx, ny, cell_size=1.0):
    """
    Classifica rumore_basso e rumore_alto.
    - rumore_alto: HAG > 100m oppure z-score > 6 rispetto al vicinato
    - rumore_basso: HAG < -2m (sotto il DTM, impossibile fisicamente)
    Restituisce due maschere booleane (high_noise, low_noise).
    """
    high_noise = hag > 100.0
    low_noise  = hag < -2.0

    # Outlier statistici per cella: z-score del HAG vs vicinato 5x5
    cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
    cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)

    hag_f = hag.astype(np.float64)
    h_sum  = np.zeros((ny, nx), dtype=np.float64)
    h_sum2 = np.zeros((ny, nx), dtype=np.float64)
    h_cnt  = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(h_sum,  (cy, cx), hag_f)
    np.add.at(h_sum2, (cy, cx), hag_f ** 2)
    np.add.at(h_cnt,  (cy, cx), 1)

    # Smooth su finestra 5x5 per statistiche di vicinato
    hs  = ndi.uniform_filter(h_sum,              size=5, mode='nearest')
    hs2 = ndi.uniform_filter(h_sum2,             size=5, mode='nearest')
    hc  = ndi.uniform_filter(h_cnt.astype(float), size=5, mode='nearest')

    hc_safe = np.where(hc > 0, hc, 1.0)
    cell_mean = hs / hc_safe
    cell_var  = np.maximum(hs2 / hc_safe - cell_mean ** 2, 0)
    cell_std  = np.sqrt(cell_var)

    pt_mean = cell_mean[cy, cx]
    pt_std  = np.maximum(cell_std[cy, cx], 0.3)  # std minimo 0.3m
    z_score = np.abs(hag_f - pt_mean) / pt_std

    # Outlier isolati con zscore > 6 in cella con almeno 6 vicini
    nbr_count = hc[cy, cx]
    isolated_high = (z_score > 6.0) & (hag_f > pt_mean) & (nbr_count > 6)
    isolated_low  = (z_score > 6.0) & (hag_f < pt_mean) & (nbr_count > 6)

    high_noise = high_noise | isolated_high
    low_noise  = low_noise  | isolated_low

    n_hi = int(np.sum(high_noise))
    n_lo = int(np.sum(low_noise))
    if n_hi + n_lo > 0:
        print(f"  Noise: {n_hi} rumore_alto, {n_lo} rumore_basso")
    return high_noise, low_noise


def cleanup_building_vegetation_boundary(x, y, hag, cats, nx, ny, cell_size=1.0):
    """
    Elimina pixel di vegetazione spuri all'interno o ai bordi degli edifici.

    Strategia:
    1. Costruisce il footprint degli edifici rilevati.
    2. Filtra solo blob di dimensione minima (≥ 40 celle) per non espandere
       falsi positivi rimasti su scarpate/fossi.
    3. Espande il footprint di 2 celle (≈2m).
    4. Punti classificati come vegetazione nella zona espansa AND
       con HAG compatibile con l'altezza dell'edificio → reclassificati come edificio.
    5. Riempie le celle di edificio isolate all'interno del footprint compatto
       (punti sulla facciata che hag < soglia building).
    """
    cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
    cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)

    bld_mask_pts = cats == 'edificio'
    if not np.any(bld_mask_pts):
        return cats

    # Grid: footprint edifici e HAG massimo per cella
    bld_grid_all = np.zeros((ny, nx), dtype=bool)
    bld_hag_max  = np.zeros((ny, nx), dtype=np.float32)
    bld_grid_all[cy[bld_mask_pts], cx[bld_mask_pts]] = True
    np.maximum.at(bld_hag_max,
                  (cy[bld_mask_pts], cx[bld_mask_pts]),
                  hag[bld_mask_pts].astype(np.float32))

    # ── Filtra solo blob GRANDI (>= 40 celle chiuse) ──
    # I blob piccoli su scarpate/fossi NON vengono espansi per evitare
    # di convertire vegetazione vicina a "edificio" erroneamente.
    bld_closed = ndi.binary_closing(bld_grid_all, iterations=2)
    bl_labels, bl_num = ndi.label(bld_closed)
    bld_grid = np.zeros((ny, nx), dtype=bool)  # solo blob grandi
    if bl_num > 0:
        bl_sizes = np.bincount(bl_labels.ravel(), minlength=bl_num + 1)
        bl_sizes[0] = 0
        large_ids = np.where(bl_sizes >= 40)[0]
        if len(large_ids) > 0:
            large_mask = np.isin(bl_labels, large_ids)
            bld_grid = bld_grid_all & large_mask

    # Hag massimo nell'area di un edificio (finestra 7x7)
    roof_hag = ndi.maximum_filter(bld_hag_max, size=7, mode='nearest')

    # Espansione footprint + zona fringe (solo blob grandi)
    bld_expanded = ndi.binary_dilation(bld_grid, iterations=2)
    fringe       = bld_expanded & ~bld_grid

    veg_cats = {'vegetazione_bassa', 'vegetazione_media', 'vegetazione_alta'}
    # Vettoriale: 3 confronti numpy invece di loop Python su 40M elementi
    veg_pts = (cats == 'vegetazione_bassa') | (cats == 'vegetazione_media') | (cats == 'vegetazione_alta')

    pt_in_fringe    = fringe[cy, cx]
    local_roof_hag  = roof_hag[cy, cx]

    # Reclassifica: nella fringe, vegetazione con HAG <= altezza tetto + 1m
    reclass = pt_in_fringe & veg_pts & (hag > 0.3) & (hag <= local_roof_hag + 1.0)

    n_reclass = int(np.sum(reclass))
    if n_reclass > 0:
        cats = cats.copy()
        cats[reclass] = 'edificio'
        print(f"  Building-veg boundary cleanup: {n_reclass} punti veg → edificio")

    # ── Seconda passata: facciata (stessa X,Y footprint, HAG basso) ──
    # Punti non classificati (cats == '') o vegetazione nell'interno del footprint
    # con HAG > 0.5m → devono essere facciata dell'edificio
    pt_in_bld = bld_grid[cy, cx]
    inner_unclassified = pt_in_bld & (hag > 0.5) & (cats == '')
    if np.any(inner_unclassified):
        cats[inner_unclassified] = 'edificio'
        print(f"  Facade fill: {int(np.sum(inner_unclassified))} punti → edificio")

    inner_veg = pt_in_bld & veg_pts & (hag > 0.5) & (hag <= local_roof_hag + 0.5)
    if np.any(inner_veg):
        cats[inner_veg] = 'edificio'
        print(f"  Inner veg→edificio: {int(np.sum(inner_veg))} punti")

    return cats


def spatial_label_smoothing(x, y, cats, nx, ny, cell_size=1.0, window=5):
    """
    Smoothing post-classificazione basato su majority vote su griglia.
    Rimuove il rumore 'sale e pepe' (pixel isolati con label sbagliata).

    Logica:
    - Costruisce griglia con label dominante per cella.
    - Per ogni cella, se il vicinato WxW ha > 60% di un'altra label,
      e la cella attuale non è una label 'stabile' (acqua, strada, rumore),
      reclassifica i punti in quella cella con la label del vicinato.
    """
    CAT_CODES = {
        'suolo': 1, 'strada': 2, 'acqua': 3,
        'edificio': 4, 'vegetazione_bassa': 5, 'vegetazione_media': 6,
        'vegetazione_alta': 7, 'rumore_basso': 8, 'rumore_alto': 9,
        'ponte': 10,
    }
    CODE_CATS = {v: k for k, v in CAT_CODES.items()}
    STABLE = {2, 3, 8, 9, 10}  # strada, acqua, rumore, ponte → non toccare
    # Aggiunge: lo smoothing non deve mai convertire veg → strada
    # (alberi in mezzo a strade restano veg)
    VEG_CODES = {5, 6, 7}  # vegetazione_bassa/media/alta

    # Vettoriale: evita loop Python su 40M stringhe
    cat_codes = np.ones(len(cats), dtype=np.int32)  # default 1 = suolo
    for name, code in CAT_CODES.items():
        cat_codes[cats == name] = code

    cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
    cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)

    N_CAT = 11
    vote = np.zeros((N_CAT, ny, nx), dtype=np.int32)
    for code in range(1, N_CAT):
        m = cat_codes == code
        if np.any(m):
            np.add.at(vote[code], (cy[m], cx[m]), 1)

    # Label dominante per cella
    cell_label = np.argmax(vote, axis=0).astype(np.int32)
    cell_label[cell_label == 0] = 1  # default suolo

    # Mappa binaria per categoria → uniform_filter → argmax = moda vicinato
    smoothed = np.zeros((N_CAT, ny, nx), dtype=np.float32)
    for code in range(1, N_CAT):
        binary = (cell_label == code).astype(np.float32)
        smoothed[code] = ndi.uniform_filter(binary, size=window, mode='nearest')

    neigh_label    = np.argmax(smoothed, axis=0).astype(np.int32)
    neigh_strength = np.max(smoothed, axis=0)

    # Celle dove il vicinato è fortemente in disaccordo con il label attuale
    change_cells = (
        (neigh_label != cell_label) &
        (neigh_strength > 0.60)
    )
    # Non toccare celle stabili né reclassificare verso label stabili
    for sc in STABLE:
        change_cells[cell_label == sc] = False
        change_cells[neigh_label == sc] = False
    # Non convertire vegetazione → strada (alberi in contesto urbano)
    for vc in VEG_CODES:
        change_cells[(cell_label == vc) & (neigh_label == 2)] = False

    # Nuovi label per i punti nelle celle cambiate
    pt_stable = np.isin(cat_codes, list(STABLE))
    pt_new_code = np.where(
        change_cells[cy, cx] & ~pt_stable,
        neigh_label[cy, cx],
        cat_codes
    )

    changed = pt_new_code != cat_codes
    n_changed = int(np.sum(changed))
    if n_changed > 0:
        new_cats = cats.copy()
        # Vettoriale: 9 iterazioni per categoria invece di n_changed iterazioni
        for code, name in CODE_CATS.items():
            m = changed & (pt_new_code == code)
            if np.any(m):
                new_cats[m] = name
        print(f"  Spatial smoothing: {n_changed} punti reclassificati")
        return new_cats

    return cats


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
                              is_ground, cats, dtm, cell_size=1.0, ortho=None):
    """
    Classify non-ground points into:
    - edificio: single-return + elevated + in stable elevated area
    - vegetazione_bassa/media/alta: multi-return or remaining by height
    """
    ny, nx = dtm.shape
    n = len(x)
    
    non_ground = ~is_ground
    is_single   = num_returns == 1
    is_multi    = num_returns > 1
    is_last     = return_num == num_returns  # ultimo ritorno di multi = definitivamente veg

    # ── STEP A: RUMORE già classificato — non toccare ──
    already_noise = (cats == 'rumore_alto') | (cats == 'rumore_basso')

    # ── STEP B: LAST-RETURN di multi-return → vegetazione PRIORITARIA ──
    # Il laser ha penetrato la chioma e rimbalzato sull'ultimo oggetto:
    # quasi certamente è vegetazione. Questa regola ha precedenza sul check edificio.
    definite_veg = non_ground & is_multi & is_last & ~already_noise
    cats[(definite_veg) & (hag >= 0.3) & (hag < 2.0)] = 'vegetazione_bassa'
    cats[(definite_veg) & (hag >= 2.0) & (hag < 5.0)] = 'vegetazione_media'
    cats[(definite_veg) & (hag >= 5.0)]                = 'vegetazione_alta'
    cats[(definite_veg) & (hag < 0.3)]                 = 'suolo'

    # ── STEP C: VEGETATION: tutti i multi-return non-ground rimasti ──
    # Multi-return = laser penetrò qualcosa → vegetazione
    veg_mask = non_ground & is_multi & (cats == '') & ~already_noise

    cats[(veg_mask) & (hag >= 0.3) & (hag < 2.0)] = 'vegetazione_bassa'
    cats[(veg_mask) & (hag >= 2.0) & (hag < 5.0)] = 'vegetazione_media'
    cats[(veg_mask) & (hag >= 5.0)]               = 'vegetazione_alta'
    cats[(veg_mask) & (hag < 0.3)]                = 'suolo'  # too low = ground
    
    # ── BUILDINGS: single-return + elevated + FLAT + low multi-return ratio ──
    all_cx = np.clip((x / cell_size).astype(np.int32), 0, nx - 1)
    all_cy = np.clip((y / cell_size).astype(np.int32), 0, ny - 1)

    # ── STEP B2: ORTHO-VEG PRIORITY ───────────────────────────────────────────
    # NDVI > 0.30 nell'ortofoto è il discriminatore più affidabile per vegetazione.
    # Qualsiasi punto elevato in cella verde → veg PRIMA del check edificio.
    # Principale fonte di falsi positivi eliminata: bordi di chioma con single-
    # return piatto (basso col_mr, bassa z_std) passerebbero building_mask senza questa guardia.
    if ortho is not None and ortho.get('is_vegetation') is not None:
        ortho_veg_grid = ortho['is_vegetation']   # bool (grid_ny, grid_nx)
        gny_ov, gnx_ov = ortho_veg_grid.shape
        ov_cx = np.clip(all_cx, 0, gnx_ov - 1)
        ov_cy = np.clip(all_cy, 0, gny_ov - 1)
        pt_in_ortho_veg = ortho_veg_grid[ov_cy, ov_cx]
        ortho_veg_promo = non_ground & pt_in_ortho_veg & (hag > 0.3) & ~already_noise & (cats == '')
        cats[ortho_veg_promo & (hag < 2.0)]                  = 'vegetazione_bassa'
        cats[ortho_veg_promo & (hag >= 2.0) & (hag < 5.0)]  = 'vegetazione_media'
        cats[ortho_veg_promo & (hag >= 5.0)]                 = 'vegetazione_alta'
        n_ov = int(np.sum(ortho_veg_promo))
        if n_ov > 0:
            print(f"  Ortho-veg priority: {n_ov} punti → vegetazione (NDVI/RGB ortofoto)")
    else:
        pt_in_ortho_veg = np.zeros(len(x), dtype=bool)

    # HAG grid: max HAG per cell for non-ground single-return points
    hag_grid = np.zeros((ny, nx), dtype=np.float32)
    ng_single = non_ground & is_single & ~already_noise
    if np.any(ng_single):
        np.maximum.at(hag_grid, (all_cy[ng_single], all_cx[ng_single]), hag[ng_single])

    # Smooth to find neighborhoods with consistent elevation
    # Usare size=5 invece di 3 per evitare false positivo su punti isolati
    hag_smooth = ndi.uniform_filter(hag_grid.astype(np.float64), size=5, mode='nearest')
    elevated_area = hag_smooth > 1.5  # abbassato da 2.0 → cattura anche edifici bassi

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
    # Finestra 7x7 = più stabile, evita false classificazioni su singoli pixel
    z_std_smooth = ndi.uniform_filter(z_std, size=7, mode='nearest')
    flat_roof_area = z_std_smooth < 1.2  # < 1.2m std = flat (edificio più selettivo)
    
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
    mr_ratio_smooth = ndi.uniform_filter(mr_ratio.astype(np.float64), size=7, mode='nearest')
    low_multireturn = mr_ratio_smooth < 0.35  # < 35% multi-return = edificio (più selettivo)

    # ── COLUMN MR RATIO: multi-return su TUTTA la colonna (ground + non-ground) ──
    # Discriminatore chiave albero vs edificio:
    # - Alberi: anche se il top è single-return, il laser penetra la chioma e
    #   produce multi-return a quote inferiori → colonna alta MR ratio
    # - Edifici: tutto single-return dall'alto al basso (tetto solido)
    col_mr_count   = np.zeros((ny, nx), dtype=np.int32)
    col_all_count  = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(col_all_count, (all_cy, all_cx), 1)
    if np.any(is_multi):
        np.add.at(col_mr_count, (all_cy[is_multi], all_cx[is_multi]), 1)
    col_mr_ratio = np.zeros((ny, nx), dtype=np.float32)
    has_col = col_all_count > 0
    col_mr_ratio[has_col] = col_mr_count[has_col] / col_all_count[has_col]
    # Smooth ampio (5x5): finestra ridotta per limitare il bleed da alberi vicini.
    # Con 9x9 le celle di un viadotto vicino ad alberi assorbivano MR alto dai vicini.
    col_mr_smooth = ndi.uniform_filter(col_mr_ratio.astype(np.float64), size=5, mode='nearest')
    low_col_mr = col_mr_smooth < 0.25  # < 25% MR in tutta la colonna = quasi certamente edificio
    
    # ── SLOPE CHECK: pareti di fosso / scarpate non sono edifici ──
    # Calcola pendenza del DTM: se il terreno sottostante è ripido, non può
    # esserci un edificio (i costruttori non edificano su pareti di 30°).
    dy_dtm, dx_dtm = np.gradient(dtm, cell_size)
    slope_dtm = np.degrees(np.arctan(np.sqrt(dx_dtm**2 + dy_dtm**2)))
    # Smooth su 5x5 per evitare spike da interpolazione DTM
    slope_smooth = ndi.uniform_filter(slope_dtm, size=5, mode='nearest')
    flat_ground_area = slope_smooth < 25.0  # edifici solo su pendenza < 25°

    # Buildings: elevated + flat roof + low multi-return ratio + terreno piatto
    pt_in_elevated  = elevated_area[all_cy, all_cx]
    pt_flat_roof    = flat_roof_area[all_cy, all_cx]
    pt_low_mr       = low_multireturn[all_cy, all_cx]
    pt_flat_ground  = flat_ground_area[all_cy, all_cx]
    pt_low_col_mr   = low_col_mr[all_cy, all_cx]   # NUOVO: colonna single-return

    building_mask = (
        non_ground & is_single &
        (hag > 1.5) &
        pt_in_elevated &
        pt_flat_roof &
        pt_low_mr &
        pt_flat_ground &
        pt_low_col_mr &       # esclude alberi con MR in colonna
        ~pt_in_ortho_veg &    # ORTHO: cella con NDVI>0.30 = vegetazione certa, non edificio
        (cats == '') &
        ~already_noise
    )
    cats[building_mask] = 'edificio'

    # ── POST-PROCESSING: rimozione blob edificio falsi positivi ──
    # Blob piccoli (< 40 celle) in zone senza contesto urbano sono falsi positivi.
    # Tutto su GRIGLIA — zero iterazioni su punti (era O(n_blobs * n_pts), ora O(grid)).
    bld_grid_pre = np.zeros((ny, nx), dtype=bool)
    bld_pts_pre = cats == 'edificio'
    if np.any(bld_pts_pre):
        bld_grid_pre[all_cy[bld_pts_pre], all_cx[bld_pts_pre]] = True
        bld_grid_pre = ndi.binary_closing(bld_grid_pre, iterations=2)

        road_grid_pre = np.zeros((ny, nx), dtype=bool)
        road_pts_pre = cats == 'strada'
        if np.any(road_pts_pre):
            road_grid_pre[all_cy[road_pts_pre], all_cx[road_pts_pre]] = True

        # Pre-calcola griglia vegetazione UNA VOLTA (non nel loop)
        veg_grid_pre = np.zeros((ny, nx), dtype=bool)
        # Vettoriale: evita loop Python su n_points per costruire maschera veg
        veg_mask_pre = (
            (cats == 'vegetazione_bassa') |
            (cats == 'vegetazione_media') |
            (cats == 'vegetazione_alta')
        )
        if np.any(veg_mask_pre):
            veg_grid_pre[all_cy[veg_mask_pre], all_cx[veg_mask_pre]] = True

        # Pre-calcola density maps con uniform_filter (O(grid), non O(n_blobs*grid))
        # - road_density_map: frazione di celle road in vicinato 17x17 (raggio 8)
        # - veg_density_map: frazione di celle veg in vicinato 17x17
        win = 17  # = raggio 8 * 2 + 1
        road_density_map = ndi.uniform_filter(road_grid_pre.astype(np.float32),
                                              size=win, mode='nearest')
        veg_density_map  = ndi.uniform_filter(veg_grid_pre.astype(np.float32),
                                              size=win, mode='nearest')
        bld_density_map  = ndi.uniform_filter(bld_grid_pre.astype(np.float32),
                                              size=win, mode='nearest')

        pre_labels, pre_num = ndi.label(bld_grid_pre)
        false_blobs = []
        if pre_num > 0:
            for bid in range(1, pre_num + 1):
                bmask = pre_labels == bid
                bsize = int(np.sum(bmask))
                if bsize >= 40:
                    continue  # blob abbastanza grande → sicuramente edificio

                # Leggi statistiche medie dal vicinato tramite density maps
                # (lookup O(bsize) invece di dilation O(grid))
                road_nearby   = float(np.mean(road_density_map[bmask]))
                veg_context   = float(np.mean(veg_density_map[bmask]))
                other_bld     = float(np.mean(bld_density_map[bmask]))

                is_false = (
                    road_nearby < 0.02 and    # < 2% road nel vicinato
                    other_bld   < 0.05 and    # < 5% altri edifici nel vicinato
                    veg_context > 0.30         # > 30% vegetazione nel vicinato
                )
                if is_false:
                    false_blobs.append(bid)

        if false_blobs:
            false_mask_grid = np.isin(pre_labels, false_blobs)
            pt_in_false = false_mask_grid[all_cy, all_cx]
            revert = bld_pts_pre & pt_in_false
            cats[revert] = 'suolo'
            print(f"  Falsi edifici rimossi: {int(np.sum(revert))} punti "
                  f"in {len(false_blobs)} blob isolati")

    # ── Espansione footprint: facade e bordi di tetto ──
    # Closing CONSERVATIVO (iterations=1) per riempire solo buchi minuscoli.
    # NO dilation: evita di inghiottire alberi adiacenti o deck di ponti.
    bld_footprint = np.zeros((ny, nx), dtype=bool)
    bld_pts_now = cats == 'edificio'
    if np.any(bld_pts_now):
        bld_footprint[all_cy[bld_pts_now], all_cx[bld_pts_now]] = True
        bld_footprint = ndi.binary_closing(bld_footprint, iterations=1)  # era 3+dilation

    facade_mask = (
        non_ground & is_single &
        (hag > 0.5) &
        bld_footprint[all_cy, all_cx] &
        pt_low_col_mr &   # NUOVO: anche la facciata deve avere colonna single-return
        (cats == '') &
        ~already_noise
    )
    cats[facade_mask] = 'edificio'
    if np.any(facade_mask):
        print(f"  Facade points: {int(np.sum(facade_mask))} punti catturati")
    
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
    remaining = non_ground & (cats == '') & ~already_noise
    cats[remaining & (hag >= 0.3) & (hag < 2.0)] = 'vegetazione_bassa'
    cats[remaining & (hag >= 2.0) & (hag < 5.0)] = 'vegetazione_media'
    cats[remaining & (hag >= 5.0)]               = 'vegetazione_alta'
    cats[remaining & (hag < 0.3)]                = 'suolo'

    return cats



def load_ortho_grid(ortho_path, x_abs_min, x_abs_max, y_abs_min, y_abs_max, grid_nx, grid_ny):
    """
    Carica l'ortofoto TIF e la ricampiona alla griglia 1m del LiDAR.
    Restituisce dict con R,G,B,NIR (float32 grid_ny×grid_nx),
    ndvi (float32), is_asphalt (bool). None se non disponibile.
    """
    if not _HAS_RASTERIO:
        print("  Ortho: rasterio non disponibile, skip")
        return None
    try:
        with rasterio.open(ortho_path) as src:
            tb = src.bounds
            if (x_abs_max < tb.left or x_abs_min > tb.right or
                    y_abs_max < tb.bottom or y_abs_min > tb.top):
                print("  Ortho: non copre l'area LAZ, skip")
                return None
            # Finestra nel TIF corrispondente all'area LAZ
            x0 = max(x_abs_min, tb.left)
            x1 = min(x_abs_max, tb.right)
            y0 = max(y_abs_min, tb.bottom)
            y1 = min(y_abs_max, tb.top)
            win = from_bounds(x0, y0, x1, y1, src.transform)
            # Ricampiona alla griglia 1m (grid_nx × grid_ny)
            data = src.read(
                out_shape=(src.count, grid_ny, grid_nx),
                resampling=RIOResampling.average,
                window=win,
            ).astype(np.float32)
        n_bands = data.shape[0]
        R   = data[0]
        G   = data[1] if n_bands > 1 else data[0]
        B   = data[2] if n_bands > 2 else data[0]
        NIR = data[3] if n_bands > 3 else None
        # NDVI = (NIR - R) / (NIR + R)
        if NIR is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                ndvi = np.where(NIR + R > 0, (NIR - R) / (NIR + R + 1e-6),
                                0.0).astype(np.float32)
        else:
            ndvi = None
        # Asfalto = R≈G≈B (std bassa) + luminosità media (non troppo scuro/chiaro)
        rgb_std  = np.std(np.stack([R, G, B], axis=0), axis=0)
        rgb_mean = (R + G + B) / 3.0
        is_asphalt = (rgb_std < 28) & (rgb_mean > 45) & (rgb_mean < 215)
        # Vegetazione: NDVI > 0.30 con NIR; fallback RGB (verde dominante)
        if ndvi is not None:
            is_vegetation = (ndvi > 0.30)
        else:
            is_vegetation = ((G > R + 10) & (G > B + 5) & (rgb_mean < 200))
        # Acqua: bassa riflettanza totale, B non inferiore a R/G, NIR quasi zero
        is_water_ortho = (rgb_mean < 80) & (B >= R - 10) & (B >= G - 10)
        if NIR is not None:
            is_water_ortho = is_water_ortho & (NIR < 40)
        print(f"  Ortofoto caricata: {grid_nx}×{grid_ny} celle, {n_bands} bande")
        if ndvi is not None:
            veg_frac = float(np.mean(ndvi > 0.25))
            print(f"  NDVI: {veg_frac*100:.1f}% veg | Veg-grid: {float(np.mean(is_vegetation))*100:.1f}%")
        asph_frac = float(np.mean(is_asphalt))
        wat_frac  = float(np.mean(is_water_ortho))
        print(f"  Asfalto: {asph_frac*100:.1f}% | Acqua ortofoto: {wat_frac*100:.1f}%")
        return {'R': R, 'G': G, 'B': B, 'NIR': NIR,
                'ndvi': ndvi, 'is_asphalt': is_asphalt,
                'is_vegetation': is_vegetation, 'is_water': is_water_ortho}
    except Exception as exc:
        print(f"  Ortofoto load fallita: {exc}")
        return None


def process_point_cloud(filepath, max_points=999999999, ortho_path=None):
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

    # ═══ STEP 2b: Carica ortofoto (opzionale) ═══
    ortho = None
    if ortho_path:
        print(f"  Caricamento ortofoto: {ortho_path}")
        ortho = load_ortho_grid(
            ortho_path,
            float(x.min()), float(x.max()),
            float(y.min()), float(y.max()),
            grid_nx, grid_ny
        )

    hag = compute_hag(rel_x, rel_y, rel_z, dtm, cell_size=cell_size)

    # If no ASPRS ground, infer it from HAG
    if not has_asprs_ground:
        is_ground = hag < 0.5

    # ═══ STEP 3b: Noise detection (PRIMA della classificazione) ═══
    print("  Noise detection...")
    high_noise_mask, low_noise_mask = detect_noise(
        rel_x, rel_y, hag, grid_nx, grid_ny, cell_size=cell_size
    )
    # Pre-marca il vettore cats con i rumori
    cats_noise_pre = np.full(n, '', dtype='U20')
    cats_noise_pre[high_noise_mask] = 'rumore_alto'
    cats_noise_pre[low_noise_mask & ~high_noise_mask] = 'rumore_basso'

    # ═══ STEP 4: Build intensity + count grids ═══
    mean_int, count_grid, _, _ = build_intensity_grid(
        rel_x, rel_y, intensity, cell_size=cell_size
    )
    
    # ═══ STEP 5: Classify ground (suolo, strada) ═══
    cats = classify_ground_points(
        rel_x, rel_y, rel_z, hag, intensity, is_ground, dtm, cell_size=cell_size
    )
    # Applica etichette rumore pre-calcolate (sovrascrivono ground classification)
    cats[high_noise_mask] = 'rumore_alto'
    cats[low_noise_mask & ~high_noise_mask] = 'rumore_basso'
    
    # ═══ STEP 5b: Ortofoto road/water override a terra ═══
    # Usa il colore RGB per classificare meglio il terreno, indipendentemente
    # dall'intensità LiDAR che può variare per umidità e angolo di scansione.
    if ortho is not None:
        or_cx = np.clip((rel_x / cell_size).astype(np.int32), 0, grid_nx - 1)
        or_cy = np.clip((rel_y / cell_size).astype(np.int32), 0, grid_ny - 1)
        # Terreno con colore asfalto + piano → strada
        dy_r, dx_r = np.gradient(dtm, cell_size)
        slope_r = np.degrees(np.arctan(np.sqrt(dx_r**2 + dy_r**2)))
        flat_r = slope_r < 8.0
        ortho_asph_pt = ortho['is_asphalt'][or_cy, or_cx]
        ortho_road_pts = is_ground & ortho_asph_pt & flat_r[or_cy, or_cx] & (cats == 'suolo')
        if np.any(ortho_road_pts):
            cats[ortho_road_pts] = 'strada'
            print(f"  Ortho road (5b): {int(np.sum(ortho_road_pts))} suolo → strada (colore asfalto)")
        # Terreno con colore acqua (scuro + blue-ish) → acqua
        if 'is_water' in ortho:
            ortho_wat_pt = ortho['is_water'][or_cy, or_cx]
            ortho_water_pts = is_ground & ortho_wat_pt & (cats != 'acqua')
            if np.any(ortho_water_pts):
                cats[ortho_water_pts] = 'acqua'
                print(f"  Ortho water (5b): {int(np.sum(ortho_water_pts))} → acqua (colore scuro/blu)")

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
        is_ground, cats, dtm, cell_size=cell_size, ortho=ortho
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

    # ── Griglia dei punti non-ground elevati (HAG 1-30m) ──────────────────────
    is_single_ret = num_returns == 1
    elev_base = ~is_ground & (hag > 1.0) & (hag < 30.0)

    # Griglia count totale (tutti i ritorni elevati)
    elev_cnt = np.zeros((grid_ny_b, grid_nx_b), dtype=np.int32)
    np.add.at(elev_cnt, (all_cy[elev_base], all_cx[elev_base]), 1)
    has_elevated = elev_cnt > 0

    # Griglia count single-return elevati (ponte = quasi tutto single)
    deck_sr = elev_base & is_single_ret
    sr_cnt = np.zeros((grid_ny_b, grid_nx_b), dtype=np.int32)
    if np.any(deck_sr):
        np.add.at(sr_cnt, (all_cy[deck_sr], all_cx[deck_sr]), 1)
    has_deck = sr_cnt > 0

    # ── z_std per cella: superfici piatte (deck) vs vegetazione (chioma) ─────
    # Deck ponti: z_std < 0.4m   |   Chioma alberi: z_std > 1.0m
    z_sum  = np.zeros((grid_ny_b, grid_nx_b), dtype=np.float64)
    z_sum2 = np.zeros((grid_ny_b, grid_nx_b), dtype=np.float64)
    if np.any(elev_base):
        np.add.at(z_sum,  (all_cy[elev_base], all_cx[elev_base]), rel_z[elev_base])
        np.add.at(z_sum2, (all_cy[elev_base], all_cx[elev_base]), rel_z[elev_base]**2)
    with np.errstate(invalid='ignore'):
        z_mean_cell = np.where(elev_cnt > 0, z_sum / np.maximum(elev_cnt, 1), 0.0)
        z_var_cell  = np.where(elev_cnt > 1,
                               z_sum2 / np.maximum(elev_cnt, 1) - z_mean_cell**2, 99.0)
    z_std_cell = np.sqrt(np.maximum(z_var_cell, 0.0))
    flat_surface = z_std_cell < 0.5   # piatto = deck o tetto

    # ── Intensità media per cella (punti elevati single-return) ──────────────
    # Asfalto/calcestruzzo ≈ intensità simile alle strade → uso soglia da ground
    int_sum_e = np.zeros((grid_ny_b, grid_nx_b), dtype=np.float64)
    if np.any(deck_sr):
        np.add.at(int_sum_e, (all_cy[deck_sr], all_cx[deck_sr]),
                  intensity[deck_sr].astype(np.float64))
    int_mean_e = np.where(sr_cnt > 0, int_sum_e / np.maximum(sr_cnt, 1), np.nan)

    # Soglia intensità: calcoliamo la mediana delle strade già classificate
    road_pts_int = cats == 'strada'
    if np.any(road_pts_int):
        road_int_median = float(np.median(intensity[road_pts_int]))
        road_int_std    = float(np.std(intensity[road_pts_int]))
    else:
        road_int_median = float(np.percentile(intensity[is_ground], 30))
        road_int_std    = float(np.std(intensity[is_ground]))
    # Deck pontile = intensità entro ±2.5σ dalla mediana delle strade
    road_like_int = (int_mean_e >= road_int_median - 2.5 * road_int_std) & \
                    (int_mean_e <= road_int_median + 2.5 * road_int_std)

    # ── Candidati deck "solidi" (flat + single-return + intensity road-like) ─
    # Se disponibile l'ortofoto, aggiungiamo la conferma del colore asfalto:
    # asfalto = R≈G≈B (grigio) + luminosità media → molto selettivo vs vegetazione
    # flat_surface sempre obbligatoria: la chioma ha z_std alta, il deck no.
    # road_like_int O is_asphalt: con ortofoto il colore grigio asfalto è più
    # diretto dell'intensità LiDAR (che varia per umidità/angolo).
    if ortho is not None:
        solid_deck = has_deck & flat_surface & (road_like_int | ortho['is_asphalt'])
        n_sd_int  = int(np.sum(has_deck & flat_surface & road_like_int))
        n_sd_asph = int(np.sum(has_deck & flat_surface & ortho['is_asphalt']))
        print(f"    Deck solidi: {np.sum(solid_deck)} celle (int={n_sd_int}, asph={n_sd_asph})")
    else:
        solid_deck = has_deck & flat_surface & road_like_int

    # ── 1. Void regions (fiumi, burroni aperti) ───────────────────────────────
    # Ground presence
    ground_count = np.zeros((grid_ny_b, grid_nx_b), dtype=np.int32)
    if np.any(is_ground):
        np.add.at(ground_count, (all_cy[is_ground], all_cx[is_ground]), 1)
    has_ground_grid = ground_count > 0

    truly_empty = ~has_ground_grid & ~has_elevated
    empty_labels, empty_num = ndi.label(truly_empty)
    large_empty = np.zeros((grid_ny_b, grid_nx_b), dtype=bool)
    if empty_num > 0:
        empty_sizes = np.bincount(empty_labels.ravel(), minlength=empty_num + 1)
        empty_sizes[0] = 0
        large_ids = np.where(empty_sizes >= 30)[0]
        if len(large_ids) > 0:
            large_empty = np.isin(empty_labels, large_ids)
            for lid in large_ids:
                print(f"    Empty void {lid}: size={empty_sizes[lid]}")
    print(f"    Total truly-empty void cells: {np.sum(large_empty)}")

    # ── 2. Bridge zone: due metodi combinati ─────────────────────────────────
    # Metodo A: deck adiacente al void (bordi del ponte)
    void_exp_small = ndi.binary_dilation(large_empty, iterations=5)
    deck_near_void = void_exp_small & has_deck

    # Metodo B: solid deck DIRETTAMENTE sopra una zona void dilatata (centro del ponte)
    # Un ponte largo 20m con void largo 50m: espandendo 30 celle copriamo l'intero deck
    void_exp_large = ndi.binary_dilation(large_empty, iterations=30)
    deck_over_void = void_exp_large & solid_deck & ~has_ground_grid

    bridge_zone = deck_near_void | deck_over_void

    # ── 3. Morfologia per collegare il deck ───────────────────────────────────
    bridge_grid = ndi.binary_closing(bridge_zone, iterations=3)
    bridge_grid = ndi.binary_opening(bridge_grid, iterations=1)

    # ── 4. Label + filtro blob per connessione stradale ───────────────────────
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
            if bsize < 10:
                continue

            # Road connectivity
            bdilated = ndi.binary_dilation(bmask, iterations=5)
            road_touch = np.sum(bdilated & road_grid_br)

            bys, bxs = np.where(bmask)
            bh = bys.max() - bys.min() + 1
            bw = bxs.max() - bxs.min() + 1
            baspect = max(bh, bw) / max(min(bh, bw), 1)

            if road_touch > 5 and baspect > 1.1:
                bridge_blobs.append(bid)
                print(f"    Bridge blob {bid}: size={bsize} aspect={baspect:.1f} "
                      f"road_touch={road_touch}")

        if bridge_blobs:
            bridge_blob_mask = np.isin(br_labels, bridge_blobs)

            # Per ogni blob confermato: espandi traversalmente per catturare
            # il centro del deck (che può essere edificio o non rilevato).
            # Strategia: closing locale molto largo che "attraversa" il void
            # tra le due sponde → poi interseca con has_deck per non catturare acqua.
            edif_grid_br = np.zeros((grid_ny_b, grid_nx_b), dtype=bool)
            edif_pts_br = cats == 'edificio'
            if np.any(edif_pts_br):
                edif_grid_br[all_cy[edif_pts_br], all_cx[edif_pts_br]] = True

            filled_bridge = np.zeros((grid_ny_b, grid_nx_b), dtype=bool)
            for bid in bridge_blobs:
                solo = br_labels == bid
                bys, bxs = np.where(solo)
                # Bounding box esteso per contenere tutto il ponte
                y0 = max(0, int(bys.min()) - 25)
                y1 = min(grid_ny_b, int(bys.max()) + 26)
                x0 = max(0, int(bxs.min()) - 25)
                x1 = min(grid_nx_b, int(bxs.max()) + 26)
                # Nella bounding box: blob + void adiacente + edificio adiacente
                box = (solo | (ndi.binary_dilation(solo, iterations=3) & large_empty)
                             | (ndi.binary_dilation(solo, iterations=8) & edif_grid_br))
                sub = box[y0:y1, x0:x1]
                # Closing largo: collega le due sponde del ponte attraverso il void
                sub_closed = ndi.binary_closing(sub, iterations=20)
                # Fill holes nella sub: cattura il centro del deck
                sub_filled = ndi.binary_fill_holes(sub_closed)
                # Solo celle con punti deck reali (no acqua, no suolo)
                sub_has_deck = has_deck[y0:y1, x0:x1]
                filled_bridge[y0:y1, x0:x1] |= (sub_filled & sub_has_deck)

            filled_bridge = ndi.binary_dilation(filled_bridge, iterations=1)
            pt_in_bridge = filled_bridge[all_cy, all_cx]
            is_veg = np.isin(cats, ['vegetazione_alta', 'vegetazione_media', 'vegetazione_bassa'])
            bridge_reclass = ~is_ground & pt_in_bridge & ~is_veg
            cats[bridge_reclass] = 'ponte'
            print(f"  Bridge detection: {np.sum(bridge_reclass)} points in "
                  f"{len(bridge_blobs)} bridge blobs → ponte")
    
    # ═══ STEP 7c: Override edificio su acqua → strada (ponti non rilevati da 7b) ═══
    # Qualunque punto classificato come edificio che giace sopra l'area acqua
    # (water_mask dilatata) è quasi certamente il deck di un ponte.
    if water_mask is not None:
        wc_cx2 = np.clip((rel_x / cell_size).astype(np.int32), 0, grid_nx - 1)
        wc_cy2 = np.clip((rel_y / cell_size).astype(np.int32), 0, grid_ny - 1)
        water_for_bridge = ndi.binary_dilation(water_mask, iterations=3)
        pt_over_water = water_for_bridge[wc_cy2, wc_cx2]
        bridge_override = (cats == 'edificio') & pt_over_water
        if np.any(bridge_override):
            cats[bridge_override] = 'ponte'
            print(f"  Ponti su acqua: {int(np.sum(bridge_override))} punti edificio → ponte")

    # ═══ STEP 7d: VIADOTTI SU TERRA (land viaduct detection) ═══
    # Problema: viadotti su terra non sono rilevati da Step 7b (che cerca void vuoti)
    # I deck dei viadotti possono finire in 'edificio' o 'vegetazione_alta/media'
    # (se col_mr era alto per alberi vicini). Li cerchiamo direttamente come
    # strutture lineari single-return elevate connesse a strade.
    print("  Land viaduct detection...")
    gny_v, gnx_v = dtm.shape
    all_cx_v = np.clip((rel_x / cell_size).astype(np.int32), 0, gnx_v - 1)
    all_cy_v = np.clip((rel_y / cell_size).astype(np.int32), 0, gny_v - 1)

    # Candidati viadotto: SOLO punti già classificati come 'edificio'.
    # Restringere a edificio evita falsi positivi in vegetazione:
    # alberi con ritorno singolo (comune ai bordi della chioma) passerebbero
    # tutti gli altri filtri. Se il deck del viadotto è stato classificato
    # correttamente come edificio (grazie al col_mr 5×5), viene promosso a ponte.
    is_single_v  = num_returns == 1
    viad_cand    = (cats == 'edificio')

    # Griglia col_mr per filtrare la vegetazione (alberi hanno col_mr > 0.25
    # anche a finestra 5, grazie ai multi-return interni alla chioma)
    col_mr_v = np.zeros((gny_v, gnx_v), dtype=np.float32)
    col_all_v = np.zeros((gny_v, gnx_v), dtype=np.int32)
    col_mr_c  = np.zeros((gny_v, gnx_v), dtype=np.int32)
    np.add.at(col_all_v, (all_cy_v, all_cx_v), 1)
    multi_v = num_returns > 1
    if np.any(multi_v):
        np.add.at(col_mr_c, (all_cy_v[multi_v], all_cx_v[multi_v]), 1)
    has_col_v = col_all_v > 0
    col_mr_v[has_col_v] = col_mr_c[has_col_v] / col_all_v[has_col_v]
    col_mr_v5 = ndi.uniform_filter(col_mr_v.astype(np.float64), size=5, mode='nearest')
    solid_cell = col_mr_v5 < 0.20  # celle dove c'è poca penetrazione = struttura solida

    # Griglia candidati viadotto
    viad_grid = np.zeros((gny_v, gnx_v), dtype=bool)
    if np.any(viad_cand):
        viad_solid = viad_cand & solid_cell[all_cy_v, all_cx_v]
        if np.any(viad_solid):
            viad_grid[all_cy_v[viad_solid], all_cx_v[viad_solid]] = True

    # Morfologia per collegare punti vicini del deck
    viad_grid = ndi.binary_closing(viad_grid, iterations=2)
    viad_grid = ndi.binary_opening(viad_grid, iterations=1)

    # Griglia strade esistenti
    road_grid_v = np.zeros((gny_v, gnx_v), dtype=bool)
    road_pts_v  = cats == 'strada'
    if np.any(road_pts_v):
        road_grid_v[all_cy_v[road_pts_v], all_cx_v[road_pts_v]] = True

    # Griglia ground presence (per ground-void check)
    ground_count_v = np.zeros((gny_v, gnx_v), dtype=np.int32)
    if np.any(is_ground):
        np.add.at(ground_count_v, (all_cy_v[is_ground], all_cx_v[is_ground]), 1)
    has_ground_v = ground_count_v > 0

    # Griglia HAG medio per cella (per distinguere viadotto da tetto edificio)
    hag_sum_v = np.zeros((gny_v, gnx_v), dtype=np.float64)
    hag_cnt_v = np.zeros((gny_v, gnx_v), dtype=np.int32)
    edif_pts = cats == 'edificio'
    if np.any(edif_pts):
        np.add.at(hag_sum_v, (all_cy_v[edif_pts], all_cx_v[edif_pts]), hag[edif_pts])
        np.add.at(hag_cnt_v, (all_cy_v[edif_pts], all_cx_v[edif_pts]), 1)
    hag_mean_v = np.where(hag_cnt_v > 0, hag_sum_v / np.maximum(hag_cnt_v, 1), 0.0)

    # Label e filtro blob
    viad_labels, viad_num = ndi.label(viad_grid)
    viad_blobs = []
    if viad_num > 0:
        road_density_v = ndi.uniform_filter(road_grid_v.astype(np.float32),
                                            size=15, mode='nearest')
        for vid in range(1, viad_num + 1):
            vmask = viad_labels == vid
            vsize = int(np.sum(vmask))
            if vsize < 8:
                continue

            vys, vxs = np.where(vmask)
            vh = int(vys.max() - vys.min() + 1)
            vw = int(vxs.max() - vxs.min() + 1)
            vaspect = max(vh, vw) / max(min(vh, vw), 1)

            # Connessione a strade (dilation 4 celle — meno espansione = meno falsi positivi)
            vdil = ndi.binary_dilation(vmask, iterations=4)
            road_conn = int(np.sum(vdil & road_grid_v))

            # Road density media nelle celle del blob
            road_dens_blob = float(np.mean(road_density_v[vmask]))

            # HAG medio dei punti edificio nel blob
            mean_hag_blob = float(np.mean(hag_mean_v[vmask]))

            # Frazione celle senza ground sotto il deck (viadotto → no ground sotto)
            ground_void_ratio = float(np.sum(~has_ground_v[vmask])) / max(vsize, 1)

            # Criteri viadotto su terra — soglie strette per evitare falsi positivi:
            # Un viadotto reale: elongato + connesso a strada + elevato (HAG>4m) + void sotto
            # Un edificio: HAG simile ma ha ground intorno → ground_void_ratio basso
            is_viad = (
                (
                    (vaspect > 5.0 and vsize >= 30 and road_conn > 20) or
                    (vaspect > 3.0 and road_conn > 50 and vsize >= 50) or
                    (vaspect > 2.0 and road_conn > 100 and vsize >= 80)
                ) and
                mean_hag_blob > 3.5 and      # deck elevato (edificio normale: 3-5m, viadotto: 5-15m)
                ground_void_ratio > 0.30     # almeno 30% celle senza ground return sotto
            )
            if is_viad:
                viad_blobs.append(vid)
                print(f"    Viadotto blob {vid}: size={vsize} aspect={vaspect:.1f} "
                      f"road_conn={road_conn} hag={mean_hag_blob:.1f}m void={ground_void_ratio:.2f}")

    if viad_blobs:
        viad_blob_mask = np.isin(viad_labels, viad_blobs)
        viad_blob_mask = ndi.binary_dilation(viad_blob_mask, iterations=1)
        pt_in_viad = viad_blob_mask[all_cy_v, all_cx_v]
        # Reclassifica SOLO edificio → ponte (non toccare vegetazione)
        reclass_viad = (cats == 'edificio') & pt_in_viad
        cats[reclass_viad] = 'ponte'
        print(f"  Land viaducts: {int(np.sum(reclass_viad))} punti → ponte "
              f"in {len(viad_blobs)} blob")

    # ═══ STEP 7e: Riempi vegetazione interna al footprint dei ponti ═══
    # Il deck del ponte ha spesso buchi (vegetazione classificata male).
    # Binary fill holes sul footprint ponte → reclassifica veg interna come ponte.
    print("  Ponte internal veg fill...")
    ponte_grid_e = np.zeros((gny_v, gnx_v), dtype=bool)
    ponte_pts_e  = cats == 'ponte'
    if np.any(ponte_pts_e):
        ponte_grid_e[all_cy_v[ponte_pts_e], all_cx_v[ponte_pts_e]] = True
        # Chiudi buchi piccoli nel footprint
        ponte_filled = ndi.binary_fill_holes(ponte_grid_e)
        ponte_filled = ndi.binary_closing(ponte_filled, iterations=1)
        internal_cells = ponte_filled & ~ponte_grid_e
        if np.any(internal_cells):
            is_veg_e = np.isin(cats, ['vegetazione_alta', 'vegetazione_media', 'vegetazione_bassa'])
            pt_internal = internal_cells[all_cy_v, all_cx_v]
            fill_viad = is_veg_e & pt_internal & ~is_ground
            if np.any(fill_viad):
                cats[fill_viad] = 'ponte'
                print(f"    Ponte fill: {int(np.sum(fill_viad))} punti veg interni → ponte")

    if water_mask is not None:
        # Dilate water mask to cover banks and surface returns
        water_cleanup = ndi.binary_dilation(water_mask, iterations=5)
        wcx = np.clip((rel_x / cell_size).astype(np.int32), 0, grid_nx - 1)
        wcy = np.clip((rel_y / cell_size).astype(np.int32), 0, grid_ny - 1)
        pt_in_water = water_cleanup[wcy, wcx]
        cats[pt_in_water] = 'acqua'
    
    # ═══ STEP 9: Catch-all ═══
    cats[cats == ''] = 'suolo'

    # ═══ STEP 9b: Pulizia bordi edificio-vegetazione ═══
    print("  Building-vegetation boundary cleanup...")
    if ortho is not None and ortho.get('ndvi') is not None:
        # ═══ STEP 9a: NDVI rescue — edificio con NDVI alto → vegetazione ═══
        # Se una cella ha NDVI > 0.3 (chiaramente verde nell'ortofoto)
        # ma è classificata come edificio, è quasi certamente vegetazione
        # che ha passato i filtri LiDAR (es. bordo chioma piatto, single-return).
        print("  NDVI rescue (ortofoto)...")
        ndvi_g = ortho['ndvi']  # shape: (grid_ny, grid_nx)
        gny_nd, gnx_nd = ndvi_g.shape
        cx_nd = np.clip((rel_x / cell_size).astype(np.int32), 0, gnx_nd - 1)
        cy_nd = np.clip((rel_y / cell_size).astype(np.int32), 0, gny_nd - 1)
        # Piante = NDVI alto + edificio
        cell_ndvi_pt = ndvi_g[cy_nd, cx_nd]
        ndvi_rescue = (cats == 'edificio') & (cell_ndvi_pt > 0.30) & ~is_ground
        if np.any(ndvi_rescue):
            # Solo se il blob edificio è piccolo (<80 celle) → non è un vero edificio
            edif_grid_nd = np.zeros((gny_nd, gnx_nd), dtype=bool)
            edif_pts_nd  = cats == 'edificio'
            if np.any(edif_pts_nd):
                edif_grid_nd[cy_nd[edif_pts_nd], cx_nd[edif_pts_nd]] = True
            lbl_nd, num_nd = ndi.label(edif_grid_nd)
            if num_nd > 0:
                sz_nd = np.bincount(lbl_nd.ravel(), minlength=num_nd + 1)
                sz_nd[0] = 0
                small_blobs = np.where(sz_nd < 80)[0]
                small_mask  = np.isin(lbl_nd, small_blobs)
                pt_in_small = small_mask[cy_nd, cx_nd]
                # Blob piccoli (<80 celle) con NDVI>0.30, oppure qualsiasi blob
                # con NDVI>0.55 (chiarissimamente verde = vegetazione certa)
                very_green   = cell_ndvi_pt > 0.55
                rescue_final = ndvi_rescue & (pt_in_small | very_green)
                if np.any(rescue_final):
                    cats[rescue_final] = 'vegetazione_alta'
                    print(f"    NDVI rescue: {int(np.sum(rescue_final))} punti edificio → vegetazione_alta")

    print("  Building-vegetation boundary cleanup...")
    cats = cleanup_building_vegetation_boundary(
        rel_x, rel_y, hag, cats, grid_nx, grid_ny, cell_size=cell_size
    )

    # ═══ STEP 10: Spatial smoothing post-classificazione ═══
    print("  Spatial label smoothing...")
    cats = spatial_label_smoothing(
        rel_x, rel_y, cats, grid_nx, grid_ny, cell_size=cell_size, window=5
    )

    # Rimetti rumore dopo smoothing (lo smoothing non dovrebbe toccarlo, ma per sicurezza)
    cats[high_noise_mask] = 'rumore_alto'
    cats[low_noise_mask & ~high_noise_mask] = 'rumore_basso'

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
    
    # Build category color array — vettoriale, senza loop Python su n_points
    cats_arr = np.array(cats_list)  # una sola conversione list→ndarray
    cat_color_arr = np.full((len(cats_list), 3), 128, dtype=np.float32)
    for cat_name, rgb in CATEGORY_COLORS.items():
        m = cats_arr == cat_name
        if np.any(m):
            cat_color_arr[m] = rgb
    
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
        'method': 'ASPRS+Heuristic v4',
        'epsg': epsg_code,
    }
