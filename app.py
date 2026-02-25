"""
LiDAR Point Cloud Visualization & Classification Server
Supports chunked loading for large point clouds (10M+ points)
"""

import os
import time
import json
import urllib.request
import collections
from flask import Flask, render_template, request, jsonify, send_from_directory, Response
from classifier import process_point_cloud, CATEGORY_NAMES, CATEGORY_COLORS
from pyproj import Transformer
import laspy

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'file_lidar')
ALLOWED_EXTENSIONS = {'laz', 'las'}
CHUNK_SIZE = 1000000  # 1M points per chunk

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max

# Cache for processed point clouds (needed for chunked serving)
_cache = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


import glob


def find_ortho(folder):
    """Restituisce il percorso del primo TIF trovato nella cartella, o None."""
    tifs = glob.glob(os.path.join(folder, '*.tif')) + \
           glob.glob(os.path.join(folder, '*.TIF')) + \
           glob.glob(os.path.join(folder, '*.tiff')) + \
           glob.glob(os.path.join(folder, '*.TIFF'))
    return tifs[0] if tifs else None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/files')
def list_files():
    """Lista file LAZ/LAS che hanno un ortofoto TIF nella stessa cartella."""
    files = []
    if os.path.exists(UPLOAD_FOLDER):
        # File nella cartella radice (solo se c'è TIF)
        root_ortho = find_ortho(UPLOAD_FOLDER)
        if root_ortho:
            for f in sorted(os.listdir(UPLOAD_FOLDER)):
                if allowed_file(f):
                    filepath = os.path.join(UPLOAD_FOLDER, f)
                    size_mb = os.path.getsize(filepath) / (1024 * 1024)
                    files.append({
                        'name': f,
                        'path': f,
                        'folder': '',
                        'size_mb': float(f"{size_mb:.2f}"),
                        'ortho': os.path.basename(root_ortho),
                    })
        # Sottocartelle (1 livello) — solo se c'è TIF nella sottocartella
        for sub in sorted(os.listdir(UPLOAD_FOLDER)):
            subdir = os.path.join(UPLOAD_FOLDER, sub)
            if os.path.isdir(subdir):
                sub_ortho = find_ortho(subdir)
                if not sub_ortho:
                    continue  # Nessun ortofoto → cartella ignorata
                for f in sorted(os.listdir(subdir)):
                    if allowed_file(f):
                        filepath = os.path.join(subdir, f)
                        size_mb = os.path.getsize(filepath) / (1024 * 1024)
                        rel_path = f"{sub}/{f}"
                        files.append({
                            'name': f,
                            'path': rel_path,
                            'folder': sub,
                            'size_mb': float(f"{size_mb:.2f}"),
                            'ortho': os.path.basename(sub_ortho),
                        })
    return jsonify({'files': files})


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload a LAZ/LAS file."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file and allowed_file(file.filename):
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        return jsonify({'message': f'File {file.filename} uploaded successfully'})

    return jsonify({'error': 'Invalid file type. Only .laz and .las files are allowed'}), 400


@app.route('/api/pointcloud/<path:filename>/init')
def init_pointcloud(filename):
    """Process point cloud and return metadata + chunk info."""
    if not allowed_file(filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404

    try:
        max_points = request.args.get('max_points', 15000000, type=int)

        # Cerca ortofoto nella stessa cartella del LAZ (obbligatoria)
        laz_dir = os.path.dirname(filepath)
        ortho_path = find_ortho(laz_dir)
        if not ortho_path:
            return jsonify({'error': 'Nessuna ortofoto trovata per questo file'}), 400
        print(f"  Ortofoto: {os.path.basename(ortho_path)}")

        print(f"Processing {filename} with max_points={max_points}...")
        result = process_point_cloud(filepath, max_points=max_points,
                                     ortho_path=ortho_path)
        
        # Cache the result for chunk serving
        _cache[filename] = result
        
        total_display = len(result['positions'])
        num_chunks = (total_display + CHUNK_SIZE - 1) // CHUNK_SIZE
        
        return jsonify({
            'total_points': result['total_points'],
            'displayed_points': total_display,
            'num_chunks': num_chunks,
            'chunk_size': CHUNK_SIZE,
            'category_counts': result['category_counts'],
            'box_center': result.get('box_center', [0, 0, 0]),
            'origin': result.get('origin', [0, 0, 0]),
            'epsg': result.get('epsg', None),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/pointcloud/<path:filename>/chunk/<int:chunk_id>')
def get_chunk(filename, chunk_id):
    """Get a chunk of point cloud data."""
    if filename not in _cache:
        return jsonify({'error': 'File not processed. Call /init first.'}), 400
    
    result = _cache[filename]
    positions = result['positions']
    colors = result['colors']
    categories = result['categories']
    
    start = chunk_id * CHUNK_SIZE
    end = min(start + CHUNK_SIZE, len(positions))
    
    if start >= len(positions):
        return jsonify({'error': 'Chunk out of range'}), 400
    
    chunk_data = {
        'chunk_id': chunk_id,
        'positions': positions[start:end],
        'colors': colors[start:end],
        'categories': categories[start:end],
    }
    
    # Stream the chunk JSON
    data = json.dumps(chunk_data)
    sock_chunk = 2 * 1024 * 1024  # 2MB socket chunks
    
    def generate():
        for i in range(0, len(data), sock_chunk):
            yield data[i:i + sock_chunk]
    
    return Response(generate(), mimetype='application/json')


@app.route('/api/categories')
def get_categories():
    """Get category definitions."""
    categories = []
    for key, name in CATEGORY_NAMES.items():
        categories.append({
            'key': key,
            'name': name,
            'color': CATEGORY_COLORS[key]
        })
    return jsonify({'categories': categories})


@app.route('/api/convert')
def convert_coords():
    """Convert projected coordinates to lat/lon and reverse geocode."""
    try:
        x = request.args.get('x', type=float)
        y = request.args.get('y', type=float)
        epsg = request.args.get('epsg', type=int)
        if x is None or y is None or epsg is None:
            return jsonify({'error': 'Missing x, y, or epsg parameter'}), 400
        
        t = Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326', always_xy=True)
        lon, lat = t.transform(x, y)
        lat = round(lat, 7)
        lon = round(lon, 7)
        
        result = {'lat': lat, 'lon': lon}
        
        # Reverse geocoding via Nominatim (rate limit: 1 req/sec)
        try:
            # Round to ~11m precision to allow cache hits for nearby points
            cache_key = f"{round(lat, 4)},{round(lon, 4)}"
            if not hasattr(convert_coords, '_geo_cache'):
                convert_coords._geo_cache = {}
            
            if cache_key in convert_coords._geo_cache:
                result['address'] = convert_coords._geo_cache[cache_key]
            else:
                url = (f"https://nominatim.openstreetmap.org/reverse"
                       f"?lat={lat}&lon={lon}&format=json&addressdetails=1"
                       f"&accept-language=it")
                req = urllib.request.Request(url, headers={
                    'User-Agent': 'LiDAR-Viewer/1.0'
                })
                with urllib.request.urlopen(req, timeout=3) as resp:
                    geo = json.loads(resp.read().decode())
                    addr = geo.get('address', {})
                    address_info = {
                        'road': addr.get('road', addr.get('pedestrian', '')),
                        'house_number': addr.get('house_number', ''),
                        'city': addr.get('city', addr.get('town', addr.get('village', addr.get('hamlet', '')))),
                        'province': addr.get('county', ''),
                        'region': addr.get('state', ''),
                        'country': addr.get('country', ''),
                    }
                    convert_coords._geo_cache[cache_key] = address_info
                    result['address'] = address_info
        except Exception:
            pass  # Geocoding is best-effort
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    print(f"\n🔎 LiDAR Viewer running at http://localhost:8080")
    print(f"📁 Looking for LAZ files in: {UPLOAD_FOLDER}\n")
    app.run(debug=True, host='0.0.0.0', port=8080)
