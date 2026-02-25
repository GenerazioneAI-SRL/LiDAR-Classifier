/**
 * LiDAR Viewer — Three.js 3D Point Cloud Viewer
 * Interactive visualization with point picking and category filtering
 */

(function () {
    'use strict';

    // ═══════════════════ State ═══════════════════
    let scene, camera, renderer, controls;
    let pointCloud = null;
    let pointData = null;
    let raycaster, mouse;
    let selectedPointIndex = -1;
    let mouseDownPos = null;
    let miniMap = null;
    let miniMapMarker = null;
    let categoryVisibility = {
        suolo: true,
        strada: true,
        vegetazione_bassa: true,
        vegetazione_media: true,
        vegetazione_alta: true,
        edificio: true,
        acqua: true,
        ponte: true,
    };
    let currentFile = null;

    // DOM references
    const canvas = document.getElementById('viewer-canvas');
    const container = document.getElementById('viewer-container');
    const loadingOverlay = document.getElementById('loading-overlay');
    const loadingText = document.getElementById('loading-text');
    const emptyState = document.getElementById('empty-state');
    const statsEl = document.getElementById('stats');
    const pointInfoEl = document.getElementById('point-info');
    const pointSizeSlider = document.getElementById('point-size-slider');

    // ═══════════════════ Init Three.js ═══════════════════
    function initScene() {
        scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0d1117);

        // Camera
        camera = new THREE.PerspectiveCamera(
            60,
            container.clientWidth / container.clientHeight,
            0.1,
            100000
        );
        camera.position.set(0, 200, 400);

        // Renderer
        renderer = new THREE.WebGLRenderer({
            canvas: canvas,
            antialias: true,
            alpha: false,
        });
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

        // Controls
        controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.08;
        controls.rotateSpeed = 0.6;
        controls.zoomSpeed = 1.2;
        controls.panSpeed = 0.8;
        controls.minDistance = 1;
        controls.maxDistance = 50000;

        // Raycaster for point picking
        raycaster = new THREE.Raycaster();
        raycaster.params.Points.threshold = 2;
        mouse = new THREE.Vector2();

        // Ambient light (subtle)
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.8);
        scene.add(ambientLight);

        // Grid helper
        const gridHelper = new THREE.GridHelper(1000, 50, 0x21262d, 0x161b22);
        scene.add(gridHelper);

        // Events
        window.addEventListener('resize', onResize);
        canvas.addEventListener('mousedown', (e) => { mouseDownPos = { x: e.clientX, y: e.clientY }; });
        canvas.addEventListener('click', onCanvasClick);

        // Start render loop
        animate();
    }

    function onResize() {
        camera.aspect = container.clientWidth / container.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(container.clientWidth, container.clientHeight);
    }

    function animate() {
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
    }

    // ═══════════════════ Point Cloud ═══════════════════
    function buildPointCloud(data) {
        pointData = data;
        const positions = data.positions;
        const colors = data.colors;
        const categories = data.categories;
        const n = positions.length;

        // Remove old point cloud
        if (pointCloud) {
            scene.remove(pointCloud);
            pointCloud.geometry.dispose();
            pointCloud.material.dispose();
        }

        // Create geometry
        const geometry = new THREE.BufferGeometry();
        const posArray = new Float32Array(n * 3);
        const colorArray = new Float32Array(n * 3);

        for (let i = 0; i < n; i++) {
            posArray[i * 3] = positions[i][0];
            posArray[i * 3 + 1] = positions[i][2]; // Z up → Y up
            posArray[i * 3 + 2] = -positions[i][1]; // Flip Y to -Z
            colorArray[i * 3] = colors[i][0] / 255;
            colorArray[i * 3 + 1] = colors[i][1] / 255;
            colorArray[i * 3 + 2] = colors[i][2] / 255;
        }

        geometry.setAttribute('position', new THREE.BufferAttribute(posArray, 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(colorArray, 3));
        geometry.computeBoundingSphere();

        // Material
        const material = new THREE.PointsMaterial({
            size: parseFloat(pointSizeSlider.value),
            vertexColors: true,
            sizeAttenuation: true,
            transparent: true,
            opacity: 0.9,
        });

        pointCloud = new THREE.Points(geometry, material);
        scene.add(pointCloud);

        // Fit camera to bounding sphere
        const sphere = geometry.boundingSphere;
        const dist = sphere.radius * 2.5;
        camera.position.set(
            sphere.center.x + dist * 0.5,
            sphere.center.y + dist * 0.6,
            sphere.center.z + dist * 0.5
        );
        controls.target.copy(sphere.center);
        controls.update();

        // Update grid
        scene.children.forEach((child) => {
            if (child instanceof THREE.GridHelper) {
                scene.remove(child);
            }
        });
        const gridSize = sphere.radius * 4;
        const gridDiv = 50;
        const newGrid = new THREE.GridHelper(gridSize, gridDiv, 0x21262d, 0x161b22);
        newGrid.position.y = sphere.center.y - sphere.radius;
        scene.add(newGrid);

        // Update raycaster threshold based on scale
        raycaster.params.Points.threshold = sphere.radius * 0.005;

        // Update UI
        updateStats(data);
        updateCategoryCounts(data);
    }

    function updateStats(data) {
        document.getElementById('stat-points-val').textContent =
            data.displayed_points.toLocaleString('it-IT');
        document.getElementById('stat-method').textContent =
            data.method === 'ASPRS' ? 'ASPRS' : 'Euristico';
        statsEl.classList.remove('hidden');
    }

    function updateCategoryCounts(data) {
        const counts = data.category_counts;
        for (const [key, val] of Object.entries(counts)) {
            const el = document.getElementById('count-' + key);
            if (el) {
                el.textContent = val.toLocaleString('it-IT');
            }
        }
    }

    // ═══════════════════ Category Filtering ═══════════════════
    function applyVisibilityFilter() {
        if (!pointCloud || !pointData) return;

        const colors = pointCloud.geometry.attributes.color;
        const positions = pointCloud.geometry.attributes.position;
        const categories = pointData.categories;
        const originalColors = pointData.colors;
        const n = categories.length;

        for (let i = 0; i < n; i++) {
            const cat = categories[i];
            const visible = categoryVisibility[cat];

            if (visible) {
                colors.array[i * 3] = originalColors[i][0] / 255;
                colors.array[i * 3 + 1] = originalColors[i][1] / 255;
                colors.array[i * 3 + 2] = originalColors[i][2] / 255;
                // Restore original position
                positions.array[i * 3] = pointData.positions[i][0];
                positions.array[i * 3 + 1] = pointData.positions[i][2];
                positions.array[i * 3 + 2] = -pointData.positions[i][1];
            } else {
                // Move hidden points far away (effectively invisible)
                positions.array[i * 3] = 99999;
                positions.array[i * 3 + 1] = 99999;
                positions.array[i * 3 + 2] = 99999;
                colors.array[i * 3] = 0;
                colors.array[i * 3 + 1] = 0;
                colors.array[i * 3 + 2] = 0;
            }
        }

        colors.needsUpdate = true;
        positions.needsUpdate = true;
    }

    // ═══════════════════ Point Picking ═══════════════════
    function onCanvasClick(event) {
        if (!pointCloud || !pointData) return;

        // Prevent firing on orbit control drag
        if (mouseDownPos) {
            const dx = event.clientX - mouseDownPos.x;
            const dy = event.clientY - mouseDownPos.y;
            if (Math.sqrt(dx * dx + dy * dy) > 3) return; // was a drag, not a click
        }
        const rect = canvas.getBoundingClientRect();
        mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        raycaster.setFromCamera(mouse, camera);
        const intersects = raycaster.intersectObject(pointCloud);

        if (intersects.length > 0) {
            const idx = intersects[0].index;
            selectPoint(idx);
        }
    }

    async function selectPoint(idx) {
        if (!pointData || idx < 0 || idx >= pointData.categories.length) return;

        selectedPointIndex = idx;
        const cat = pointData.categories[idx];
        const pos = pointData.positions[idx];
        const origin = pointData.origin;

        const CATEGORY_DISPLAY = {
            suolo:             { name: 'Suolo',              color: 'rgb(210, 180, 140)', bg: 'rgba(210, 180, 140, 0.12)' },
            strada:            { name: 'Strada',             color: 'rgb(160, 160, 160)', bg: 'rgba(160, 160, 160, 0.12)' },
            vegetazione_bassa: { name: 'Vegetazione Bassa',  color: 'rgb(144, 238, 144)', bg: 'rgba(144, 238, 144, 0.12)' },
            vegetazione_media: { name: 'Vegetazione Media',  color: 'rgb(34,  180,  34)',  bg: 'rgba(34,  180,  34,  0.12)' },
            vegetazione_alta:  { name: 'Vegetazione Alta',   color: 'rgb(0,   120,   0)',  bg: 'rgba(0,   120,   0,  0.12)' },
            edificio:          { name: 'Edificio',           color: 'rgb(255, 140,   0)', bg: 'rgba(255, 140,   0, 0.12)' },
            acqua:             { name: 'Acqua',              color: 'rgb(59,  130, 246)', bg: 'rgba(59,  130, 246, 0.12)' },
            ponte:             { name: 'Ponte',              color: 'rgb(160,  32, 240)', bg: 'rgba(160,  32, 240, 0.12)' },
        };

        const catInfo = CATEGORY_DISPLAY[cat] || CATEGORY_DISPLAY.non_assegnato;

        // Real coordinates (add back origin offset = x_min, y_min, z_min)
        const realX = (pos[0] + origin[0]).toFixed(2);
        const realY = (pos[1] + origin[1]).toFixed(2);
        const realZ = (pos[2] + origin[2]).toFixed(2);

        pointInfoEl.innerHTML = `
            <div class="point-detail">
                <div class="point-category-badge" style="background: ${catInfo.bg}; color: ${catInfo.color}">
                    <span class="badge-dot" style="background: ${catInfo.color}"></span>
                    ${catInfo.name}
                </div>
                <div class="point-coords">
                    <div class="coord-item">
                        <div class="coord-label">X</div>
                        <div class="coord-value">${realX}</div>
                    </div>
                    <div class="coord-item">
                        <div class="coord-label">Y</div>
                        <div class="coord-value">${realY}</div>
                    </div>
                    <div class="coord-item">
                        <div class="coord-label">Z</div>
                        <div class="coord-value">${realZ} m</div>
                    </div>
                </div>
                <div id="mini-map" style="height:180px;border-radius:8px;margin-top:10px;overflow:hidden;background:var(--bg-tertiary);"></div>
                <div id="geo-info" class="geo-info">
                    <span class="placeholder-text">📍 Caricamento posizione...</span>
                </div>
            </div>
        `;

        // Highlight selected point (flash effect)
        highlightPoint(idx);

        // Fetch lat/lon + address if EPSG is available
        const epsg = pointData.epsg;
        if (epsg) {
            try {
                const res = await fetch(`/api/convert?x=${realX}&y=${realY}&epsg=${epsg}`);
                const geo = await res.json();
                if (geo.lat && geo.lon) {
                    // Leaflet mini-map
                    const mapEl = document.getElementById('mini-map');
                    if (miniMap) { miniMap.remove(); miniMap = null; }
                    miniMap = L.map(mapEl, { zoomControl: false, attributionControl: false }).setView([geo.lat, geo.lon], 17);
                    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                        maxZoom: 19,
                    }).addTo(miniMap);
                    miniMapMarker = L.marker([geo.lat, geo.lon]).addTo(miniMap);
                    setTimeout(() => miniMap.invalidateSize(), 100);

                    // Geo info: coordinates + address
                    const geoInfoEl = document.getElementById('geo-info');
                    const addr = geo.address || {};
                    const roadLine = addr.road ? (addr.house_number ? `${addr.road}, ${addr.house_number}` : addr.road) : '';
                    const cityLine = [addr.city, addr.province].filter(Boolean).join(', ');
                    const regionLine = addr.region || '';

                    geoInfoEl.innerHTML = `
                        <div class="geo-coords-row">
                            <div class="coord-item">
                                <div class="coord-label">Lat</div>
                                <div class="coord-value">${geo.lat.toFixed(6)}</div>
                            </div>
                            <div class="coord-item">
                                <div class="coord-label">Lon</div>
                                <div class="coord-value">${geo.lon.toFixed(6)}</div>
                            </div>
                        </div>
                        ${roadLine || cityLine || regionLine ? `
                        <div class="address-block">
                            ${roadLine ? `<div class="address-line address-road">📍 ${roadLine}</div>` : ''}
                            ${cityLine ? `<div class="address-line">${cityLine}</div>` : ''}
                            ${regionLine ? `<div class="address-line address-region">${regionLine}</div>` : ''}
                        </div>` : ''}
                        <a href="https://www.openstreetmap.org/?mlat=${geo.lat}&mlon=${geo.lon}#map=18/${geo.lat}/${geo.lon}" 
                           target="_blank" class="osm-link">Apri in OpenStreetMap ↗</a>
                    `;
                }
            } catch (e) {
                console.warn('Coordinate conversion failed:', e);
            }
        }
    }

    function highlightPoint(idx) {
        if (!pointCloud) return;
        const colors = pointCloud.geometry.attributes.color;

        // Flash white briefly
        colors.array[idx * 3] = 1;
        colors.array[idx * 3 + 1] = 1;
        colors.array[idx * 3 + 2] = 1;
        colors.needsUpdate = true;

        // Restore after 300ms
        setTimeout(() => {
            if (pointData) {
                const origColor = pointData.colors[idx];
                colors.array[idx * 3] = origColor[0] / 255;
                colors.array[idx * 3 + 1] = origColor[1] / 255;
                colors.array[idx * 3 + 2] = origColor[2] / 255;
                colors.needsUpdate = true;
            }
        }, 300);
    }

    // ═══════════════════ File Loading ═══════════════════
    async function loadFile(filename) {
        if (currentFile === filename) return;
        currentFile = filename;

        // Update UI
        document.querySelectorAll('.file-item').forEach((el) => {
            el.classList.toggle('active', el.dataset.filename === filename);
        });

        try {
            // Step 1: Initialize — process the file, get metadata
            showLoading(`Elaborazione ${filename}...`);
            const encodedPath = filename.split('/').map(encodeURIComponent).join('/');
            const initRes = await fetch(`/api/pointcloud/${encodedPath}/init?t=${Date.now()}`);
            if (!initRes.ok) throw new Error('Errore elaborazione file');
            const meta = await initRes.json();
            if (meta.error) throw new Error(meta.error);

            const totalPts = meta.displayed_points;
            const numChunks = meta.num_chunks;

            // Remove old point cloud
            if (pointCloud) {
                scene.remove(pointCloud);
                pointCloud.geometry.dispose();
                pointCloud.material.dispose();
                pointCloud = null;
            }

            // Pre-allocate buffers for ALL points
            const posArray = new Float32Array(totalPts * 3);
            const colorArray = new Float32Array(totalPts * 3);

            // Create geometry and material immediately
            const geometry = new THREE.BufferGeometry();
            geometry.setAttribute('position', new THREE.BufferAttribute(posArray, 3));
            geometry.setAttribute('color', new THREE.BufferAttribute(colorArray, 3));

            const material = new THREE.PointsMaterial({
                size: parseFloat(pointSizeSlider.value),
                vertexColors: true,
                sizeAttenuation: true,
                transparent: true,
                opacity: 0.9,
            });

            pointCloud = new THREE.Points(geometry, material);
            scene.add(pointCloud);

            // Store point data for category filtering
            pointData = {
                positions: new Array(totalPts),
                colors: new Array(totalPts),
                categories: new Array(totalPts),
                displayed_points: totalPts,
                category_counts: meta.category_counts,
                center: meta.box_center || [0, 0, 0],
                origin: meta.origin || [0, 0, 0],
                epsg: meta.epsg || null,
            };

            // Step 2: Fetch chunks progressively
            let loadedPts = 0;
            for (let c = 0; c < numChunks; c++) {
                showLoading(`Caricamento chunk ${c + 1}/${numChunks}...`);

                const encodedPath2 = filename.split('/').map(encodeURIComponent).join('/');
                const chunkRes = await fetch(`/api/pointcloud/${encodedPath2}/chunk/${c}`);
                if (!chunkRes.ok) throw new Error(`Errore chunk ${c}`);
                const chunk = await chunkRes.json();
                if (chunk.error) throw new Error(chunk.error);

                const positions = chunk.positions;
                const colors = chunk.colors;
                const chunkCats = chunk.categories;
                const n = positions.length;

                // Fill buffers + store for filtering
                for (let i = 0; i < n; i++) {
                    const idx = loadedPts + i;
                    posArray[idx * 3] = positions[i][0];
                    posArray[idx * 3 + 1] = positions[i][2]; // Z up → Y up
                    posArray[idx * 3 + 2] = -positions[i][1]; // Flip Y to -Z
                    colorArray[idx * 3] = colors[i][0] / 255;
                    colorArray[idx * 3 + 1] = colors[i][1] / 255;
                    colorArray[idx * 3 + 2] = colors[i][2] / 255;

                    pointData.positions[idx] = positions[i];
                    pointData.colors[idx] = colors[i];
                    pointData.categories[idx] = chunkCats ? chunkCats[i] : 'suolo';
                }

                loadedPts += n;

                // Update geometry to show new points
                geometry.attributes.position.needsUpdate = true;
                geometry.attributes.color.needsUpdate = true;
                geometry.setDrawRange(0, loadedPts);

                // Fit camera on first chunk
                if (c === 0) {
                    geometry.computeBoundingSphere();
                    const sphere = geometry.boundingSphere;
                    const dist = sphere.radius * 2.5;
                    camera.position.set(
                        sphere.center.x + dist * 0.5,
                        sphere.center.y + dist * 0.6,
                        sphere.center.z + dist * 0.5
                    );
                    controls.target.copy(sphere.center);
                    controls.update();

                    // Update grid
                    scene.children.forEach((child) => {
                        if (child instanceof THREE.GridHelper) scene.remove(child);
                    });
                    const gridSize = sphere.radius * 4;
                    const newGrid = new THREE.GridHelper(gridSize, 50, 0x21262d, 0x161b22);
                    newGrid.position.set(sphere.center.x, sphere.center.y - sphere.radius, sphere.center.z);
                    scene.add(newGrid);

                    raycaster.params.Points.threshold = sphere.radius * 0.005;
                }
            }

            // Final: compute bounding sphere for all points
            geometry.computeBoundingSphere();

            // Update stats
            updateStats(meta);
            updateCategoryCounts(meta);
            emptyState.classList.add('hidden');
            hideLoading();

        } catch (err) {
            console.error(err);
            hideLoading();
            alert('Errore: ' + err.message);
        }
    }

    function showLoading(text) {
        loadingText.textContent = text || 'Caricamento...';
        loadingOverlay.classList.remove('hidden');
    }

    function hideLoading() {
        loadingOverlay.classList.add('hidden');
    }

    // ═══════════════════ File List ═══════════════════
    function loadFileList() {
        fetch('/api/files')
            .then((res) => res.json())
            .then((data) => {
                const fileListEl = document.getElementById('file-list');
                if (data.files.length === 0) {
                    fileListEl.innerHTML = '<div class="placeholder">Nessun file trovato</div>';
                    return;
                }

                // Raggruppa per cartella
                const groups = {};
                data.files.forEach((f) => {
                    const key = f.folder || '';
                    if (!groups[key]) groups[key] = [];
                    groups[key].push(f);
                });

                let html = '';
                // Prima i file root (cartella '')
                if (groups['']) {
                    html += groups[''].map((f) => `
                        <div class="file-item" data-filename="${f.path}" onclick="window.__loadFile('${f.path}')">
                            <span class="file-name" title="${f.name}">${f.name}</span>
                            <span class="file-size">${f.size_mb} MB</span>
                        </div>`).join('');
                }
                // Poi le sottocartelle
                Object.keys(groups).filter(k => k !== '').sort().forEach((folder) => {
                    const folderId = 'folder-' + folder.replace(/[^a-z0-9]/gi, '_');
                    html += `
                        <div class="folder-header" onclick="toggleFolder('${folderId}')">
                            <svg class="folder-arrow" id="${folderId}-arrow" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="6 9 12 15 18 9"/></svg>
                            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 19a2 2 0 01-2 2H4a2 2 0 01-2-2V5a2 2 0 012-2h5l2 3h9a2 2 0 012 2z"/></svg>
                            <span>${folder}</span>
                        </div>
                        <div class="folder-files" id="${folderId}">
                            ${groups[folder].map((f) => `
                            <div class="file-item" data-filename="${f.path}" onclick="window.__loadFile('${f.path}')">
                                <span class="file-name" title="${f.name}">${f.name}</span>
                                <span class="file-size">${f.size_mb} MB</span>
                            </div>`).join('')}
                        </div>`;
                });

                fileListEl.innerHTML = html;
            })
            .catch((err) => {
                console.error('Error loading file list:', err);
            });
    }

    window.toggleFolder = function(folderId) {
        const el = document.getElementById(folderId);
        const arrow = document.getElementById(folderId + '-arrow');
        const open = !el.classList.contains('collapsed');
        el.classList.toggle('collapsed', open);
        if (arrow) arrow.style.transform = open ? 'rotate(-90deg)' : '';
    };

    // Expose for inline onclick
    window.__loadFile = loadFile;

    // ═══════════════════ Upload ═══════════════════
    function initUpload() {
        const uploadZone = document.getElementById('upload-zone');
        const fileInput = document.getElementById('file-input');

        uploadZone.addEventListener('click', () => fileInput.click());

        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.style.borderColor = 'var(--accent)';
        });

        uploadZone.addEventListener('dragleave', () => {
            uploadZone.style.borderColor = '';
        });

        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.style.borderColor = '';
            if (e.dataTransfer.files.length > 0) {
                uploadFile(e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                uploadFile(fileInput.files[0]);
            }
        });
    }

    function uploadFile(file) {
        const formData = new FormData();
        formData.append('file', file);

        showLoading(`Upload di ${file.name}...`);

        fetch('/api/upload', {
            method: 'POST',
            body: formData,
        })
            .then((res) => res.json())
            .then((data) => {
                if (data.error) throw new Error(data.error);
                hideLoading();
                loadFileList();
                // Auto-load the uploaded file
                setTimeout(() => loadFile(file.name), 500);
            })
            .catch((err) => {
                hideLoading();
                alert('Errore upload: ' + err.message);
            });
    }

    // ═══════════════════ Category Toggles ═══════════════════
    function initCategoryToggles() {
        document.querySelectorAll('.category-toggle input[type="checkbox"]').forEach((cb) => {
            cb.addEventListener('change', function () {
                const cat = this.dataset.cat;
                categoryVisibility[cat] = this.checked;
                applyVisibilityFilter();
            });
        });
    }

    // ═══════════════════ Point Size ═══════════════════
    function initPointSizeControl() {
        pointSizeSlider.addEventListener('input', function () {
            if (pointCloud) {
                pointCloud.material.size = parseFloat(this.value);
            }
        });
    }

    // ═══════════════════ Bootstrap ═══════════════════
    function init() {
        initScene();
        loadFileList();
        initUpload();
        initCategoryToggles();
        initPointSizeControl();
    }

    // Start
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
