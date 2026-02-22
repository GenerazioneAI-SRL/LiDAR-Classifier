# 🔎 LiDAR Viewer

**Visualizzatore 3D interattivo di nuvole di punti LiDAR con classificazione automatica del territorio.**

Carica file `.laz/.las`, classifica automaticamente il terreno (suolo, strade, edifici, vegetazione, acqua) e visualizza il risultato in un viewer 3D interattivo nel browser — con geolocalizzazione e mini-mappa OpenStreetMap.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-lightgrey?logo=flask)
![Three.js](https://img.shields.io/badge/Three.js-r128-black?logo=three.js)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Funzionalità

| Feature | Descrizione |
|---|---|
| **Classificazione automatica** | Classificazione euristica multi-criterio del territorio basata su HAG, intensità, return number e analisi morfologica |
| **Viewer 3D** | Visualizzazione interattiva con Three.js: rotazione, zoom, pan, selezione punti |
| **Categorie** | Suolo, Strada, Edificio, Vegetazione (bassa/media/alta), Acqua, Rumore |
| **Bridge detection** | Rilevamento automatico di ponti e viadotti tramite analisi dei void sotto superfici elevate |
| **Geolocalizzazione** | Conversione automatica coordinate UTM → WGS84 (lat/lon) con rilevamento EPSG dal file |
| **Reverse geocoding** | Indirizzo, città, provincia e regione via Nominatim OpenStreetMap |
| **Mini-mappa** | Mappa interattiva Leaflet con marker per ogni punto selezionato |
| **Caricamento progressivo** | Streaming a chunk da 1M punti per gestire nuvole di 15M+ punti |
| **Filtri categorie** | Toggle visibilità per categoria con aggiornamento in tempo reale |

---

## 🏗️ Architettura

```
lidar/
├── app.py              # Server Flask — API REST + serving
├── classifier.py       # Pipeline di classificazione LiDAR
├── requirements.txt    # Dipendenze Python
├── static/
│   ├── app.js          # Viewer Three.js + UI logic
│   └── style.css       # Dark theme con glassmorphism
├── templates/
│   └── index.html      # Layout principale
└── file_lidar/         # Directory file .laz/.las
```

### Pipeline di Classificazione

```mermaid
flowchart TD
    A[Caricamento LAZ] --> B[DTM da punti ground ASPRS]
    B --> C[Calcolo HAG]
    C --> D[Classificazione Ground: suolo / strada]
    D --> E[Rilevamento Acqua: void analysis]
    E --> F[Classificazione Non-Ground]
    F --> F1[Vegetazione: multi-return]
    F --> F2[Edifici: single-return + flat + elevated]
    F2 --> G[Post-processing: blob analysis]
    G --> H[Bridge Detection: void + deck]
    H --> I[Output classificato]
```

**Criteri principali:**

| Classe | Logica |
|---|---|
| **Suolo** | Ground ASPRS, HAG < 0.5m |
| **Strada** | Ground + bassa varianza Z + alta intensità |
| **Vegetazione** | Multi-return, suddivisa per HAG (bassa < 2m, media 2-5m, alta > 5m) |
| **Edificio** | Single-return + elevato + tetto piatto + basso rapporto multi-return |
| **Acqua** | Void nel ground senza punti, regioni contigue ≥ 3m |
| **Ponte** | Superficie single-return elevata adiacente a void naturale (fiume/burrone) |

---

## 🚀 Installazione

### Prerequisiti

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) — gestore pacchetti e ambienti virtuali ultra-veloce

### Setup

```bash
# Clona il repository
git clone <repository-url>
cd lidar

# Installa uv (se non già installato)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Crea l'ambiente e installa le dipendenze
uv venv
uv pip install -r requirements.txt
```

### Avvio

```bash
uv run python app.py
```

Il server si avvia su **http://localhost:8080**.

---

## 📖 Utilizzo

1. **Carica un file** — Trascina un file `.laz` o `.las` nella zona upload, oppure posizionalo in `file_lidar/`
2. **Seleziona il file** — Clicca sul nome nella sidebar
3. **Esplora in 3D** — Usa mouse per ruotare, zoom e pan
4. **Clicca su un punto** — Visualizza:
   - Categoria di classificazione
   - Coordinate UTM (X, Y, Z)
   - Coordinate geografiche (Lat, Lon)
   - Indirizzo e località (reverse geocoding)
   - Mini-mappa OpenStreetMap
5. **Filtra categorie** — Toggle checkbox per nascondere/mostrare classi

### Controlli 3D

| Azione | Controllo |
|---|---|
| Ruota | Click sinistro + trascina |
| Zoom | Rotella mouse |
| Sposta | Click destro + trascina |
| Info punto | Click su un punto |

---

## 🔧 API REST

| Endpoint | Metodo | Descrizione |
|---|---|---|
| `/api/files` | GET | Lista file disponibili |
| `/api/upload` | POST | Upload file LAZ/LAS |
| `/api/pointcloud/<file>/init` | GET | Processa file e ritorna metadati |
| `/api/pointcloud/<file>/chunk/<id>` | GET | Chunk di punti (streaming) |
| `/api/convert?x=&y=&epsg=` | GET | Conversione coordinate + geocoding |
| `/api/categories` | GET | Definizioni categorie |

---

## 🛠️ Stack Tecnologico

| Layer | Tecnologia |
|---|---|
| **Backend** | Python, Flask |
| **Classificazione** | NumPy, SciPy (morphological ops) |
| **Point Cloud I/O** | laspy (LAS/LAZ con lazrs) |
| **Coordinate** | pyproj (EPSG → WGS84) |
| **Geocoding** | Nominatim OSM API |
| **Viewer 3D** | Three.js r128 |
| **Mappa** | Leaflet + OpenStreetMap tiles |
| **UI** | Vanilla JS, CSS (dark theme) |

---

## 📋 Formati Supportati

- **Input**: `.las` (LAS 1.0–1.4), `.laz` (LAZ compressed)
- **CRS**: Qualsiasi sistema proiettato con GeoKey VLR (testato con EPSG:7794 RDN2008/UTM 33N)
- **Dimensione**: Testato fino a 16M+ punti

---

## 📄 Licenza

MIT License — vedi [LICENSE](LICENSE) per i dettagli.
