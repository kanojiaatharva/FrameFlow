# FrameFlow — Complete Beginner-Friendly Breakdown

---

## 1. What This Project Actually Does

### The Problem in Plain English

India's weather satellites (the INSAT family) take one photo of the sky every **~30 minutes**. That sounds frequent, but weather is fast. A cyclone eyewall can reorganize, a thunderstorm can explode, or a flash-flood-producing squall line can form and dissipate *within* those 30 minutes. Meteorologists are effectively watching a flipbook that's missing most of its pages.

Buying or launching more satellites is extremely expensive. **FrameFlow's answer: use AI to hallucinate the missing pages.**

### What It Does

FrameFlow is an AI system that:
1. Takes **two real satellite images** taken 30 minutes apart (call them Frame A at 00:00 and Frame B at 00:30).
2. Uses a trained neural network to **synthesize the frame that would have existed at 00:15** — or even at 00:07:30 and 00:22:30 — without actually having a satellite observation for those times.
3. **Validates** those synthetic frames rigorously against real data to make sure they're physically plausible (not just blurry averages).
4. Displays everything in a **mission-control web dashboard** where you can compare real vs. synthesized side by side.

### The Core Approach: "Optical Flow"

> **Jargon buster — Optical Flow:** If you watch two video frames and track where each cloud blob has moved, you can estimate the "motion field" — a vector arrow for every pixel pointing from where it was to where it's going. This is called optical flow. If you know where everything is at t=0 and t=1 and you have the motion field, you can warp the pixels to any intermediate time t=0.5.

Traditional optical flow just does this mechanically and produces blurry, artifact-ridden results when clouds grow, rotate, or merge (non-linear motion). FrameFlow's AI approach — specifically a model called **IFNet (Intermediate Flow Network)**, a variant of **RIFE** (Real-time Intermediate Flow Estimation) — is smarter: it directly *learns* what the intermediate frame should look like, given thousands of real examples of clouds moving.

### The Key Idea: Train on Dense Data, Deploy on Sparse

- **GOES-19** (US satellite over Americas) captures a full-disk image every **10 minutes** — very dense. NOAA makes these files publicly available for free on AWS cloud storage.
- **Himawari-9** (Japanese satellite over Asia-Pacific) also provides 10-minute cadence.
- The AI learns the physics of cloud motion from these dense feeds.
- Then it's deployed on **INSAT-3DS/3DR** (Indian satellite, 30-minute cadence) to fill in the gaps.

> **Jargon buster — Brightness Temperature (BT):** Weather satellites don't take color photos. They measure infrared (heat) radiation. Each pixel's value is expressed as a "brightness temperature" in Kelvin (K) — roughly 200 K for the tops of tall cold storm clouds, ~300 K for warm clear sky. This is the single-channel "image" the model works with.

> **Jargon buster — Geostationary Satellite:** A satellite in a fixed position above the equator that always looks at the same part of Earth. Since it's stationary, it can image the same region repeatedly — that's what allows a "time series" of frames.

---

## 2. Architecture Breakdown

The project is called a **monorepo** — one repository containing everything: the Python AI pipeline AND the web dashboard, all in one place.

```
raw satellite .nc/.h5 files
  └─► preprocess (convert to Kelvin, regrid to common grid)
       └─► Zarr cube (time×lat×lon data store)
            └─► TripletDataset (training data: [frameA, frameMiddle, frameB])
                 └─► IFNet model (learns to predict frameMiddle)
                      └─► trained checkpoint
                           └─► interpolate (run the model on new frame pairs → .nc output files)
                                └─► validate (compare predicted vs real: PSNR, SSIM, etc.)
                                     └─► precompute (make web-ready tiles, videos, metadata)
                                          └─► web dashboard (React app, MapLibre map)
```

Now let's walk through each directory:

---

### `frameflow/` — The Python Core Package

This is the heart of the project. It's installed as a Python package called `frameflow`.

#### `frameflow/constants.py`
The **single source of truth** for every number used in the project. Satellite band specs (what wavelength each satellite measures), the valid Kelvin range for metrics (180–320 K), S3 bucket paths, tile settings. Think of it as a shared dictionary that every other module looks up.

#### `frameflow/contracts.py`
Defines the **data schemas** — the exact shape and format every piece of data must have as it flows between modules. For example:
- `GridSpec`: defines what a spatial grid looks like (bounding box, pixel count, resolution)
- `CubeSchema`: defines the 3D data cube format `(time, y, x)` with brightness temperature as `float32` Kelvin
- `Sample`: the training data triplet `(I0, It, I1)` — two observed frames and the true intermediate
- `ManifestSchema`: what `manifest.json` (the web dashboard's index) must contain

This file exists so that if the data team changes something, the model team immediately sees a contract error instead of a silent data corruption.

#### `frameflow/synthetic.py`
A **fully self-contained fake satellite data generator** — no real satellite needed. It creates mathematically plausible moving cloud blobs using rotating, growing 2D Gaussian shapes that follow curved (non-linear) trajectories. This is used for:
- Running the demo without any satellite credentials
- Running the full test suite offline
- Proving the pipeline works end-to-end

The blobs intentionally move **non-linearly** (they accelerate, curve, and change shape) so the interpolation task is genuinely challenging — not just a simple average.

#### `frameflow/config.py`
Typed configuration classes for each pipeline stage (Data, Model, Train, Infer, Validate, Serve). Backed by **Hydra** (a configuration management library), so you can override settings from the command line like `train.epochs=50`.

#### `frameflow/cli.py`
A **command-line interface** (CLI) using the `typer` library. Exposes commands:
- `frameflow synth` — generate synthetic data
- `frameflow train` — train the model
- `frameflow interpolate` — run inference on a frame pair
- `frameflow validate` — compute metrics
- `frameflow precompute` — build web artifacts
- `frameflow serve` — start the API server
- `frameflow demo` — run everything in sequence

---

#### `frameflow/data/` — Data Engineering (4 sub-layers)

**`data/access/`** — Drivers that know how to talk to each satellite's data source:
- `goes.py` — Reads GOES-19/18 data from anonymous AWS S3 buckets. No credentials needed! Uses `s3fs`/`fsspec` to read `.nc` files directly from the cloud without downloading them.
- `himawari.py` — Similar, reads Himawari-9 AHI Band 13 from AWS.
- `gk2a.py` — GK-2A (South Korean satellite), also on AWS.
- `insat.py` — **Requires credentials.** INSAT data is behind ISRO's MOSDAC portal (needs username/password) or EUMETSAT. HDF5 `.h5` format.
- `base.py` — Shared base class for all sources; defines `OfflineError` (raised when S3/network is unavailable).

**`data/ingest/`** — Takes raw per-frame files and assembles them into the **Zarr cube**:
- `cube.py` — Reads `.nc`/`.h5` files one by one, converts each to Kelvin, regrids to a common lat/lon grid, and stacks them into a 3D `(time, y, x)` Zarr v3 data store with efficient chunking.
- `virtual.py` — Uses **kerchunk/VirtualiZarr** to create "virtual" references to cloud files — instead of downloading terabytes of data, it creates a small index file that maps array positions to byte ranges in the remote files.

  > **Jargon buster — Zarr:** A format for storing large N-dimensional arrays (like NumPy arrays) on disk or in cloud storage. Unlike a flat binary file, it divides the array into "chunks" so you can efficiently read just the time slice or region you need. Think of it like a compressed folder of small blocks.

**`data/preprocess/`** — Transforms raw data into model-ready form:
- `radiance.py` — Converts **spectral radiance** (the raw signal the detector measures) to **brightness temperature** in Kelvin using the Planck function (the physics equation that relates radiation intensity to temperature).
- `regrid.py` — Re-samples all satellite images onto the same common lat/lon grid using **pyresample** with a cached KD-tree (a spatial index structure for fast nearest-neighbor lookups). This is essential because GOES uses a geostationary projection, not a simple latitude/longitude grid.
- `normalize.py` — Scales Kelvin values into the [0, 1] range the neural network expects (`180 K → 0.0`, `330 K → 1.0`).
- `patches.py` — Cuts large satellite images into small overlapping patches (e.g., 128×128 pixels) for training.

**`data/datasets/`** — PyTorch `Dataset` classes:
- `triplet.py` — The main `TripletDataset`. For every triplet of consecutive frames `(frame[i], frame[i+1], frame[i+2])`, it returns a `Sample`: `I0 = frame[i]`, `I1 = frame[i+2]`, `It = frame[i+1]` (the middle frame as ground truth). The model learns to predict `It` from `I0` and `I1`.
- `webdataset.py` — Alternative streaming version using `webdataset` format (tar shards) for large-scale cloud training.

---

#### `frameflow/models/` — The Neural Networks

- `ifnet.py` — **The primary model.** IFNet (RIFE/Practical-RIFE style). A stack of convolutional "IFBlocks", each predicting a flow update at progressively finer resolution (coarse-to-fine). The network estimates **bidirectional intermediate flows** (`F_{t→0}` and `F_{t→1}`) — arrows from the unknown middle frame back toward each input frame. Then it uses these flows to **warp** both inputs toward time `t` and fuses them with a learned blend mask. Crucially, `t` is an *input to the network*, so one trained model handles 30→15 min (t=0.5), 30→10 min (t=0.33), etc.
- `warp.py` — Differentiable **backward warping**: given an image and a flow field, sample the image at displaced positions using bilinear interpolation.
- `baselines.py` — Classical non-AI comparators: **linear blend** (just average the two frames), **Farnebäck optical flow** (classical CV method), **TV-L1 flow** (another classical method). These are the "old-school" approach FrameFlow is meant to beat.
- `flow.py` — Utilities for visualizing optical flow (color wheel diagrams, vector overlays).
- `registry.py` — A `VFIModel` protocol (interface) and `get_model()` factory. Any model can be registered by name.
- `pretrained.py` — Checkpoint loading + "single-channel adaptation": since RIFE was originally designed for RGB video (3 channels), this adapts the first convolution layer to work with 1-channel brightness temperature.

---

#### `frameflow/train/` — Model Training

- `module.py` — `VFIModule`, a **PyTorch Lightning** wrapper. Lightning handles the training loop boilerplate (GPU management, logging, checkpointing). This module defines the `training_step` (forward pass + loss + log) and `validation_step` (compute PSNR/SSIM on held-out frames).
- `losses.py` — The **combined training loss**: Charbonnier loss (like L1 but smoother near zero), census loss (structural comparison using local binary patterns), MS-SSIM (perceptual quality), and gradient loss (sharpness). Using multiple complementary losses trains sharper, physically plausible frames.
- `datamodule.py` — A Lightning `DataModule` that wraps the `TripletDataset` and handles train/val splitting.
- `trainer.py` — Helper that creates and configures a Lightning `Trainer` (epochs, callbacks, logging to TensorBoard).
- `cli.py` — Sub-commands for the training CLI.

---

#### `frameflow/infer/` — Running the Trained Model

- `interpolate.py` — Core inference functions:
  - `interpolate_pair()`: takes two frames (I0, I1) + a time fraction `t`, normalizes them, runs the model, denormalizes back to Kelvin, and restores NaN (off-disk "space") pixels.
  - `interpolate_recursive()`: given a sequence of frames at 30-min intervals, recursively inserts midpoints to produce 15-min, then 7.5-min cadence — doubling or quadrupling the frame rate.
- `netcdf_io.py` — Writes the interpolated frames as **CF-compliant NetCDF** `.nc` files (the standard for climate/weather data), with all required metadata attributes.
- `export.py` — Exports the model to **ONNX** format (an open standard for neural network models) so it can be deployed on **TensorRT** (NVIDIA's inference engine) for fast GPU serving.
- `batch.py` — Batch inference over many frame pairs.

---

#### `frameflow/validate/` — Proof That It Works

> **Jargon buster — PSNR:** Peak Signal-to-Noise Ratio. A standard image quality metric in dB. Higher is better. ~30 dB is "good quality", ~40 dB is "excellent". Computed from the mean squared error between predicted and real pixels.
> 
> **Jargon buster — SSIM:** Structural Similarity Index. Measures perceived structural similarity (0 to 1, where 1 = identical). Better than PSNR at capturing how humans perceive image quality.
> 
> **Jargon buster — FSIM:** Feature Similarity Index. Another perceptual metric using gradient and phase information.
> 
> **Jargon buster — BT-RMSE (K):** Brightness Temperature Root Mean Squared Error in Kelvin. The physically meaningful version of the error — "on average, the predicted temperature is off by X Kelvin."

- `metrics.py` — Computes PSNR, SSIM, MS-SSIM, FSIM, GMSD, MSE, RMSE, MAE, BT-RMSE, BT-bias — all against a **fixed Kelvin range** (180–320 K), never per-image normalization. The reason this matters: if you normalize each image to its own min/max before computing SSIM, a frame with a uniform warm bias would score perfectly (because after normalization it looks "identical" in structure). Using a fixed physical range means a 10 K bias actually shows up in the metric.

- `crossval.py` — The **40-method cross-validation framework** (M1–M40). This is the project's rigorous validation strategy:
  - **M1–M8:** Leave-the-middle-out on dense GOES-19 (all work on synthetic too)
  - **M9–M12:** Cross-satellite verification (need real multi-satellite data — skipped in demo)
  - **M13–M16:** Polar-orbiter independent truth (MODIS/VIIRS overpasses — skipped in demo)
  - **M17–M20:** Triple collocation (3 satellites simultaneously — skipped)
  - **M21–M28:** Stratified breakdowns (by cloud type, motion speed, season)
  - **M29–M32:** Ablation studies (what if we remove model components?)
  - **M33–M36:** Statistical tests (Wilcoxon signed-rank test, bootstrap confidence intervals)
  - **M37–M40:** Dual-implementation metric agreement, radially-averaged power spectral density
  
  18 of 40 run on synthetic data alone; the rest require real satellite data.

- `report.py` — Generates the metrics table written to `RESULTS.md`.

---

#### `frameflow/viz/` and `frameflow/serve/` — Output and Delivery

**`viz/`:**
- `render.py` — Converts float32 Kelvin arrays to WebP images using a thermal colormap (cold=blue/purple, warm=orange/red — the standard satellite IR color convention).
- `tiles.py` — Builds **XYZ tile pyramids** — the standard format for map tiles. For each zoom level (z) and grid position (x, y), writes a small 256×256 WebP image. The web dashboard loads only the tiles visible on screen.
- `colormap.py` — Defines the perceptual colormap tuned for thermal IR (borrowed from scientific visualization best practices).
- `video.py` — Encodes **all-intra MP4 videos** (every frame is a keyframe, so random seek is instant — crucial for the timeline scrubber).
- `flow_overlay.py` — Renders optical flow as color arrows overlaid on the map.
- `manifest.py` — Assembles `manifest.json` — the index file the web dashboard reads to know about all frames, their timestamps, tile paths, metric values, and video URLs.

**`serve/`:**
- `api.py` — A **FastAPI** web server with three endpoints:
  - `GET /health` → liveness check
  - `GET /manifest/{scene}` → fetch scene metadata
  - `POST /interpolate` → on-demand frame synthesis (for frames not precomputed)
- `cache.py` — Content-addressed cache (same pair of frames + t → same result, served from cache).
- `app.py` — App factory that wires everything together.

---

#### `frameflow/precompute.py` — The "Do It Once" Orchestrator

This is the key to why the web dashboard is fast. It runs the full pipeline **once, offline**:
1. Load the Zarr cube
2. Densify by recursive interpolation (e.g., 30-min → 15-min)
3. Write per-frame `.nc` files
4. Render per-frame WebP images
5. Build per-frame tile pyramids
6. Encode videos
7. Compute per-frame metrics
8. Build flow overlays
9. Assemble and validate `manifest.json`

After this runs, the web app just serves static files — no computation happens at request time. Every read is O(1) (constant time, regardless of how many frames or users).

---

### `configs/` — Configuration Files

Hydra YAML configuration files organized by stage. `config.yaml` is the root that pulls in sub-configs from `data/`, `model/`, `train/`, `infer/`, `validate/`, `serve/` subdirectories. You can override any value from the CLI without editing YAML.

---

### `scripts/` — Top-Level Executables

- `demo.py` — The `make demo` target. Runs the **complete end-to-end pipeline** on synthetic data:
  1. Generate synthetic Zarr cube
  2. Create `TripletDataset`
  3. Train a small IFNet for a few hundred CPU steps
  4. Recursively interpolate (factor=2)
  5. Validate vs. linear-blend and TV-L1 baselines
  6. Run 18/40 cross-validation methods
  7. Precompute web artifacts
  8. Assert the manifest passes schema validation
  Takes ~45 seconds on CPU for a small (64–96 px) grid.

- `embed_demo_scene.py` — Copies the output of `make demo` into `web/public/data/demo-0001/` so the web dashboard loads it by default without needing a running Python server.

---

### `web/` — The React Dashboard

A **Vite + React + TypeScript** single-page application. Key libraries:
- **MapLibre GL JS** — GPU-accelerated interactive map (like Google Maps, but open source)
- **deck.gl** — WebGL data visualization layers on top of MapLibre
- **raster PMTiles** — A single-file format for a whole tile pyramid; the browser reads only the tile it needs via HTTP range requests (no tile server needed)
- **uPlot** — Ultra-fast time series chart (for the per-frame metrics plot)
- **Tailwind CSS** — Utility CSS framework

Key components:
- `ComparePanes.tsx` — The **swipe/side-by-side compare** view: left pane shows real (observed) data, right pane shows the interpolated frame
- `Timeline.tsx` — The horizontal timeline scrubber; clicking/dragging updates the active frame index
- `MapPane.tsx` — A single pane wrapping a MapLibre map with the satellite image as a raster layer
- `MetricStrip.tsx` — The per-frame metric HUD (PSNR, SSIM, BT-RMSE for the current frame)
- `LayerToggles.tsx` — Buttons to toggle optical flow overlay, error heatmap
- `VideoModal.tsx` — Full-screen video playback for observed/interpolated/side-by-side animations

The dashboard reads `web/public/data/demo-0001/manifest.json` on startup, builds its frame list from the `frames[]` array, and swaps the active raster source every time the slider ticks.

---

### `research/` — The Six Research Reports

Deep reading material grounding every design decision with citations and trade-off analysis:
- `01_vfi_models.md` — Why IFNet/RIFE over EMA-VFI, FILM, Super-SloMo, etc.
- `02_satellite_data.md` — 38 catalogued datasets, access recipes, S3 paths
- `03_data_engineering.md` — Zarr v3, kerchunk, regridding, normalization
- `04_web_viz.md` — PMTiles, MapLibre, deck.gl, all-intra video
- `05_validation.md` — The 40-method framework design and justification
- `06_inference_serving.md` — ONNX export, TensorRT, FastAPI, deployment

### `tests/` — 173 Tests, 100% Offline

One test file per module area. Every test runs **without internet access** — mocks for S3, synthetic data for satellite data, tiny random tensors for model tests. Tests cover the contracts (data schemas), all model forward passes, training loop, inference functions, validation metrics, serving endpoints, and web artifact generation.

---

## 3. How to Run It Locally

### Prerequisites

| Requirement | Details |
|---|---|
| **Python** | 3.10 or 3.11 (3.12 may work but untested) |
| **Node.js** | v18+ (for the web dashboard) |
| **make** | For Windows: install via `winget install GnuWin32.Make` or use Git Bash / WSL. Alternatively, run the commands manually (shown below). |
| **OS** | Windows/Linux/macOS all work; real GPU training needs Linux + CUDA |
| **Disk** | ~1–2 GB for dependencies; synthetic data is tiny |

### Step-by-Step

#### Step 1 — Clone the repo
```bash
git clone <repo-url>
cd bah2026-ps12-main
```

#### Step 2 — Create a Python virtual environment
```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Windows (CMD):
.venv\Scripts\activate.bat
# On Mac/Linux:
source .venv/bin/activate
```

#### Step 3 — Install all Python dependencies
This installs the `frameflow` package with **all** optional extras (ML, geospatial, visualization, serving, dev tools):
```bash
pip install -e ".[core,ml,geo,viz,serve,dev]"
```

> ⚠️ **Windows note:** `torch` (PyTorch) may need to be installed from the PyTorch website rather than PyPI for GPU support. For CPU-only (which is fine for the demo), the pip install above works.
>
> ⚠️ **Note on `geo` extra:** `pyresample`, `rioxarray`, and `rasterio` have binary dependencies (GDAL). If installation fails, try: `conda install -c conda-forge pyresample rioxarray rasterio` first, then `pip install -e ".[core,ml,viz,serve,dev]"` (skip `geo`).

Alternatively, using Make (if available):
```bash
make install-all
```

#### Step 4 — Run the end-to-end demo
```bash
# If using Make:
make demo

# If running directly (Windows PowerShell):
$env:OMP_NUM_THREADS=2; $env:MKL_NUM_THREADS=2; python scripts/demo.py
```

This will:
- Generate synthetic satellite data
- Train a small IFNet for a few hundred steps on CPU (~2–5 min)
- Run interpolation, validation, precompute
- Print a results table (similar to what you see in `RESULTS.md`)
- Write artifacts to `out/artifacts/demo-0001/`

#### Step 5 — Embed the demo scene into the web dashboard
```bash
python scripts/embed_demo_scene.py
```
This copies the `out/artifacts/demo-0001/` output into `web/public/data/demo-0001/` so the dashboard can serve it.

#### Step 6 — Launch the web dashboard
```bash
cd web
npm install          # first time only
npm run dev
```
Open your browser at **http://localhost:5173**. You should see the dark mission-control dashboard with the precomputed synthetic scene already loaded.

#### Optional: Run just the tests
```bash
make test
# or directly:
python -m pytest
```
All 173 tests should pass (1 skipped — the ONNX export test, which is skipped if onnx isn't installed) in about 30–60 seconds on CPU.

#### Optional: Generate synthetic data only (no training)
```bash
make synth
# or:
python -m frameflow.synthetic
```
Writes `data/cubes/synthetic.zarr` and `data/demo_nc/*.nc`.

---

## 4. Datasets

### The Four Real Satellites

| Satellite | Operator | Band | Cadence | Format | How to Access |
|---|---|---|---|---|---|
| **GOES-19** | NOAA (USA) | ABI Channel 13 (10.3 µm) | 10 min | NetCDF4 `.nc` | **Free, anonymous, no login.** AWS S3: `s3://noaa-goes19/ABI-L1b-RadF/` or `s3://noaa-goes19/ABI-L2-CMIPF/` |
| **Himawari-9** | JMA (Japan) | AHI Band 13 (10.4 µm) | 10 min | NetCDF4 `.nc` | **Free, anonymous.** AWS S3: `s3://noaa-himawari9/` |
| **GK-2A** | KMA (South Korea) | AMI IR105 (10.5 µm) | 10 min | NetCDF4 `.nc` | **Free, anonymous.** AWS S3: `s3://noaa-gk2a-pds/` |
| **INSAT-3DS/3DR** | ISRO (India) | Imager TIR1 (10.8 µm) | ~30 min | HDF5 `.h5` | **Requires login.** MOSDAC portal (`mosdac.gov.in`) with username/password. Set env vars: `MOSDAC_USERNAME`, `MOSDAC_PASSWORD` |

### How to Fetch Real GOES Data

The GOES access is totally free. No AWS account needed, no credentials. Example Python snippet (already implemented in `frameflow/data/access/goes.py`):

```python
from frameflow.data.access import GOESSource

src = GOESSource(satellite="GOES-19", product="ABI-L2-CMIPF")
files = src.list_files("2025-06-20T00:00", "2025-06-20T06:00")
# files = list of S3 paths like "s3://noaa-goes19/ABI-L2-CMIPF/2025/171/..."

frame = src.read_frame(files[0])  # returns xarray.DataArray of BT in Kelvin
```

The CLI also supports this:
```bash
frameflow ingest --source goes19 --start 2025-06-20T00:00 --end 2025-06-20T06:00 --out data/cubes/goes19.zarr
```

### How to Fetch Real INSAT Data

1. Register at [mosdac.gov.in](https://mosdac.gov.in)
2. Set environment variables:
   ```bash
   export MOSDAC_USERNAME=your_username
   export MOSDAC_PASSWORD=your_password
   ```
3. Use the `INSATSource` driver in `frameflow/data/access/insat.py`, or the CLI:
   ```bash
   frameflow ingest --source insat3ds --start 2025-06-20T00:00 --end 2025-06-21T00:00
   ```

### What the Synthetic Data Path Does Differently

The **synthetic data** (`frameflow/synthetic.py`) generates purely mathematical fake satellite imagery:

- **How:** 5 cold circular cloud blobs (2D Gaussians) are placed on a warm background (~290 K). Each blob follows a **curved, accelerating path** (non-linear — quadratic trajectory + sinusoidal wiggle), grows then shrinks in size, and rotates over time.
- **Why non-linear?** The true mid-frame is NOT a simple average of the two outer frames when motion is non-linear. This is exactly what makes the interpolation task hard and interesting.
- **Physical plausibility:** Values are clamped to the valid Kelvin range [180–320 K]. Corner pixels are set to NaN to simulate the "space" look (off-disk pixels).
- **What it can't test:** Cross-satellite consistency, real cloud dynamics (convection, shear, vorticity), actual sensor noise/calibration effects, the difference in viewing geometry between GOES and INSAT.

So the demo metrics you see (PSNR ~26.4, SSIM ~0.929, BT-RMSE ~6.8 K) are **integration/sanity checks**, not real-world performance claims. They prove the pipeline runs end-to-end and emits real numbers.

---

## 5. Current Status vs. Limitations

### What's Fully Working ✅

| Component | Status |
|---|---|
| Synthetic data generator | Fully implemented, physically plausible |
| Data access drivers (GOES, Himawari, GK-2A, INSAT) | Fully implemented — just need credentials/network |
| Zarr cube builder (regrid, normalize, ingest) | Fully implemented |
| IFNet model (primary VFI backbone) | Fully implemented in PyTorch |
| Classical baselines (linear blend, Farnebäck, TV-L1) | Fully implemented |
| Lightning training module + losses | Fully implemented |
| Inference (interpolate pair / recursive) | Fully implemented |
| NetCDF `.nc` output (CF-compliant) | Fully implemented |
| ONNX export | Implemented (requires `onnx` package) |
| Validation metrics (PSNR/SSIM/MS-SSIM/FSIM/BT-RMSE) | Fully implemented |
| 40-method CrossValSuite | Registry complete; 18/40 execute on synthetic; 22/40 need real multi-satellite data |
| Precompute (tiles, videos, manifest, flow overlays) | Fully implemented |
| FastAPI serving layer | Fully implemented |
| React web dashboard | Fully implemented with precomputed demo scene |
| Test suite | 173 passed / 1 skipped — 100% offline |
| CI pipeline | GitHub Actions (Python + web) |

### What Would Need Real Work for Production Quality ⚠️

| Gap | What's Needed |
|---|---|
| **Real training quality** | GPU training for days/weeks on multi-day GOES-19 data (the demo trains for seconds on synthetic 64-px grids). The production IFNet is ~9.8M parameters; the demo uses a ~0.05M micro-version. |
| **INSAT fine-tuning** | After pretraining on GOES, fine-tune on INSAT TIR1 data. The hooks are in place; you need real INSAT `.h5` files from MOSDAC. |
| **22/40 cross-validation methods** | Require real multi-satellite data (MODIS overpass truth, GK-2A cross-satellite, triple collocation, etc.) |
| **TensorRT deployment** | ONNX export works; TensorRT FP16 packaging for GPU serving is not yet packaged but the code path exists. |
| **Triton dynamic batching** | Designed for but not bundled (would need a Triton Inference Server setup). |
| **PMTiles generation** | Code is present; requires `pmtiles` binary writer. The demo falls back to flat XYZ tile directories. |
| **VirtualiZarr/kerchunk ingestion** | `data/ingest/virtual.py` is implemented but the cloud-scale workflow (building a kerchunk reference store for a full week of GOES data) hasn't been run on real data. |
| **EMA-VFI, IFRNet, FILM comparators** | Referenced in the model registry; architecture stubs exist but full implementations are placeholders vs. the fully-implemented IFNet. |

### The "Honest Scope" Note from the README

> The demo trains a ~0.05M IFNet for a few hundred CPU steps on synthetic data purely to prove the whole pipeline wires together and emits real numbers end-to-end — it is **not** expected to beat the prior-art bar (Vandal & Nemani 2021: sub-K RMSE, SSIM ≥ 0.933). Production quality needs **GPU training on multi-day real satellite sequences.**

---

## 6. Suggested Next Steps (As a New Explorer)

Here's the recommended order to explore and run things:

### 🔵 Phase 1: Understand without running anything (today)
1. Read **`idea.md`** — the original problem statement in plain English (1 page).
2. Read **`README.md`** — the project overview (you just read this breakdown, so you're already here!).
3. Skim **`CONTRACTS.md`** — look at the data schemas. You don't need to understand every field, just get a sense of "there are data contracts between modules."
4. Read **`RESULTS.md`** — two minutes, tells you what the demo actually produces.

### 🟢 Phase 2: Run the demo (first weekend)
1. Set up the Python environment (Steps 1–3 in the "How to Run" section above).
2. Run `make demo` (or the PowerShell equivalent). Watch the printout — it narrates every stage.
3. Look at the `out/` directory it creates. Notice `out/artifacts/demo-0001/manifest.json` — open it in a text editor and see the structure.
4. Run `python scripts/embed_demo_scene.py` to copy into the web app.
5. Run `cd web && npm install && npm run dev` and open the dashboard at http://localhost:5173.

### 🟡 Phase 3: Run the tests and explore the code
1. Run `python -m pytest -v` — watch which tests run. Each test name tells you exactly what it's checking.
2. Open `tests/test_models.py` — it's the best place to see how the IFNet model is used in code.
3. Open `frameflow/synthetic.py` — read it top to bottom. It's self-contained, well-commented, and gives you intuition for what the data looks like.
4. Open `frameflow/models/ifnet.py` — read the top docstring to understand what IFNet does conceptually.

### 🟠 Phase 4: Try real GOES data
1. No account needed! Try:
   ```python
   from frameflow.data.access import GOESSource
   src = GOESSource()
   files = src.list_files("2025-06-20T00:00", "2025-06-20T01:00")
   print(files[:3])
   ```
   (requires `s3fs` and internet access)
2. Read `research/02_satellite_data.md` for full access recipes.
3. Try building a small real Zarr cube with 6 GOES frames and run the demo pipeline on it.

### 🔴 Phase 5: Real training (requires GPU)
1. Read `research/01_vfi_models.md` to understand why IFNet/RIFE was chosen.
2. Build a multi-day GOES cube (a week of 10-min data = 1008 frames).
3. Run full training: `python -m frameflow.cli train configs/config.yaml train.epochs=100` with a GPU.
4. Swap the demo checkpoint with the real one and re-run validation. This is where the BT-RMSE should drop from ~6.8 K toward sub-1 K.
