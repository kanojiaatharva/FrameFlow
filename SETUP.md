# FrameFlow — Setup Guide for New Contributors

> **What is this project?**
> FrameFlow is an AI system that fills in "missing" frames between consecutive weather satellite images.
> India's INSAT satellites capture one image every 30 minutes. FrameFlow uses a neural network to
> synthesize the frame that *would have existed* at 15-minute (or 7.5-minute) intervals — without
> any new satellite. It then shows the real vs. AI-generated frames side-by-side in an interactive
> web dashboard.
>
> This is our submission for **ISRO BAH 2026, Problem Statement 12**.

---

## Table of Contents

1. [What you need before you start](#1-what-you-need-before-you-start)
2. [Step 1 — Clone the repo](#step-1--clone-the-repo)
3. [Step 2 — Python environment](#step-2--python-environment)
4. [Step 3 — Install Python dependencies](#step-3--install-python-dependencies)
5. [Step 4 — Run the end-to-end demo](#step-4--run-the-end-to-end-demo)
6. [Step 5 — Launch the web dashboard](#step-5--launch-the-web-dashboard)
7. [Run the test suite](#run-the-test-suite)
8. [Common errors and fixes](#common-errors-and-fixes)
9. [What the demo actually does](#what-the-demo-actually-does)
10. [Next steps — real satellite data](#next-steps--real-satellite-data)

---

## 1. What you need before you start

Install these first if you don't have them.

| Tool | Minimum version | How to check |
|---|---|---|
| **Python** | 3.10 or newer | `python --version` |
| **pip** | comes with Python | `pip --version` |
| **Node.js** | 18 or newer | `node --version` |
| **npm** | comes with Node | `npm --version` |
| **Git** | any recent | `git --version` |

> **Windows users:** All commands below are for **PowerShell**.
> **Mac/Linux users:** Swap `.venv\Scripts\Activate.ps1` with `source .venv/bin/activate`.
>
> **You do NOT need a GPU.** The demo runs fully on CPU in about 30 seconds.

---

## Step 1 — Clone the repo

```powershell
git clone <paste-the-repo-url-here>
cd bah2026-ps12-main
```

---

## Step 2 — Python environment

A virtual environment keeps project packages separate from the rest of your machine.

```powershell
# Create the environment
python -m venv .venv

# Activate it (run this every time you open a new terminal for this project)
.venv\Scripts\Activate.ps1
```

You should now see `(.venv)` at the start of your prompt.

> **If PowerShell blocks the activation script** with an "execution policy" error, run this
> once (as Administrator) then retry:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

## Step 3 — Install Python dependencies

```powershell
pip install -e ".[core,ml,geo,viz,serve,dev]"
```

This downloads and installs everything — PyTorch, data science libraries, geospatial tools,
web server, developer tools. Takes 2-5 minutes on first run (~500 MB download).

Then install **OpenCV** separately (needed for the optical-flow baseline comparison):

```powershell
pip install opencv-python-headless
```

---

## Step 4 — Run the end-to-end demo

```powershell
$env:PYTHONIOENCODING="utf-8"
$env:OMP_NUM_THREADS=2
$env:MKL_NUM_THREADS=2
python scripts/demo.py
```

> **Why those env variables?**
> - `PYTHONIOENCODING=utf-8` — Windows terminals default to cp1252 encoding which cannot
>   display arrow characters in the output. This forces UTF-8.
> - `OMP_NUM_THREADS=2` / `MKL_NUM_THREADS=2` — prevents the training step from
>   overloading all your CPU cores.

The demo takes about **30-60 seconds**. You will see 7 stages:

```
[1/7] Generate synthetic satellite data  -->  out\cubes\synthetic.zarr
[2/7] Build training dataset             -->  7 frame triplets
[3/7] Train IFNet neural network (CPU)  -->  out\checkpoints\demo_ifnet.pt
[4/7] Interpolate missing frames         -->  9 .nc files
[5/7] Validate (metrics table printed)
[6/7] Cross-validation suite
[7/7] Build web artifacts                -->  out\artifacts\demo-0001\
```

When finished you will see a table like this:

```
method            psnr    ssim   bt_rmse_k
------------------------------------------
trained_ifnet    26.47   0.929      6.74    <-- AI model (best)
linear           26.19   0.889      6.97    <-- simple average
tvl1             25.53   0.889      7.50    <-- classical optical flow
```

The AI model beats both classical baselines. `bt_rmse_k` is the error in Kelvin -- lower is better.

> **Note:** These are integration/sanity numbers on tiny synthetic data. Real-world performance
> (target: < 1 K error) needs GPU training on actual multi-day satellite data.

---

## Step 5 — Launch the web dashboard

**5a. Copy the demo output into the web app:**
```powershell
python scripts/embed_demo_scene.py
```

**5b. Install Node dependencies (first time only):**
```powershell
cd web
npm install
```

**5c. Start the dev server:**
```powershell
npm run dev
```

Open **http://localhost:5173** in your browser.

You will see a dark mission-control dashboard with:
- **Left pane** — real observed satellite frame
- **Right pane** — AI-interpolated frame
- **Timeline scrubber** — drag to step through time
- **Metrics strip** — PSNR / SSIM / BT-RMSE for the current frame
- **Layer toggles** — enable optical-flow arrows or error heatmap

Press `Ctrl+C` in the terminal to stop the server.

---

## Run the test suite

```powershell
$env:OMP_NUM_THREADS=2
$env:MKL_NUM_THREADS=2
python -m pytest
```

Expected: **173 passed, 1 skipped** in ~30-60 seconds. All tests are offline (no internet needed).

---

## Common errors and fixes

### ERROR: Invalid requirement: '---'
You copy-pasted the command together with the explanation text after the dash.
**Fix:** Copy only the command itself, stop before any `--` or text that follows.

---

### UnicodeEncodeError: 'charmap' codec can't encode character
Your terminal is using Windows cp1252 encoding.
**Fix:** Run this before the demo command:
```powershell
$env:PYTHONIOENCODING="utf-8"
```

---

### ModuleNotFoundError: No module named 'cv2'
OpenCV is not installed.
**Fix:**
```powershell
pip install opencv-python-headless
```

---

### PowerShell says "cannot be loaded because running scripts is disabled"
Windows execution policy is blocking the venv activation script.
**Fix (run once as Administrator):**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

### pip install fails on rasterio or pyresample with a compiler error
These packages have compiled C extensions.
**Fix options (try in order):**
1. Upgrade pip first: `pip install --upgrade pip` and retry.
2. Install via conda: `conda install -c conda-forge pyresample rasterio rioxarray`
   then `pip install -e ".[core,ml,viz,serve,dev]"` (skip `geo`).
3. Install Visual Studio Build Tools (C++ workload) from microsoft.com and retry.

---

### The web dashboard shows "Loading..." forever
The demo scene was not embedded into the web folder.
**Fix:** Run `python scripts/embed_demo_scene.py` before `npm run dev`.

---

### npm run dev fails with 'vite' is not recognized
Node modules are not installed.
**Fix:** Run `npm install` inside the `web/` folder first.

---

## What the demo actually does

The demo uses **completely synthetic (fake) satellite data** — no internet, no account, no real
satellite needed. It generates mathematically realistic cloud blobs that move and grow over time,
producing values in Kelvin just like a real thermal-IR satellite image.

Data flows like this:

```
Synthetic moving cloud blobs (Kelvin values, like a real satellite)
    |
    v
Zarr cube  (time x latitude x longitude data store on disk)
    |
    v
TripletDataset  (groups frames as: Frame-A, True-Middle, Frame-B)
    |
    v
IFNet model  (learns to predict the middle frame from A and B)
    |
    v
Interpolate  (fills in 4 new frames between 5 real ones)
    |
    v
Validate  (compares AI predictions vs the withheld true frames)
    |
    v
Precompute  (renders images, builds map tiles, encodes video, writes manifest.json)
    |
    v
Web dashboard  (loads manifest.json, shows everything as a static site)
```

---

## Next steps — real satellite data

### GOES-19 (free, no account needed)

NOAA publishes GOES-19 data openly on AWS S3. No sign-up required.

```python
from frameflow.data.access import GOESSource

src = GOESSource(satellite="GOES-19", product="ABI-L2-CMIPF")
files = src.list_files("2025-06-20T00:00", "2025-06-20T02:00")
frame = src.read_frame(files[0])   # xarray DataArray in Kelvin
```

Requires internet access. The `s3fs` package is already installed.

### INSAT-3DS/3DR (requires free ISRO MOSDAC account)

1. Register at https://mosdac.gov.in (free)
2. Set credentials as environment variables:
   ```powershell
   $env:MOSDAC_USERNAME = "your_username"
   $env:MOSDAC_PASSWORD = "your_password"
   ```
3. Use the INSATSource driver in `frameflow/data/access/insat.py`

---

## Project structure (quick reference)

```
bah2026-ps12-main/
|-- frameflow/          <-- Python package (all AI and data code)
|   |-- data/           <-- satellite readers, preprocessing, Zarr cube builder
|   |-- models/         <-- IFNet neural network + classical baselines
|   |-- train/          <-- training loop and loss functions
|   |-- infer/          <-- run the model, write .nc output files
|   |-- validate/       <-- PSNR/SSIM/BT-RMSE + 40-method cross-validation
|   |-- viz/            <-- render images, map tiles, video encoding
|   |-- serve/          <-- FastAPI server (optional, for on-demand inference)
|   |-- synthetic.py    <-- generates fake satellite data for demo/tests
|   `-- precompute.py   <-- builds all web artifacts from a cube
|-- scripts/
|   |-- demo.py              <-- the main end-to-end demo
|   `-- embed_demo_scene.py  <-- copies demo output into the web app
|-- web/                <-- React + TypeScript dashboard
|-- configs/            <-- YAML configuration files
|-- tests/              <-- 173 automated tests
|-- research/           <-- six research reports (design rationale, citations)
|-- README.md           <-- technical reference (for developers)
|-- SETUP.md            <-- this file (for new contributors)
|-- RESULTS.md          <-- auto-generated by demo (your metrics table)
|-- MODEL_CARD.md       <-- model details and limitations
`-- pyproject.toml      <-- Python package definition and dependencies
```

---

*Built for ISRO BAH 2026 PS-12. MIT License.*
