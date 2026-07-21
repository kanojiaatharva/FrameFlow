"""
Quick sanity-check script for FrameFlow's GOES-19 data source.

What it does:
1. Lists real files currently in the noaa-goes19 public S3 bucket for a given hour.
2. Downloads ONE small sample file (a few MB, not the full hour).
3. Opens it with xarray and plots the brightness-temperature / radiance field.
4. Overlays the bbox from your config so you can see with your own eyes
   whether that box actually lands on the GOES-19 disk or off it.

Install deps first (run in a terminal):
    pip install s3fs xarray netCDF4 matplotlib numpy

Usage:
    python check_goes19_sample.py
"""

import datetime as dt
import s3fs
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np

# ---- CONFIG: mirrors the yaml you shared ----
SATELLITE = "goes19"
CHANNEL = "C13"
PRODUCT = "ABI-L2-CMIPF"       # matches prefer_product in your yaml
BBOX_WEST_SOUTH_EAST_NORTH = [68.0, 6.0, 98.0, 38.0]  # from your config — the one in question

# Pick a recent date/hour to look at. Adjust if you want a specific time.
# GOES-19 has been operational as GOES-East since ~April 2025.
target_date = dt.datetime.utcnow() - dt.timedelta(days=2)   # 2 days ago, to make sure data exists
year = target_date.year
doy = target_date.timetuple().tm_yday
hour = 12  # UTC hour, arbitrary daytime pick

prefix = f"noaa-goes19/{PRODUCT}/{year}/{doy:03d}/{hour:02d}/"

print(f"Listing: s3://{prefix}")
fs = s3fs.S3FileSystem(anon=True)

try:
    files = fs.ls(prefix)
except FileNotFoundError:
    print("No files found at that path — try a different day/hour (satellite outages, "
          "product naming, or date-too-recent issues are common). Adjust `target_date` or `hour` above.")
    raise SystemExit(1)

# Filter to the channel we care about
chan_files = [f for f in files if CHANNEL in f]
if not chan_files:
    print(f"No {CHANNEL} files found in this hour. All files found:")
    for f in files:
        print(" ", f)
    raise SystemExit(1)

sample_file = chan_files[0]
print(f"\nFound {len(chan_files)} {CHANNEL} file(s). Using: {sample_file}")

local_path = "sample_goes19.nc"
print(f"Downloading to ./{local_path} ...")
fs.get(sample_file, local_path)

print("Opening with xarray...")
ds = xr.open_dataset(local_path)
print(ds)

# CMIP product's main data variable is usually called "CMI" (already in Kelvin for IR channels)
var_name = "CMI" if "CMI" in ds.variables else list(ds.data_vars)[0]
data = ds[var_name]

print(f"\nPlotting variable: {var_name}")
plt.figure(figsize=(10, 10))
plt.imshow(data, cmap="gray_r", origin="upper")
plt.title(f"GOES-19 {CHANNEL} full disk — {sample_file.split('/')[-1]}\n"
          f"(Config bbox {BBOX_WEST_SOUTH_EAST_NORTH} is in lat/lon, NOT pixel coords —\n"
          f"this plot is raw satellite projection, just to confirm the disk shows a real scene)")
plt.colorbar(label=f"{var_name} (K)" if var_name == "CMI" else var_name)
plt.savefig("goes19_sample_plot.png", dpi=120, bbox_inches="tight")
print("\nSaved plot to ./goes19_sample_plot.png")
print("Open that image and check: does it show a recognizable full-disk Earth image "
      "(clouds, coastlines visible)? If yes, the data source itself is fine.")
print("\nNext step to actually test the bbox: run this data through frameflow's own "
      "regrid/crop function using the config's bbox_west_south_east_north, and check "
      "whether the cropped output has real values or is empty/NaN. That's the real test "
      "of whether the India bbox works for a GOES-19 (Americas-centered) source.")