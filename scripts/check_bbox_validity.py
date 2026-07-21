"""
Confirms numerically whether the config's India bbox falls on GOES-19's visible disk.

Run this in the SAME directory where sample_goes19.nc was downloaded.
    python check_bbox_validity.py
"""

import xarray as xr

BBOX_WEST_SOUTH_EAST_NORTH = [68.0, 6.0, 98.0, 38.0]   # from your config

ds = xr.open_dataset("sample_goes19.nc")

subpoint_lon = float(ds["nominal_satellite_subpoint_lon"].values)
subpoint_lat = float(ds["nominal_satellite_subpoint_lat"].values)

print(f"GOES-19 sub-satellite point: lat={subpoint_lat:.2f}, lon={subpoint_lon:.2f}")

# A GOES full-disk image sees roughly out to a satellite-centered zenith angle limit,
# which translates to roughly +/-80 degrees of longitude around the sub-point at the
# equator (less at high latitude/limb, but this is a good sanity bound at the equator).
VISIBLE_LON_HALF_WIDTH = 80.0
visible_lon_min = subpoint_lon - VISIBLE_LON_HALF_WIDTH
visible_lon_max = subpoint_lon + VISIBLE_LON_HALF_WIDTH

bbox_west, bbox_south, bbox_east, bbox_north = BBOX_WEST_SOUTH_EAST_NORTH

print(f"\nApprox GOES-19 visible longitude range (equatorial, rough): "
      f"{visible_lon_min:.1f} to {visible_lon_max:.1f}")
print(f"Config bbox longitude range: {bbox_west:.1f} to {bbox_east:.1f}")

overlap = not (bbox_east < visible_lon_min or bbox_west > visible_lon_max)

if overlap:
    print("\n-> Bbox appears to overlap the visible disk. Worth double-checking with a real crop.")
else:
    print("\n-> Bbox does NOT overlap GOES-19's visible disk longitude range.")
    print("   This confirms the bbox in your config is not valid for a GOES-19 source.")
    print("   It's designed for INSAT (which sits near 82°E), not GOES-19 (~-75°W).")