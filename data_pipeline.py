from pathlib import Path
import osmnx as ox
import geopandas as gpd
import numpy as np
from rasterio.transform import from_bounds
from bmi_topography import Topography
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import gaussian_filter
from rasterio.warp import reproject
from rasterio.warp import Resampling
import os




Path(r"C:\vscode\data").mkdir(parents=True, exist_ok=True)
print("starting....")
def build_city_static(city_name):
    city = city_name.strip().lower()
    if city == "nairobi":
        bbox = (36.810, -1.300, 36.840, -1.270)
        epsg = "EPSG:32737"
        south = -1.310
        north = -1.260
        west = 36.800
        east = 36.850
    elif city == "mombasa":
        bbox = (39.655, -4.075, 39.685, -4.045)
        epsg = "EPSG:32737"
        south = -4.085
        north = -4.035
        west = 39.645
        east = 39.695
    elif city == "kisumu":
        bbox = (34.745, -0.115, 34.775, -0.085)
        epsg = "EPSG:32736"  # UTM Zone 36S (west of 36°E meridian)
        south = -0.125
        north = -0.075
        west = 34.735
        east = 34.785
    return bbox, epsg, south, north, west, east



city_name = input("what is the city name? ")
city = city_name.strip().lower()
bbox, epsg, south, north, west, east = build_city_static(city_name=city_name,)


topo = Topography(dem_type="COP30", south=south, north=north, west=west, east=east, output_format="GTiff", cache_dir="data", api_key=os.getenv("OPENTOPO_API_KEY"))

dem_path = topo.fetch()
print(dem_path)

with rasterio.open(dem_path) as src:

    print(src.crs, src.shape, src.read(1).min(), src.read(1).max())

bbox_for_city =  (bbox) # any of the inputed city name
gdf = ox.features_from_bbox(bbox, tags={"building": True})
gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
gdf.to_file(rf"C:\vscode\data\{city}_buildings.gpkg", driver="GPKG", engine="pyogrio")
print(len(gdf), gdf.crs)

gdf_utm = gdf.to_crs(epsg)




def make_input_mask(gdf_utm,  out_shape=(256, 256), burn=1, fill=0, dtype="float32"):
    minx, miny, maxx, maxy = gdf_utm.total_bounds



    transform = from_bounds(minx, miny, maxx, maxy , out_shape[1], out_shape[0])

    shapes = (
        (geom, burn)
        for geom in gdf_utm.geometry
        if geom is not None and not geom.is_empty

    )

    building_blocks = rasterize(
        shapes,
        out_shape=out_shape,
        transform=transform,
        fill=fill,
        dtype=dtype,
    )

    return (building_blocks, transform)


mask, transform = make_input_mask(gdf_utm)
print(transform)

raw_elev = np.zeros((256, 256), dtype="float32")

with rasterio.open(dem_path) as src:
    reproject(
        source=rasterio.band(src, 1),
        destination=raw_elev,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=transform,
        dst_crs=epsg,
        resampling=Resampling.bilinear,
    )

print(raw_elev.min(), raw_elev.max())
dy, dx = np.gradient(raw_elev, 13.5)

slop = np.hypot(dx, dy).astype("float32")

rel_elev = np.clip(raw_elev - gaussian_filter(raw_elev, sigma=25), 0, None).astype("float32") # the gaussian bell curve is adding so that when we train the model the large elevation different doesnt confuse the model so we normalise it with a standard deviation (the sigma) of 25

roughness = np.where(mask==1, 0.015, 0.050).astype("float32")

stack = np.stack([rel_elev, slop, mask, roughness], axis=0)
#tensor_stack = torch.tensor(stack, dtype=torch.float32).unsqueeze(0)

np.savez_compressed(rf"C:\vscode\data\{city}_static.npz", x_static=stack, raw_elev=raw_elev, transform=np.array(transform))

print(f"saved {stack.shape} max rel_elev {rel_elev.max()} max slope {slop.max()}")


