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
from shapely.geometry import box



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
gpkg_path = Path(rf"C:\vscode\data\{city}_buildings.gpkg")
if gpkg_path.exists():
    gdf = gpd.read_file(gpkg_path)
else:
    gdf = ox.features_from_bbox(bbox, tags={"building": True})
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
    gdf.to_file(rf"C:\vscode\data\{city}_buildings.gpkg", driver="GPKG", engine="pyogrio")
print(len(gdf), gdf.crs)

gdf_utm = gdf.to_crs(epsg)




def make_input_mask(gdf_utm, bbox, epsg, out_shape=(256, 256), burn=1, fill=0, dtype="float32"):
    minx, miny, maxx, maxy = gpd.GeoSeries([box(*bbox)], crs="EPSG:4326").to_crs(epsg).total_bounds



    transform = from_bounds(minx, miny, maxx, maxy , out_shape[1], out_shape[0])

    shapes = [
        (geom, burn)
        for geom in gdf_utm.geometry
        if geom is not None and not geom.is_empty

    ]
    ## rasterize at 4x finer resolution (1024, 1024 -. 3.3 sub-pixels)
    
    fine_shape = (out_shape[0] *4, out_shape[1] * 4)
    fine_transform = from_bounds(minx, miny, maxx, maxy, fine_shape[1], fine_shape[0])
    fine_mask = rasterize(shapes, out_shape=fine_shape, transform=fine_transform, fill=fill, dtype="float32")
    ## block average 4x4 sub pixels  which give the building coverage ration lambda_b in [0, 1]
    
    lambda_b = fine_mask.reshape(out_shape[0], 4, out_shape[1], 4).mean(axis=(1, 3))
    
    ## compute wall edge obstruction density lamda_w and calculate continous manning's n
    gy, gx = np.gradient(lambda_b)
    lambda_w = np.hypot(gx, gy)
    roughness = (0.020 + 0.280 * (lambda_b ** 2) + 0.150 * lambda_w).astype("float32")

    building_blocks = rasterize(
        shapes,
        out_shape=out_shape,
        transform=transform,
        fill=fill,
        dtype=dtype,
    )

    return (building_blocks, transform, roughness)


mask, transform , roughness= make_input_mask(gdf_utm, bbox, epsg)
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
dx, dy = float(abs(transform.a)), float(abs(transform.e))

## smooth COP30 stair-step noise before gradients, and burni 10m building walls into bed elevation

smooth_elev = gaussian_filter(raw_elev, sigma=0.8).astype("float32")
bed_elev = (smooth_elev + mask * 10).astype("float32")

## keep signed directional slopes normalized so Pi-Unet knows downhill flow vectors

dy_grad, dx_grad = (np.gradient(smooth_elev, dy, dx))
slop = np.hypot(dx_grad, dy_grad).astype("float32")
dx_grad = np.clip(dx_grad, -1.0, 1.0).astype("float32")
dy_grad = np.clip(dy_grad, -1.0, 1.0).astype("float32")



rel_elev = np.clip(smooth_elev - gaussian_filter(raw_elev, sigma=25), -20, 20).astype("float32") # the gaussian bell curve is adding so that when we train the model the large elevation different doesnt confuse the model so we normalise it with a standard deviation (the sigma) of 25


## gives 6 output channels
stack = np.stack([rel_elev, slop, dx_grad, dy_grad,  mask, roughness], axis=0)


np.savez_compressed(rf"C:\vscode\data\{city}_static.npz", x_static=stack, raw_elev=bed_elev, transform=np.array(transform), dx=np.float32(dx), dy=np.float32(dy))

print(f"saved {stack.shape} max rel_elev {rel_elev.max()} max slope {slop.max()}")


