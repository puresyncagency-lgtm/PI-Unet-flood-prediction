import time
import numpy as np
import torch
from diffswe2d import SWE2D, SWEConfig, RainfallForcing


CITY_SCENARIO =  {
    "mombasa" : {
        "npz": r"C:\vscode\data\mombasa_static.npz",
        "boundary_condition":"water_level",
        "pairs": [
            (30.0, 0.8), (50.0, 1.5), (70.0, 2.2), (80.0, 2.8),
            (100.0, 1.8), (120.0, 3.0), (140.0, 2.5), (160.0, 3.2), 
        ],
    },
    
    "nairobi" : {
        "npz": r"C:\vscode\data\nairobi_static.npz",
        "boundary_condition": "transmissive",
        "pairs": [
            (30.0, 0.0), (50.0, 0.0), (70.0, 0.0), (90.0, 0.0),
            (110.0, 0.0), (130.0, 0.0), (150.0, 0.0), (180.0, 0.0), 

        ],



    },

    "kisumu" : {
        "npz": r"C:\vscode\data\kisumu_static.npz",
        "boundary_condition": "water_level",
        "pairs": [
            (30.0, 1133.4), (50.0, 1133.8), (70.0, 1134.0), (90.0, 1134.2),
            (110.0, 1134.4), (130.0, 1134.5), (150.0, 1134.7), (180.0, 1134.9),  
        ],
    },

}


def simulate_area(city, duration_s=600.0):
    spec = CITY_SCENARIO[city]
    data = np.load(spec["npz"])
    x_static = data["x_static"]
    bed = torch.tensor(data["raw_elev"], dtype=torch.float32)
    roughness = torch.tensor(x_static[3], dtype=torch.float32)
    dx = float(data["dx"])
    dy = float(data["dy"])
    x_list, y_list, times = [], [], []
    infil_ms = 10.0 / 3_600_000.0
    for rain_mmhr, level_m in spec["pairs"]:
        rain_ms = rain_mmhr/3_600_000.0
        rain_forcing = RainfallForcing(times=torch.tensor([0.0, duration_s], dtype=torch.float32), rates=torch.full((2, 1, 256, 256), rain_ms, dtype=torch.float32))
        config = SWEConfig(
        frictionmodel="manning",
        constant_level=level_m,
        boundary_left=spec["boundary_condition"],
        boundary_right=spec["boundary_condition"],
        boundary_top=spec["boundary_condition"],
        boundary_bottom=spec["boundary_condition"],
         )
        solver = SWE2D(
        bed_reference=bed,
        roughness_length=roughness,
        dx=dx,
        dy=dy,
        config=config,
        train_dem=False,
        rainfall=rain_forcing,
         )
        U0 = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
        if spec["boundary_condition"] == "water_level":
            U0[0, 0] = torch.clamp(level_m - bed, min=0.0)
            surge_head = max(level_m - float(bed.min()), 0.0)
        else:
            surge_head = 0.0

        t0 = time.perf_counter()
        with torch.no_grad():
            U_out, _ = solver(U0, t_end=duration_s, infiltration=infil_ms)
        dt_run = time.perf_counter() - t0
        depth = U_out[0, 0].cpu().numpy().astype("float32")

        rain_ch = np.full((1, 256, 256), rain_mmhr, dtype="float32")
        tide_ch = np.full((1, 256, 256), surge_head, dtype="float32")


        x_sample = np.concatenate([x_static, rain_ch, tide_ch], axis=0)
        x_list.append(x_sample)
        y_list.append(depth[None, :, :])
        times.append(dt_run)
        print(f"[{city}] rain={rain_mmhr} mm/hr | surge{surge_head:.2f}m max_h={depth.max():.2f}m | {dt_run:.1f}s")
    np.savez_compressed(
        rf"C:\vscode\data\{city}_dataset.npz",
        X = np.stack(x_list, axis=0),
        y = np.stack(y_list, axis=0),
        dx = np.float32(dx),
        dy = np.float32(dy),
        mean_solver_s = np.float32(np.mean(times)),
    )
    print(f"saved {city}_dataset.npz | mean solver time: {np.mean(times):.2f}s")

if __name__ == "__main__":
    for c in ["nairobi", "kisumu"]:
        simulate_area(c, duration_s=600.0)

            



                
            

                
        

                

    





