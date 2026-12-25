import time
import numpy as np
import torch
from scipy.stats import qmc
from diffswe2d import SWE2D, SWEConfig, RainfallForcing


def sample_lhs_pairs(rain_range, level_range, n_samples=500, seed=42):
    if level_range[0] == level_range[1]:
     sampler = qmc.LatinHypercube(d=1, seed=seed)
     unit_samples = sampler.random(n=n_samples)
     rains = qmc.scale(unit_samples, [rain_range[0]], [rain_range[1]]).ravel()

    
     return [(float(r), float(level_range[0])) for r in rains]
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    unit_samples = sampler.random(n=n_samples)
    scaled = qmc.scale(
            unit_samples,
            l_bounds = [rain_range[0], level_range[0]],
            u_bounds = [rain_range[1], level_range[1]],
        )
    return [(float(r), float(lvl)) for r, lvl in scaled]

CITY_SCENARIO =  {
    "mombasa" : {
        "npz": r"C:\vscode\data\mombasa_static.npz",
        "boundaries": {
            "left": "water_level", ## kilindini habour
            "right" : "water_level", # tudor creek/ indian ocean
            "bottom": "water_level", ## likoni channel
            "top": "water_level", ## makupa
        },

        
        "pairs": sample_lhs_pairs((20.0, 180.0), (0.5, 3.5),  n_samples=500, seed=42),
    },
    
    "nairobi" : {
        "npz": r"C:\vscode\data\nairobi_static.npz",
        "boundaries": {
            "left": "transmissive", 
            "right" : "transmissive", 
            "bottom": "transmissive", 
            "top": "transmissive", 
        },

        
        "pairs":  sample_lhs_pairs((20.0, 180.0), (0.0, 0.0),  n_samples=500, seed=43),

     



    },

    "kisumu" : {
        "npz": r"C:\vscode\data\kisumu_static.npz",
        "boundaries" : {
            "left": "water_level", ## winam gulf (lake victoria)
            "right" : "transmissive", # southern shoreline
            "bottom": "water_level", ## inland cbd
            "top": "transmissive", ## inland northern side
        },
        "pairs":  sample_lhs_pairs((20.0, 180.0), (1133.2, 1135.0),  n_samples=500, seed=44),
        
    },
    

}


def simulate_area(city, duration_s=600.0):
    spec = CITY_SCENARIO[city]
    data = np.load(spec["npz"])
    x_static = data["x_static"]
    bed = torch.tensor(data["raw_elev"], dtype=torch.float32)
    ## indexed x_static 5 because the output channel has increased to 6 and roughness is the last
    roughness = torch.tensor(x_static[5], dtype=torch.float32)
    dx = float(data["dx"])
    dy = float(data["dy"])
    x_list, y_list, times = [], [], []
    infil_ms = 10.0 / 3_600_000.0
    bcs = spec["boundaries"]
    has_water_bc = "water_level" in bcs.values()
    
    for  idx,  (rain_mmhr, level_m) in enumerate(spec["pairs"], start=1):
        rain_ms = rain_mmhr/3_600_000.0
        rain_forcing = RainfallForcing(
            times=torch.tensor([0.0, duration_s], dtype=torch.float32),
            rates=torch.full((2, 1, 256, 256), rain_ms, dtype=torch.float32)
                        )
        config = SWEConfig(
        frictionmodel="manning",
        constant_level=level_m,
        boundary_left=bcs["left"],
        boundary_right=bcs["right"],
        boundary_top=bcs["top"],
        boundary_bottom=bcs["bottom"],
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
        if has_water_bc:
            
            U0[0, 0] = torch.clamp(level_m - bed, min=0.0)
            surge_head = max(level_m - float(bed.min()), 0.0)
        else:
            
            surge_head = 0.0

        t0 = time.perf_counter()
        with torch.no_grad():
            U_out, _ = solver(U0, t_end=duration_s, infiltration=infil_ms)
        dt_run = time.perf_counter() - t0
        depth = U_out[0, 0].cpu().numpy().astype("float32")

        ## save all 3 state channels [h, qx, qy] of shape (3, 256, 256)

        state_out = U_out[0].cpu().numpy().astype("float32")
        depth = state_out[0]

        # append initial water depth h0, rain_ch, and tide_ch -> X shape(9, 256, 256)
        h0_ch = U0[0, 0].cpu().numpy().astype("float32")[None, :, :]  
        rain_ch = np.full((1, 256, 256), rain_mmhr, dtype="float32")
        tide_ch = np.full((1, 256, 256), surge_head, dtype="float32")


        x_sample = np.concatenate([x_static, h0_ch,  rain_ch, tide_ch], axis=0)
        x_list.append(x_sample)
        y_list.append(state_out)
        times.append(dt_run)
        
        if idx % 25 == 0 or idx == 1:
            print(
                f"{city} [{idx}/{len(spec['pairs'])}] rain={rain_mmhr:.2f} mm/hr"
                f"level={level_m:.2f}m | max_h={depth.max():.2f}m |{dt_run:.2f}s"
            )
            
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
    for c in ["mombasa", "nairobi", "kisumu"]:
        simulate_area(c, duration_s=600.0)
            



                
            

                
        

                

    





