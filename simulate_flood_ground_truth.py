import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.stats import qmc
from diffswe2d import SWE2D, SWEConfig, RainfallForcing
Device = "cuda" if torch.cuda.is_available() else "cpu"


def sample_batched_grid(rain_range, level_range,n_rain=16,  n_level=16, seed=42):
    rains = qmc.scale(qmc.LatinHypercube(d=1, seed=seed).random(n=n_rain),
                      [rain_range[0]], 
                       [rain_range[1]]
                     ).ravel()
    pairs = []
    for i, r in enumerate(rains):
        if level_range[0] == level_range[1]:
            lvls = [level_range[0]] * n_level
        else:
            lvls = qmc.scale(qmc.LatinHypercube(d=1, seed=seed + i + 1).random(n=n_level), [level_range[0]], [level_range[1]]).ravel()
        pairs.extend([(float(r), float(lvl)) for lvl in lvls])
    return pairs
        



CITY_SCENARIO =  {
    "mombasa" : {
        "npz": r"/kaggle/input/datasets/abdix0/pi-unet-dataset/mombasa_static.npz",
        "boundaries": {
            "left": "water_level", ## kilindini habour
            "right" : "water_level", # tudor creek/ indian ocean
            "bottom": "water_level", ## likoni channel
            "top": "water_level", ## makupa
        },

        
        "pairs": sample_batched_grid((20.0, 180.0), (0.5, 3.0),  n_rain=16, n_level=16, seed=42),
        
    },
    
    "nairobi" : {
        "npz": r"/kaggle/input/datasets/abdix0/pi-unet-dataset/nairobi_static.npz",
        "boundaries": {
            "left": "transmissive", 
            "right" : "transmissive", 
            "bottom": "transmissive", 
            "top": "transmissive", 
        },

        
        "pairs":  sample_batched_grid((20.0, 180.0), (0.0, 0.0),  n_rain=16, n_level=16, seed=43),

     



    },

    "kisumu" : {
        "npz": r"/kaggle/input/datasets/abdix0/pi-unet-dataset/kisumu_static.npz",
        "boundaries" : {
            "left": "water_level", ## winam gulf (lake victoria)
            "right" : "transmissive", # southern shoreline
            "bottom": "water_level", ## inland cbd
            "top": "transmissive", ## inland northern side
        },
        "pairs":  sample_batched_grid((20.0, 180.0), (1133.2, 1135.0),  n_rain=16, n_level=16, seed=44),
        
    },
    

}


def simulate_area(city, duration_s=600.0, batch_size=16, device="cuda:0"):
    spec = CITY_SCENARIO[city]
    data = np.load(spec["npz"])
    x_static = data["x_static"]
    bed = torch.tensor(data["raw_elev"], dtype=torch.float32, device=device)
    ## indexed x_static 5 because the output channel has increased to 6 and roughness is the last
    roughness = torch.tensor(x_static[5], dtype=torch.float32, device=device)
    dx = float(data["dx"])
    dy = float(data["dy"])
    x_list, y_list, times = [], [], []
    infil_ms = 10.0 / 3_600_000.0
    bcs = spec["boundaries"]
    has_water_bc = "water_level" in bcs.values()
    pairs = spec["pairs"]
    
    
    config = SWEConfig(
    frictionmodel="manning",
    constant_level=0.0,
    boundary_left=bcs["left"],
    boundary_right=bcs["right"],
    boundary_top=bcs["top"],
    boundary_bottom=bcs["bottom"],
         )
    for start in range(0, len(pairs), batch_size) :
            batch = pairs[start: start + batch_size]
            B = len(batch)
            rain_t = torch.tensor([p[0] for p in batch], dtype=torch.float32, device=device)
            levels_t = torch.tensor([p[1] for p in batch], dtype=torch.float32, device=device)

            rain_mmhr = batch[0][0]
            rates_batch = torch.full((2, 1, 256, 256), rain_mmhr / 3_600_000.0, dtype=torch.float32, device=device)
            rain_forcing = RainfallForcing(
                times = torch.tensor([0.0, duration_s], dtype=torch.float32, device=device),
                rates = rates_batch,
            )
            
            solver = SWE2D(
            bed_reference=bed,
            roughness_length=roughness,
            dx=dx,
            dy=dy,
            config=config,
            train_dem=False,
            rainfall=rain_forcing,
             ).to(device=device)
            U0 = torch.zeros((B, 3, 256, 256), dtype=torch.float32, device=device)
            if has_water_bc:
            
              U0[:, 0] = torch.clamp(levels_t.view(B, 1, 1) - bed.unsqueeze(0), min=0.0)
              surge_heads = torch.clamp(levels_t - bed.min(), min=0.0).cpu().numpy()
            else:
            
               surge_heads = np.zeros(B, dtype="float32")
             
            torch.cuda.synchronize(device)   
            t0 = time.perf_counter()
            with torch.no_grad():
               U_out, _ = solver(U0, t_end=duration_s, infiltration=infil_ms, boundary_level=levels_t)
            torch.cuda.synchronize(device)
            dt_batch = time.perf_counter() - t0
             

        

            state_batch = U_out.cpu().numpy().astype("float32")
            h0_batch = U0[:, 0].cpu().numpy().astype("float32")
            for i in range(B):
                rain_ch = np.full((1, 256, 256), batch[i][0], dtype="float32")
                tide_ch = np.full((1, 256, 256), surge_heads[i], dtype="float32")
                x_sample = np.concatenate([x_static, h0_batch[i][None, :, :],  rain_ch, tide_ch], axis=0)
                x_list.append(x_sample)
                y_list.append(state_batch[i])
                times.append(dt_batch / B)

            done = start + B
            print(f"{city} [{done} / {len(pairs)}] batch_time={dt_batch:.2f}s ({dt_batch / B:.2f}s/run) | max_h={state_batch[:, 0].max():.2f}", flush=True)

                  
    np.savez_compressed(
        rf"/kaggle/working/{city}_dataset.npz",
        X = np.stack(x_list, axis=0),
        y = np.stack(y_list, axis=0),
        dx = np.float32(dx),
        dy = np.float32(dy),
        mean_solver_s = np.float32(np.mean(times)),
    )
    print(f"saved {city}_dataset.npz | mean solver time: {np.mean(times):.2f}s")

if __name__ == "__main__":
    def run_gpu0():
        simulate_area("mombasa", duration_s=600.0, batch_size=16, device="cuda:0")
        simulate_area("nairobi", duration_s=600.0, batch_size=16, device="cuda:0")
    def run_gpu1():
        simulate_area("kisumu", duration_s=600.0, batch_size=16, device="cuda:1")

    with ThreadPoolExecutor(max_workers=2) as ex:
        f0, f1 = ex.submit(run_gpu0), ex.submit(run_gpu1)
        f0.result()
        f1.result()

                

    





