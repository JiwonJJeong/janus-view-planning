"""Batch experiments with the 3DGS student. Writes one JSON line per run.

usage: python experiments.py <name> '<json config>'
config: {"teachers": [teacher_kw, ...], "policies": [[policy, kw], ...],
         "seeds": n, "iters": n, "procs": n}
"""

import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def job(a):
    from run import run_gs
    from scene import AZIMUTHS
    tk, pol, kw, seed, iters = a
    t0 = time.time()
    model, res, hist = run_gs(pol, seed=seed, iters=iters, teacher_kw=tk, **kw)
    with torch.no_grad():
        views = [model.render(float(z), 0.0).numpy().astype(np.float16).tolist()
                 for z in (0, 60, 120, -180, -120, -60)]
    return dict(teacher=tk, policy=pol, kw=kw, seed=seed, iters=iters,
                seconds=round(time.time() - t0, 1),
                outcome=res["outcome"], faces=res["faces"],
                view_err=res["view_err"], view_psnr=res["view_psnr"],
                back_psnr=res["back_psnr"], psi_hat=res["psi_hat"],
                curve=hist["curve"], k=hist["k"],
                t=np.round(hist["t"], 3).tolist(),
                pj_true=np.round(hist["pj_true"], 4).tolist(),
                pj_pred=np.round(hist["pj_pred"], 4).tolist(),
                y_obs=np.round(hist["y_obs"], 4).tolist(),
                views=views)


def main():
    name, cfg = sys.argv[1], json.loads(sys.argv[2])
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{name}.jsonl")
    jobs = [(tk, p, kw, s, cfg.get("iters", 1500))
            for tk in cfg["teachers"] for p, kw in cfg["policies"]
            for s in range(cfg.get("seed0", 0), cfg.get("seed0", 0) + cfg["seeds"])]
    with Pool(cfg.get("procs", 8)) as P, open(path, "w") as f:
        for r in P.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["teacher"].get("asset", "head"), r["teacher"]["kappa"],
                  r["policy"], r["kw"], r["seed"],
                  r["outcome"], r["faces"], round(r["view_psnr"], 2),
                  flush=True)


if __name__ == "__main__":
    main()
