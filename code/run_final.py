"""Remaining report runs (skips any already in rep_final.jsonl) in one pool, longest first -> results/rep_final.jsonl.
head: full algorithm seeds 10-17 (the reboot cut rep_head short).
rabbit/dragon: vanilla seeds 3-5 (0-2 are in rep_calib, same config),
scalar (old planner) and full (new) seeds 0-5."""
import json, os, sys
from multiprocessing import Pool
from experiments import job, RESULTS

A = {"anneal": [0.3, 1000]}
M = {"n_gauss": 3000, "gs_kw": {"init": "ball"}, **A}
TM = dict(schedule="linear", kappa=3.0, gamma=0.2, rho=0.8, janus_paint=True)
TH = dict(kappa=1.5, gamma=0.2, rho=0.8)
FULL = {"beta": 0.0, "info": "dir", "risk_model": "render"}
SCAL = {"beta": 0.0}
DIR = {"beta": 0.0, "info": "dir"}
MESH = (("bunny", -2.0), ("dragon", -3.0))
done = set()
_p = os.path.join(RESULTS, "rep_final.jsonl")
if os.path.exists(_p):
    for _l in open(_p):
        _r = json.loads(_l)
        done.add((_r["teacher"].get("asset", "head"), _r["policy"], _r["kw"].get("info", "-"),
                  _r["kw"].get("risk_model", "beta"), _r["seed"]))
jobs = []
for asset, w in MESH:
    jobs += [(dict(asset=asset, janus_w=w, **TM), "tjanus", {**FULL, **M}, s, 1500) for s in range(6)]
jobs += [(TH, "tjanus", {**FULL, **A}, s, 1500) for s in range(10, 18)]
for asset, w in MESH:   # "information only" arm: direction-aware info, per-camera Beta risk
    jobs += [(dict(asset=asset, janus_w=w, **TM), "tjanus", {**DIR, **M}, s, 1500) for s in range(6)]
for asset, w in MESH:
    jobs += [(dict(asset=asset, janus_w=w, **TM), "random", dict(M), s, 1500) for s in range(3, 6)]
jobs = [j for j in jobs if (j[0].get("asset", "head"), j[1], j[2].get("info", "-"),
                            j[2].get("risk_model", "beta"), j[3]) not in done]

if __name__ == "__main__":
    print(len(jobs), "jobs", flush=True)
    with Pool(8) as P, open(os.path.join(RESULTS, "rep_final.jsonl"), "a") as f:
        for r in P.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["teacher"].get("asset", "head"), r["policy"],
                  r["kw"].get("info", "-"), r["seed"], r["outcome"],
                  round(r["view_psnr"], 2), r["seconds"], flush=True)
    print("ALLDONE", flush=True)
