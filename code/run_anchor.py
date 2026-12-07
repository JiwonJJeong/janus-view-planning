"""The DreamFusion loop with the anchored-risk planner (new file; run.py,
planner.py and the existing results are not touched).

Camera rule, for the noise level t that DreamFusion has just drawn:

    V(c | t) = (1 - P_J(c, t)) * EER(c, t)              same score as before
    P_J(c, t) = sigmoid(a_s - b ln(1 + K(c) / R(t)))    planner_anchor.AnchorRisk
    select="sample":  c ~ V(c | t) / sum_c V(c | t)
    select="argmax":  c = argmax_c V(c | t)             the earlier rule

"sample" keeps DreamFusion's random camera draw and only replaces its
uniform density by one proportional to the expected correct information,
so no pose is ever starved (vanilla is the special case V = const).

snr = 0.03 (not 1): one SDS step moves the asset by the optimiser's fixed
step (learning rate 0.03), not by the Kalman gain, so it is counted as that
fraction of a full measurement. With snr = 1 every Gaussian looks "known"
after one or two visits and the anchor K(c) carries no signal (in an
80-step trial the fitted b fell from 1 to below 0.2).

Gated variant (optional, kw '{"a0": [-1, 0, 1], "beta": 1.0}'):
    V(c | t) = EER(c, t) * max(1 - 2 P_J(c, t), 0)
a view is used only while it is more likely to be read right than wrong,
i.e. while R(t) is under its noise ceiling R*(c) (planner_anchor), and the
prior a0 says before any data that front is the safest view word and back
the riskiest. Default is the agnostic prior a0 = (0, 0, 0), beta = 0.

STATUS: written 2026-12-07, checked only that it runs (80 steps on the
head). No full run has been made with it.

usage:
  python run_anchor.py <name> <head|bunny|dragon> <seeds e.g. 0-5> ['<json kw>'] [procs]
appends to ../results/<name>.jsonl and skips runs already in it.
"""

import json
import os
import sys
import time

import numpy as np


def run_gs_anchor(seed=0, iters=1500, select="sample", info="dir", snr=0.03,
                  n_gauss=2000, info_every=50, eval_every=250,
                  teacher_kw=None, nu=0.1, lam=0.995, thompson=True,
                  gs_kw=None, anneal=None, a0=(0.0, 0.0, 0.0), b0=1.0,
                  power=1.0, beta=0.0):
    import torch
    from gs import Gaussians, make_optimizer
    from scene import AZIMUTHS
    from teacher import T_MIN, T_MAX
    from planner import ViewClassifier, meas_noise
    from planner_anchor import AnchorRisk, FastDir, anchored_info
    from run import setup, GSBelief, GSBeliefDir
    import metrics

    cam, T = setup(**(teacher_kw or {}))
    rng = np.random.default_rng(seed)
    model = Gaussians(n=n_gauss, seed=seed, **(gs_kw or {}))
    opt = make_optimizer(model)
    # the planner's own view classifier, exactly as in run.run_gs
    if T.jmeans is None:
        vcls = ViewClassifier(T.means, T.psi)
    else:
        back = np.abs(((T.psi + 180) % 360) - 180) > 90
        refs = {el: np.concatenate([T.means[el], T.jmeans[el][back]])
                for el in T.means}
        vcls = ViewClassifier(refs, np.concatenate([T.psi, 0 * T.psi[back]]))
    risk = AnchorRisk(cam, a0=a0, b0=b0, lam=lam)
    lib = T.means[0.0]
    jlib = None if T.jmeans is None or T.janus_back else T.jmeans[0.0]
    bel = fast = None
    n = len(cam.poses)
    hist = dict(k=[], t=[], pj_true=[], pj_pred=[], y_obs=[], kappa=[],
                curve=[], w=[])

    def equator_views():
        with torch.no_grad():
            return np.stack([model.render(a, 0.0).numpy().astype(float)
                             for a in AZIMUTHS])

    for it in range(iters):
        if it % info_every == 0:
            h = np.stack([model.info(a, e) for a, e in cam.poses])
            if bel is None:
                bel = (GSBeliefDir(h, cam.poses, snr=snr) if info == "dir"
                       else GSBelief(h, snr=snr))
                fast = FastDir(bel) if info == "dir" else None
            else:
                bel.h = h
        t_hi = (T_MAX if anneal is None else
                max(anneal[0], T_MAX - (T_MAX - anneal[0]) * it / anneal[1]))
        t = rng.uniform(T_MIN, t_hi)                 # DreamFusion's own draw
        R = meas_noise(t, nu, T.alpha_sigma)
        K = anchored_info(bel)
        pj = risk.sample(K, R, rng) if thompson else risk.mean(K, R)
        gain = fast.eer(bel, R) if fast is not None else bel.eer(R)
        V = gain * np.maximum(1 - (1 + beta) * pj, 0.0)
        if select == "argmax":
            k = int(rng.choice(np.flatnonzero(V >= V.max() - 1e-12)))
        else:
            w = V ** power
            k = (int(rng.choice(n, p=w / w.sum())) if w.sum() > 0
                 else int(rng.integers(n)))
        az, el = cam.poses[k]
        x = model.render(az, el)
        g, out = T.sds(x.detach().numpy().astype(float), az, el, rng, t=t)
        opt.zero_grad()
        x.backward(torch.as_tensor(g, dtype=x.dtype))
        opt.step()
        y = vcls.wrong_mass(out["x0"], az, el)
        hist["pj_pred"].append(float(risk.mean(K, R)[k]))
        hist["kappa"].append(float(K[k] / R))
        bel.update(k, R, y)
        risk.update(k, K, R, y)
        hist["y_obs"].append(y)
        hist["k"].append(k)
        hist["t"].append(out["t"])
        hist["pj_true"].append(out["p_wrong"])
        if (it + 1) % eval_every == 0:
            e = metrics.view_outcome(equator_views(), lib, jlib)
            hist["curve"].append((it + 1, e["view_psnr"], e["faces"],
                                  e["outcome"]))
            hist["w"].append((it + 1, np.round(risk.mu, 3).tolist()))
    res = metrics.view_outcome(equator_views(), lib, jlib)
    res["iters"] = iters
    return model, res, hist


# --------------------------------------------------------------------------
# Batch runner, same teachers and student settings as run_final.py.

A = {"anneal": [0.3, 1000]}
PRESET = {
    "head": (dict(kappa=1.5, gamma=0.2, rho=0.8), dict(A)),
    "bunny": (dict(asset="bunny", janus_w=-11.0, schedule="linear", kappa=3.0,
                   gamma=0.2, rho=0.8, janus_paint="mirror"),
              {"n_gauss": 3000, "gs_kw": {"init": "ball"}, **A}),
    "dragon": (dict(asset="dragon", janus_w=-11.0, schedule="linear", kappa=3.0,
                    gamma=0.2, rho=0.8, janus_paint="mirror"),
               {"n_gauss": 3000, "gs_kw": {"init": "ball"}, **A}),
}


def job(a):
    import torch
    tk, kw, seed, iters = a
    t0 = time.time()
    model, res, hist = run_gs_anchor(seed=seed, iters=iters, teacher_kw=tk, **kw)
    with torch.no_grad():
        views = [model.render(float(z), 0.0).numpy().astype(np.float16).tolist()
                 for z in (0, 60, 120, -180, -120, -60)]
    return dict(teacher=tk, policy="anchor", kw=kw, seed=seed, iters=iters,
                seconds=round(time.time() - t0, 1),
                outcome=res["outcome"], faces=res["faces"],
                view_err=res["view_err"], view_psnr=res["view_psnr"],
                back_psnr=res["back_psnr"], psi_hat=res["psi_hat"],
                curve=hist["curve"], risk_w=hist["w"], k=hist["k"],
                t=np.round(hist["t"], 3).tolist(),
                pj_true=np.round(hist["pj_true"], 4).tolist(),
                pj_pred=np.round(hist["pj_pred"], 4).tolist(),
                y_obs=np.round(hist["y_obs"], 4).tolist(),
                kappa=np.round(hist["kappa"], 3).tolist(),
                views=views)


def main():
    import warnings
    from multiprocessing import Pool
    warnings.filterwarnings("ignore")
    name, asset, seeds = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    iters = extra.pop("iters", 1500)
    lo, _, hi = seeds.partition("-")
    seed_list = range(int(lo), int(hi or lo) + 1)
    tk, kw = PRESET[asset]
    kw = {**kw, **extra}
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "results", f"{name}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["teacher"].get("asset", "head"), r["seed"],
                      json.dumps(r["kw"], sort_keys=True)))
    jobs = [(tk, kw, s, iters) for s in seed_list
            if (asset, s, json.dumps(kw, sort_keys=True)) not in done]
    print(len(jobs), "jobs", flush=True)
    with Pool(procs) as P, open(path, "a") as f:
        for r in P.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(asset, r["kw"].get("select", "sample"), r["seed"],
                  r["outcome"], round(r["view_psnr"], 2), r["seconds"],
                  "w", r["risk_w"][-1][1] if r["risk_w"] else None, flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
