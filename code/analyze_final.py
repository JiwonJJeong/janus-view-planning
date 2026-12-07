"""Every table, result figure and quoted number of the report.

Conditions (cond):
  main   head (rep_head, rep_final, anchor) and rabbit/dragon with the
         mirrored second-front teacher at the w_J chosen per object below
  sweep  rabbit/dragon, mirrored teacher, every w_J that was run
  paint  rabbit/dragon with the earlier painted-face teacher (appendix)
Main arms: vanilla and anchor; information and final are the earlier
greedy planners (appendix).

w_J rule (fixed before looking at the anchored arm): per object, the
strongest second front (largest w_J) at which vanilla still forms the
object's shape, i.e. median vanilla view PSNR >= 18 dB.

Writes results/final_summary.json, final_validation.json, final_numbers.tex,
final_table.tex, appendix_table.tex, appendix_sweep_table.tex,
appendix_paint_table.tex, and figs/*.pdf."""
import copy
import json
import os
from math import comb, sqrt

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs
from scene import AZIMUTHS, IMG

fs.apply()
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")
OBJ = ["head", "bunny", "dragon"]
MESH = ["bunny", "dragon"]
OBJ_NAME = {"head": "Head", "bunny": "Rabbit", "dragon": "Dragon"}
MAIN_ARMS = ["vanilla", "anchor"]
ARMS = ["vanilla", "information", "final", "anchor"]
W_PAINT = {"bunny": -2.0, "dragon": -3.0}     # painted-face teacher
PSNR_SHAPE = 18.0
SOURCES = ("rep_head", "rep_final", "rep_calib", "anchor", "mirror", "mirror2", "mirror3")


def arm_of(r):
    if r["policy"] == "random":
        return "vanilla"
    if r["policy"] == "anchor":
        return "anchor"
    kw = r["kw"]
    if kw.get("risk_model") == "render":
        return "final"
    return "information" if kw.get("info") == "dir" else "scalar"


def load():
    rows = []
    for f in SOURCES:
        p = os.path.join(RES, f + ".jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            obj = r["teacher"].get("asset", "head")
            tk = r["teacher"]
            r["obj"], r["arm"], r["w"] = obj, arm_of(r), tk.get("janus_w")
            if r["arm"] not in ARMS:
                continue
            if obj == "head":
                r["cond"] = "main"
            elif tk.get("janus_paint") == "mirror":
                r["cond"] = "sweep"
            elif r["w"] == W_PAINT[obj]:
                r["cond"] = "paint"
            else:
                continue
            # a mesh asset below 18 dB view PSNR has collapsed (vanilla runs:
            # 13-14.5 dB collapsed, 23-25 dB real)
            if obj != "head" and r["view_psnr"] < PSNR_SHAPE:
                r["outcome"] = "wrong shape"
            rows.append(r)
    seen = {}
    for r in rows:
        seen[(r["cond"], r["obj"], r["arm"], r["w"], r["seed"])] = r
    rows = list(seen.values())
    # choose w_J per object and copy those runs into the main condition
    W = {}
    for obj in MESH:
        ws = sorted({r["w"] for r in rows if r["cond"] == "sweep" and r["obj"] == obj})
        ok = [w for w in ws if np.median([r["view_psnr"] for r in rows
              if r["cond"] == "sweep" and r["obj"] == obj and r["w"] == w
              and r["arm"] == "vanilla"] or [0]) >= PSNR_SHAPE]
        W[obj] = max(ok) if ok else (min(ws) if ws else None)
    for r in [r for r in rows if r["cond"] == "sweep" and r["w"] == W[r["obj"]]]:
        c = copy.copy(r)
        c["cond"] = "main"
        rows.append(c)
    return rows, W


def back_scores(rows):
    """Painted-face score of each painted-teacher run's back render."""
    import assets
    from metrics import back_face_score
    from run import setup
    cam, _ = setup()
    for obj in MESH:
        tb = assets.library(cam.poses, obj)[(-180.0, 0.0)]
        jb = assets.library(cam.poses, obj + "_janus")[(-180.0, 0.0)]
        for r in rows:
            if r["obj"] == obj and r["cond"] == "paint":
                r["back_score"] = back_face_score(np.asarray(r["views"][3], float), tb, jb)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_greater(k1, n1, k2, n2):
    """One-sided Fisher exact p that group 1's rate exceeds group 2's."""
    K, N = k1 + k2, n1 + n2
    return sum(comb(n1, x) * comb(n2, K - x)
               for x in range(k1, min(n1, K) + 1)) / comb(N, K)


def stats(g):
    n = len(g)
    succ = sum(r["outcome"] == "success" for r in g)
    jan = sum(r["outcome"] == "janus" for r in g)
    return dict(
        n=n, success=succ, janus=jan,
        outcomes={o: sum(r["outcome"] == o for r in g) for o in
                  ("success", "janus", "misplaced", "distorted", "faceless",
                   "wrong shape")},
        success_ci=wilson(succ, n), janus_ci=wilson(jan, n),
        psnr=float(np.mean([r["view_psnr"] for r in g])),
        faces=float(np.mean([r["faces"] for r in g])),
        back_score=(float(np.mean([r["back_score"] for r in g]))
                    if "back_score" in g[0] else None),
        back_frac=(float(np.mean([np.mean(np.abs(AZIMUTHS[np.asarray(r["k"]) % 36]) >= 135)
                                  for r in g])) if g[0]["arm"] != "vanilla" else None),
        seconds=float(np.mean([r["seconds"] for r in g])))


def summarize(rows):
    """S[(cond, obj, arm, w)]; w is None outside the sweep."""
    S = {}
    keys = {(r["cond"], r["obj"], r["arm"], r["w"] if r["cond"] == "sweep" else None)
            for r in rows}
    for key in keys:
        cond, obj, arm, w = key
        g = [r for r in rows if r["cond"] == cond and r["obj"] == obj and r["arm"] == arm
             and (w is None or r["w"] == w)]
        S[key] = stats(g)
    for (cond, obj, arm, w), s in S.items():
        v = S.get((cond, obj, "vanilla", w))
        if v and arm != "vanilla":
            s["p_success"] = fisher_greater(s["success"], s["n"], v["success"], v["n"])
            s["p_janus"] = fisher_greater(v["janus"], v["n"], s["janus"], s["n"])
    return S


# ---------------------------------------------------------------- tables
def _row(s, first, arm, mesh, back=False, wcol=None):
    ps = f"{s['p_success']:.2f}" if "p_success" in s else "--"
    pj = f"{s['p_janus']:.2f}" if "p_janus" in s else "--"
    ws = f"{s['outcomes']['wrong shape']}/{s['n']}" if mesh else "--"
    out = (f"{first} & " + (f"{wcol} & " if wcol is not None else "")
           + f"{fs.ARM_LAB[arm]} & {s['success']}/{s['n']} & {ps} & "
           f"{s['janus']}/{s['n']} & {pj} & {ws} & {s['psnr']:.1f}")
    if back:
        out += f" & {s['back_score']:.2f}" if s["back_score"] is not None else " & --"
    return out + r"\\"


def tabular(S, cond, arms, objs, back=False):
    lines = []
    for obj in objs:
        present = [a for a in arms if (cond, obj, a, None) in S]
        for i, arm in enumerate(present):
            s = S[(cond, obj, arm, None)]
            first = f"{OBJ_NAME[obj]} ($n{{=}}{s['n']}$)" if i == 0 else ""
            lines.append(_row(s, first, arm, obj != "head", back))
        if present:
            lines.append(r"\midrule")
    body = "\n".join(lines[:-1])
    cols = "llcccccc" + ("c" if back else "")
    head = ("Object & Arm & Success & $p$ & Janus & $p$ & Wrong shape & PSNR (dB)"
            + (" & Back score" if back else ""))
    return (f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\\\\\n\\midrule\n"
            f"{body}\n\\bottomrule\n\\end{{tabular}}\n")


def sweep_tabular(S, W):
    lines = []
    for obj in MESH:
        ws = sorted({k[3] for k in S if k[0] == "sweep" and k[1] == obj}, reverse=True)
        for i, w in enumerate(ws):
            for j, arm in enumerate(MAIN_ARMS):
                s = S.get(("sweep", obj, arm, w))
                if s is None:
                    continue
                first = OBJ_NAME[obj] if (i == 0 and j == 0) else ""
                wcol = (f"${w:g}$" + ("$^\\ast$" if w == W.get(obj) else "")) if j == 0 else ""
                lines.append(_row(s, first, arm, True, wcol=wcol))
        lines.append(r"\midrule")
    body = "\n".join(lines[:-1])
    return ("\\begin{tabular}{lllcccccc}\n\\toprule\n"
            "Object & $w_{\\mathrm J}$ & Arm & Success & $p$ & Janus & $p$ & Wrong shape & PSNR (dB)\\\\\n"
            f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")


# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


def fig_outcomes(S, cond="main", arms=MAIN_ARMS, objs=OBJ, name="final_outcomes"):
    """Dot-and-whisker: success and Janus rates with 95% Wilson intervals."""
    objs = [o for o in objs if any((cond, o, a, None) in S for a in arms)]
    if not objs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXTW, 2.0), sharey=True)
    off = np.linspace(-0.18, 0.18, len(arms)) if len(arms) > 1 else [0.0]
    for ax, (key, lab) in zip(axes, (("success", "(a) Success"), ("janus", "(b) Janus"))):
        for d, arm in zip(off, arms):
            xs, ys, lo, hi = [], [], [], []
            for i, obj in enumerate(objs):
                s = S.get((cond, obj, arm, None))
                if s is None:
                    continue
                p = s[key] / s["n"]
                xs.append(i + d); ys.append(p)
                lo.append(p - s[key + "_ci"][0]); hi.append(s[key + "_ci"][1] - p)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=fs.ARM_MARK[arm], color=fs.ARM_COL[arm],
                        ms=4.5, mfc=fs.ARM_COL[arm], mec="white", mew=0.5,
                        elinewidth=0.9, capsize=2, capthick=0.9, label=fs.ARM_LAB[arm])
        ax.set_xticks(range(len(objs)))
        ax.set_xticklabels([f"{OBJ_NAME[o]}\n($n={S[(cond, o, arms[0], None)]['n']}$)"
                            if (cond, o, arms[0], None) in S else OBJ_NAME[o] for o in objs])
        ax.set_xlim(-0.5, len(objs) - 0.5)
        ax.set_ylim(-0.03, 1.03)
        ax.yaxis.grid(True, color="#E3E3E3", lw=0.5)
        ax.set_axisbelow(True)
        fs.panel_label(ax, lab)
    axes[0].set_ylabel("Fraction of runs")
    fig.tight_layout(w_pad=1.5)
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="lower center", ncol=len(arms), bbox_to_anchor=(0.5, 1.0))
    save(fig, name)


def fig_schedule(rows, arms=("anchor", "final"), name="final_schedule"):
    """Share of steps at the back against the noise level t."""
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXTW, 1.9), sharey=True, sharex=True)
    bins = np.linspace(0.02, 0.98, 9)
    for i, (ax, obj) in enumerate(zip(axes, OBJ)):
        for arm in arms:
            g = [r for r in rows if r["cond"] == "main" and r["obj"] == obj and r["arm"] == arm]
            if not g:
                continue
            t = np.concatenate([r["t"] for r in g])
            az = np.abs(AZIMUTHS[np.concatenate([r["k"] for r in g]) % 36])
            idx = np.digitize(t, bins) - 1
            m = [np.mean(az[idx == j] >= 135) if (idx == j).sum() > 100 else np.nan
                 for j in range(len(bins) - 1)]
            ax.plot(0.5 * (bins[1:] + bins[:-1]), m, marker=fs.ARM_MARK[arm], ms=3.5,
                    color=fs.ARM_COL[arm], mec="white", mew=0.4, label=fs.ARM_LAB[arm])
        ax.axhline(0.25, color="#999999", lw=0.7, ls=(0, (3, 2)), label="Uniform (vanilla)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.6)
        ax.set_xlabel("Noise level $t$")
        ax.yaxis.grid(True, color="#E3E3E3", lw=0.5)
        fs.panel_label(ax, f"({'abc'[i]}) {OBJ_NAME[obj]}")
    axes[0].set_ylabel("Share of steps at the back")
    hs, ls = axes[0].get_legend_handles_labels()
    axes[2].legend(hs, ls, loc="upper right")
    fig.tight_layout(w_pad=0.8)
    save(fig, name)


def fig_qual(rows, cond="main", arms=MAIN_ARMS, objs=OBJ, name="final_qual",
             seeds=(0, 1, 2)):
    """Image grid: rows = object x arm, columns = seed x six azimuths."""
    azs = [0, 60, 120, 180, -120, -60]
    nr, nc = len(objs) * len(arms), len(seeds) * 6
    cell = (fs.TEXTW - 0.55) / (nc + 0.4 * (len(seeds) - 1))
    fig = plt.figure(figsize=(fs.TEXTW, nr * cell + 0.32))
    left, top = 0.55 / fs.TEXTW, 1 - 0.2 / (nr * cell + 0.32)
    W = cell / fs.TEXTW
    H = cell / (nr * cell + 0.32)
    for oi, obj in enumerate(objs):
        for ai, arm in enumerate(arms):
            row = len(arms) * oi + ai
            y = top - (row + 1) * H - (0.06 * H if oi else 0) * oi
            for si, s in enumerate(seeds):
                r = next((r for r in rows if r["cond"] == cond and r["obj"] == obj
                          and r["arm"] == arm and r["seed"] == s), None)
                for vi in range(6):
                    x = left + (si * 6 + vi + 0.4 * si) * W
                    ax = fig.add_axes([x, y, W * 0.97, H * 0.97])
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    if row == 0:
                        ax.set_title(f"{azs[vi]}°", fontsize=6.5, pad=1.5)
                    if r is None:
                        ax.set_facecolor("#F2F2F2")
                        continue
                    ax.imshow(np.clip(np.asarray(r["views"][vi], float).reshape(IMG, IMG, 3), 0, 1),
                              interpolation="nearest")
                    if vi == 0:
                        tag = {"success": "S", "janus": "J", "wrong shape": "W"}.get(
                            r["outcome"], r["outcome"][0].upper())
                        ax.text(0.03, 0.97, tag, transform=ax.transAxes, ha="left",
                                va="top", fontsize=6, color="white", weight="bold",
                                bbox=dict(boxstyle="square,pad=0.15", lw=0,
                                          fc={"S": "#0072B2", "J": "#D55E00"}.get(tag, "#555555")))
            fig.text(left - 0.008, y + H / 2, f"{OBJ_NAME[obj]}\n{fs.ARM_LAB[arm]}",
                     ha="right", va="center", fontsize=7)
    for si, s in enumerate(seeds):
        x = left + (si * 6 + 3 + 0.4 * si) * W
        fig.text(x, 1 - 0.02 / (nr * cell + 0.32), f"Seed {s}", ha="center", va="top",
                 fontsize=7.5)
    save(fig, name)


def fig_sweep(S, W, name="final_sweep"):
    """Success and wrong-shape rate against the second-front strength w_J."""
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXTW, 1.95), sharey=True)
    for i, (ax, obj) in enumerate(zip(axes, MESH)):
        ws = sorted({k[3] for k in S if k[0] == "sweep" and k[1] == obj})
        for arm in MAIN_ARMS:
            pts = [(w, S[("sweep", obj, arm, w)]) for w in ws if ("sweep", obj, arm, w) in S]
            if not pts:
                continue
            x = np.array([w for w, _ in pts])
            succ = np.array([s["success"] / s["n"] for _, s in pts])
            ci = np.array([s["success_ci"] for _, s in pts]).T
            shape = np.array([s["outcomes"]["wrong shape"] / s["n"] for _, s in pts])
            ax.plot(x, succ, marker=fs.ARM_MARK[arm], color=fs.ARM_COL[arm], ms=4,
                    mec="white", mew=0.4, label=f"{fs.ARM_LAB[arm]}, success")
            ax.plot(x, shape, ls=(0, (3, 2)), marker=fs.ARM_MARK[arm], mfc="white",
                    color=fs.ARM_COL[arm], ms=3.5, lw=0.9,
                    label=f"{fs.ARM_LAB[arm]}, wrong shape")
        if W.get(obj) is not None:
            ax.axvline(W[obj], color="#999999", lw=0.7, ls=":")
        ax.set_xlabel(r"Second-front strength $w_{\mathrm{J}}$")
        ax.set_ylim(-0.03, 1.03)
        ax.yaxis.grid(True, color="#E3E3E3", lw=0.5)
        fs.panel_label(ax, f"({'ab'[i]}) {OBJ_NAME[obj]} ($n = 6$ per point)")
    axes[0].set_ylabel("Fraction of runs")
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.0)
    save(fig, name)


def fig_polar(rows, obj="dragon", seed=0, arms=MAIN_ARMS, name="final_polar"):
    """Top-down view of where the camera points over training for one
    object and seed: angle = camera azimuth (front at the top), radius =
    iteration, colour = noise level."""
    from matplotlib.lines import Line2D
    C_HI, C_LO = "#3B2A9E", "#E69F00"
    fig, axes = plt.subplots(1, len(arms), figsize=(0.62 * fs.TEXTW, 2.35),
                             subplot_kw=dict(projection="polar"))
    rng = np.random.default_rng(0)
    for i, (ax, arm) in enumerate(zip(axes, arms)):
        r = next((r for r in rows if r["cond"] == "main" and r["obj"] == obj
                  and r["arm"] == arm and r["seed"] == seed), None)
        if r is not None:
            az = AZIMUTHS[np.asarray(r["k"]) % 36].astype(float)
            it = np.arange(1, len(az) + 1)
            th = np.radians(az + rng.uniform(-3, 3, len(az)))
            tt = np.asarray(r["t"])
            ax.scatter(th, it, c=np.where(tt > 0.5, C_HI, C_LO), s=1.8,
                       linewidths=0, alpha=0.85, rasterized=True)
        ax.set_theta_zero_location("N")
        ax.set_rorigin(-350)
        ax.set_ylim(0, 1500)
        ax.set_yticks([500, 1000, 1500])
        ax.set_yticklabels([])
        ax.set_xticks(np.radians([0, 90, 180, 270]))
        ax.set_xticklabels(["Front, 0°", "+90°", "Back, 180°", "−90°"], fontsize=6.5)
        ax.tick_params(axis="x", pad=0)
        ax.grid(color="#DDDDDD", lw=0.5)
        for sp in ("polar", "inner"):
            ax.spines[sp].set_linewidth(0.5)
            ax.spines[sp].set_color("#999999")
        ax.set_title(f"({'ab'[i]}) {fs.ARM_LAB[arm]}", fontsize=8, pad=14)
    hs = [Line2D([], [], ls="", marker="o", ms=4, color=C_HI, label="$t > 0.5$ (noisy)"),
          Line2D([], [], ls="", marker="o", ms=4, color=C_LO, label=r"$t \leq 0.5$ (clean)")]
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.86, bottom=0.2, wspace=0.45)
    save(fig, name)

def fig_objects():
    """True views at 0, 90, 180 deg, the teacher's Janus guess for the back,
    and the earlier painted-face guess."""
    import assets
    from run import setup
    cam, T = setup()
    libs = {"head": {a: T.means[0.0][i] for i, a in enumerate(AZIMUTHS)}}
    for o in MESH:
        libs[o] = {a: v for (a, e), v in assets.library(cam.poses, o).items() if e == 0.0}
        libs[o + "_janus"] = {a: v for (a, e), v in
                              assets.library(cam.poses, o + "_janus").items() if e == 0.0}
    im = lambda v: np.clip(np.asarray(v).reshape(IMG, IMG, 3), 0, 1)
    heads = ["Front (0°)", "Side (90°)", "Back (180°)", "Janus guess\nfor the back"]
    fig, axes = plt.subplots(3, 4, figsize=(0.5 * fs.TEXTW, 0.39 * fs.TEXTW))
    for i, o in enumerate(OBJ):
        for j, a in enumerate((0.0, 90.0, -180.0)):
            axes[i, j].imshow(im(libs[o][a]), interpolation="nearest")
        if o == "head":
            axes[i, 3].imshow(im(libs[o][0.0]), interpolation="nearest")
        else:
            axes[i, 3].imshow(im(libs[o][0.0])[:, ::-1], interpolation="nearest")
        axes[i, 0].set_ylabel(OBJ_NAME[o], fontsize=8)
    for j, h in enumerate(heads):
        axes[0, j].set_title(h, fontsize=7, pad=2)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color("#BBBBBB")
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    save(fig, "objects")


# ---------------------------------------------------------------- numbers
CAP = {"head": "Head", "bunny": "Rabbit", "dragon": "Dragon"}
PRE = {"main": "", "paint": "Paint"}
FIELDS = ("N", "Succ", "Janus", "Shape", "Psnr", "Ps", "Pj", "Back", "Faces",
          "Ry", "Rpred", "PJtrue", "PJpred")


def validation(rows):
    out = {}
    for cond in ("main", "paint"):
        for obj in OBJ:
            for arm in ("information", "final", "anchor"):
                g = [r for r in rows if r["cond"] == cond and r["obj"] == obj and r["arm"] == arm]
                if not g:
                    continue
                pt = np.concatenate([r["pj_true"] for r in g])
                y = np.concatenate([r["y_obs"] for r in g])
                pp = np.concatenate([r["pj_pred"] for r in g])
                out[f"{cond}/{obj}/{arm}"] = dict(
                    r_y=float(np.corrcoef(y, pt)[0, 1]),
                    r_pred=float(np.corrcoef(pp, pt)[0, 1]),
                    mean_true=float(pt.mean()), mean_pred=float(pp.mean()))
    return out


def macros(S, V, W):
    out = []

    def m(name, val):
        out.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    for obj in MESH:
        m(CAP[obj] + "WJ", f"{W[obj]:g}" if W.get(obj) is not None else "--")
    for cond in ("main", "paint"):
        for obj in OBJ:
            for arm in ARMS:
                k = PRE[cond] + CAP[obj] + arm.capitalize()
                s = S.get((cond, obj, arm, None))
                if s is None:
                    for f in FIELDS:
                        m(k + f, "--")
                    continue
                n = s["n"]
                m(k + "N", n)
                m(k + "Succ", f"{s['success']}/{n}")
                m(k + "Janus", f"{s['janus']}/{n}")
                m(k + "Shape", f"{s['outcomes']['wrong shape']}/{n}")
                m(k + "Psnr", f"{s['psnr']:.1f}")
                m(k + "Ps", f"{s['p_success']:.2f}" if "p_success" in s else "--")
                m(k + "Pj", f"{s['p_janus']:.2f}" if "p_janus" in s else "--")
                m(k + "Back", f"{100 * s['back_frac']:.0f}\\%" if s["back_frac"] is not None else "25\\%")
                m(k + "Faces", f"{s['faces']:.1f}")
                v = V.get(f"{cond}/{obj}/{arm}", {})
                m(k + "Ry", f"{v['r_y']:.2f}" if v else "--")
                m(k + "Rpred", f"{v['r_pred']:.2f}" if v else "--")
                m(k + "PJtrue", f"{v['mean_true']:.2f}" if v else "--")
                m(k + "PJpred", f"{v['mean_pred']:.2f}" if v else "--")
    with open(os.path.join(RES, "final_numbers.tex"), "w") as f:
        f.write("% generated by code/analyze_final.py\n" + "\n".join(out) + "\n")


if __name__ == "__main__":
    rows, W = load()
    print("w_J chosen:", W)
    back_scores(rows)
    S = summarize(rows)
    for k in sorted(S, key=str):
        s = S[k]
        print(f"{str(k):45s} n={s['n']:2d} succ={s['success']:2d} janus={s['janus']:2d} "
              f"shape={s['outcomes']['wrong shape']} psnr={s['psnr']:.1f} "
              f"p_s={s.get('p_success', '-')} backfrac={s['back_frac']}")
    with open(os.path.join(RES, "final_summary.json"), "w") as f:
        json.dump({"/".join(map(str, k)): s for k, s in S.items()}, f, indent=1)
    w = lambda n, t: open(os.path.join(RES, n), "w").write(t)
    w("final_table.tex", tabular(S, "main", MAIN_ARMS, OBJ))
    w("appendix_table.tex", tabular(S, "main", ARMS, ["head"]))
    w("appendix_sweep_table.tex", sweep_tabular(S, W))
    w("appendix_paint_table.tex", tabular(S, "paint", ARMS, MESH, back=True))
    fig_outcomes(S)
    fig_outcomes(S, arms=ARMS, objs=["head"], name="app_outcomes")
    fig_sweep(S, W)
    fig_polar(rows)
    fig_qual(rows)
    fig_qual(rows, arms=("information", "final"), objs=["head"], name="app_qual")
    fig_qual(rows, cond="paint", arms=("vanilla", "final", "anchor"), objs=MESH,
             name="app_paint_qual")
    fig_objects()
    V = validation(rows)
    with open(os.path.join(RES, "final_validation.json"), "w") as f:
        json.dump(V, f, indent=1)
    macros(S, V, W)
    print("figures written")
