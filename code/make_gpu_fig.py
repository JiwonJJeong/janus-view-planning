"""Appendix figures for the GPU runs with Stable Diffusion 1.5 as the teacher
(cluster/corgi_gpu.py, results/corgi/s*/): final assets at six azimuths and
CLIP's front probability around the turntable.

Each turntable GIF frame i shows vanilla (left) and the anchored planner
(right) at azimuth AZ[(i + 18) % 36], AZ = -180, -170, ..., 170."""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import figstyle as fs

fs.apply()
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "corgi")
FIG = os.path.join(HERE, "..", "figs")
SEEDS = (0, 1, 2)
FRAMES = (0, 6, 12, 18, 24, 30)                    # 0, 60, 120, 180, -120, -60 deg
AZ_LAB = ("0°", "60°", "120°", "180°", "−120°", "−60°")
AZ = np.arange(-180, 180, 10)
POL = (("vanilla", "Vanilla"), ("planner", "Anchored"))


def frames(seed):
    im = Image.open(os.path.join(RES, f"s{seed}", f"turntable_s{seed}.gif"))
    out = []
    for k in FRAMES:
        im.seek(k)
        a = np.asarray(im.convert("RGB"))
        h = a.shape[1] // 2
        out.append((a[:, :h], a[:, h:]))
    return out


def summary(seed):
    return json.load(open(os.path.join(RES, f"s{seed}", "summary.json")))


def fig_qual():
    nr = len(SEEDS) * 2
    fig, axes = plt.subplots(nr, 6, figsize=(0.62 * fs.TEXTW, nr * 0.62 * fs.TEXTW / 6 + 0.2))
    for si, s in enumerate(SEEDS):
        fr = frames(s)
        lab = summary(s)
        for pi, (key, name) in enumerate(POL):
            row = 2 * si + pi
            for j in range(6):
                ax = axes[row, j]
                ax.imshow(fr[j][pi])
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if row == 0:
                    ax.set_title(AZ_LAB[j], fontsize=7, pad=2)
            out = lab[f"{key}_s{s}"]["label"].capitalize()
            axes[row, 0].set_ylabel(f"Seed {s}\n{name}", fontsize=7, rotation=0,
                                    ha="right", va="center", labelpad=4)
            axes[row, 5].text(1.04, 0.5, out, transform=axes[row, 5].transAxes,
                              fontsize=6.5, ha="left", va="center", color="#444444")
    fig.subplots_adjust(wspace=0.03, hspace=0.04, left=0.17, right=0.86, top=0.95, bottom=0.01)
    fig.savefig(os.path.join(FIG, "app_gpu_qual.pdf"))
    fig.savefig(os.path.join(FIG, "app_gpu_qual.png"), dpi=200)
    plt.close(fig)


def fig_pfront():
    fig, ax = plt.subplots(figsize=(0.62 * fs.TEXTW, 1.9))
    col = {"vanilla": fs.ARM_COL["vanilla"], "planner": fs.ARM_COL["anchor"]}
    for key, name in POL:
        P = np.array([summary(s)[f"{key}_s{s}"]["p_front"] for s in SEEDS])
        for p in P:
            ax.plot(AZ, p, color=col[key], lw=0.5, alpha=0.35)
        ax.plot(AZ, P.mean(0), color=col[key], lw=1.4,
                marker=fs.ARM_MARK["vanilla" if key == "vanilla" else "anchor"], ms=2.5,
                label=f"{name} (mean of {len(SEEDS)} seeds)")
    ax.axhline(0.5, color="#999999", lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(-180, 170)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("CLIP $p$(front)")
    ax.yaxis.grid(True, color="#E3E3E3", lw=0.5)
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "app_gpu_pfront.pdf"))
    fig.savefig(os.path.join(FIG, "app_gpu_pfront.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_qual()
    fig_pfront()
    for s in SEEDS:
        d = summary(s)
        print(s, {k: (v["label"], round(v["p_front_back"], 2)) for k, v in d.items()})
