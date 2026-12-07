"""System diagram for the report (figs/system.png): one iteration of
DreamFusion with the camera planner. Two lanes, the sensor (DreamFusion's
teacher call) and the robot (the planner), with numbered steps that follow
Algorithm 1."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figs")
LOOP = os.path.join(FIG, "diagram")

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                     "mathtext.fontset": "cm"})
INK = "#1F2937"
MUTED = "#6B7280"
S_ACC, S_BG = "#B5482F", "#FBF1EC"          # sensor lane
R_ACC, R_BG = "#24704F", "#EBF5EF"          # robot lane
W, H = 16.0, 7.4                            # canvas units

fig = plt.figure(figsize=((W + 1.0) * 0.66, H * 0.66))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-1.0, W)
ax.set_ylim(0, H)
ax.axis("off")


def lane(y0, h, col, bg, title, sub):
    ax.add_patch(FancyBboxPatch((-0.85, y0), W + 0.7, h,
                                boxstyle="round,pad=0,rounding_size=0.25",
                                fc=bg, ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((-0.85, y0), 1.05, h,
                                boxstyle="round,pad=0,rounding_size=0.25",
                                fc=col, ec="none", zorder=0.5))
    ax.text(-0.45, y0 + h / 2, title, fontsize=12, weight="bold", color="white",
            rotation=90, ha="center", va="center", zorder=1)
    ax.text(-0.05, y0 + h / 2, sub, fontsize=8.5, color="white", rotation=90,
            ha="center", va="center", style="italic", zorder=1)


def card(x, y, w, h, title, lines, col, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=fill, ec=col, lw=1.8, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.5), w, 0.5,
                                boxstyle="round,pad=0,rounding_size=0.18",
                                fc=col, ec=col, lw=1.8, zorder=2))
    ax.add_patch(plt.Rectangle((x + 0.02, y + h - 0.5), w - 0.04, 0.22, fc=col,
                               ec="none", zorder=2))
    ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", fontsize=10.5,
            color="white", weight="bold", zorder=3)
    n = len(lines)
    top, bot = y + h - 0.6, y + 0.12
    for i, ln in enumerate(lines):
        yy = top - (i + 0.5) * (top - bot) / n
        ax.text(x + w / 2, yy, ln, ha="center", va="center", fontsize=10, color=INK,
                zorder=3)


def thumb(path, x, y, s, text, col):
    im = plt.imread(path)
    ax.imshow(im, extent=(x, x + s, y, y + s), zorder=3, interpolation="nearest")
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="none", ec=col, lw=1.6, zorder=4))
    ax.text(x + s / 2, y - 0.2, text, ha="center", va="top", fontsize=10, color=INK)


def badge(x, y, n, col):
    ax.add_patch(Circle((x, y), 0.21, fc=col, ec="white", lw=1.5, zorder=6))
    ax.text(x, y - 0.01, str(n), ha="center", va="center", fontsize=9.5, color="white",
            weight="bold", zorder=7)


def arrow(pts, col, lw=1.8):
    """Polyline with an arrow head at the end (right-angle connectors)."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=col, lw=lw, zorder=1.5, solid_capstyle="round",
            solid_joinstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3",
                                color=col, lw=lw, shrinkA=0, shrinkB=0), zorder=5)


def tag(x, y, s, col):
    ax.text(x, y, s, fontsize=9.5, color=col, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=6)


# ---- lanes -----------------------------------------------------------------
lane(3.85, 3.4, S_ACC, S_BG, "Sensor", "one teacher call")
lane(0.15, 3.45, R_ACC, R_BG, "Robot", "the camera planner")

# ---- sensor lane -----------------------------------------------------------
yi, s = 4.7, 1.85
thumb(os.path.join(LOOP, "anat_render.png"), 1.0, yi, s, r"render  $x = A(c)\,\theta$", S_ACC)
thumb(os.path.join(LOOP, "anat_noisy.png"), 3.95, yi, s,
      r"$z_t = \alpha_t x + \sigma_t \epsilon$", S_ACC)
card(6.55, yi - 0.05, 3.0, s + 0.1, "frozen teacher",
     ["sees $z_t$ and the view word", "(front / side / back),", "never the camera $c$"], S_ACC)
thumb(os.path.join(LOOP, "anat_guess.png"), 10.4, yi, s, r"guess  $\hat x_0$", S_ACC)
card(12.95, yi - 0.05, 2.65, s + 0.1, "SDS update",
     [r"$\theta \leftarrow \theta - \eta\,(x - \hat x_0)\,\dfrac{\partial x}{\partial \theta}$"],
     INK)

ym = yi + s / 2
arrow([(1.0 + s + 0.1, ym), (3.95 - 0.12, ym)], S_ACC)
tag((1.0 + s + 3.95) / 2 + 0.05, ym - 0.45, "noise\nlevel $t$", S_ACC)
arrow([(3.95 + s + 0.1, ym), (6.55 - 0.1, ym)], S_ACC)
arrow([(9.55 + 0.05, ym), (10.4 - 0.12, ym)], S_ACC)
arrow([(10.4 + s + 0.1, ym), (12.95 - 0.1, ym)], INK)
badge(1.0, yi + s, 2, S_ACC)
badge(6.55, yi + s + 0.05, 3, S_ACC)
badge(12.95, yi + s + 0.05, 4, INK)

# ---- robot lane ------------------------------------------------------------
yc, hc = 0.5, 2.15
card(0.75, yc + 0.55, 2.2, 1.05, "DreamGaussian", ["draws $t$"], MUTED)
card(3.55, yc, 3.6, hc, "planning rule",
     [r"$V(c \mid t) = (1 - P_J)\;\mathrm{EER}(c, t)$",
      r"$c \sim V(c \mid t)\,/\,\Sigma_{c'} V(c' \mid t)$",
      "over the 72 poses"], R_ACC)
card(7.75, yc, 3.75, hc, "two Bayes filters",
     [r"asset:  $J_i \leftarrow J_i + (1 - y_k)\,H_i(c_k)$",
      r"risk:  EKF on $\mathrm{logit}\,P_J$",
      r"$= a_s - b\,\ln(1 + K(c)/R(t))$"], R_ACC)
card(12.1, yc, 3.5, hc, "view classifier",
     [r"reads $\hat x_0$", r"$y_k$ = mass on views", r"$> 45^\circ$ from the camera"], R_ACC)

yr = yc + hc / 2
arrow([(2.95 + 0.05, yr), (3.55 - 0.1, yr)], MUTED)
arrow([(7.75 - 0.05, yr), (7.15 + 0.1, yr)], R_ACC)
arrow([(12.1 - 0.05, yr), (11.5 + 0.1, yr)], R_ACC)
badge(3.55, yc + hc, 1, R_ACC)
badge(7.75, yc + hc, 6, R_ACC)
badge(12.1, yc + hc, 5, R_ACC)

# ---- between lanes ---------------------------------------------------------
xg = 10.4 + s / 2                           # guess x0 -> classifier
arrow([(xg, yi - 0.55), (xg, 3.15), (13.85, 3.15), (13.85, yc + hc + 0.08)], R_ACC)
tag(12.2, 3.15, r"$\hat x_0$", R_ACC)
xr = 1.0 + s / 2                            # planning rule -> render: the camera
arrow([(5.35, yc + hc + 0.02), (5.35, 3.3), (xr, 3.3), (xr, yi - 0.55)], R_ACC)
tag(3.3, 3.3, r"camera $c_k$", R_ACC)

fig.savefig(os.path.join(FIG, "system.png"), dpi=240, bbox_inches="tight", pad_inches=0.04)
print("wrote figs/system.png")
