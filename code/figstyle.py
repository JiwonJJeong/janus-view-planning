"""Publication (IEEE) style for every report figure: Times text and math,
8 pt labels, thin axes, inward ticks, no frames, colour-blind-safe colours
(Okabe-Ito). Figures are sized to the 6.5 in text width."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTW = 6.5          # inches, single-column text width (1 in margins)

ARM_COL = {"vanilla": "#7A7A7A", "anchor": "#0072B2", "final": "#E69F00",
           "information": "#009E73"}
ARM_LAB = {"vanilla": "Vanilla", "anchor": "Anchored", "final": "Greedy, render risk",
           "information": "Greedy, camera risk"}
ARM_MARK = {"vanilla": "o", "anchor": "s", "final": "^", "information": "D"}


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def panel_label(ax, s):
    """'(a) Head' under-title in IEEE style, left aligned."""
    ax.set_title(s, loc="left", fontsize=8, pad=3)
