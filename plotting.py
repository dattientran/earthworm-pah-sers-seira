from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 7,
    "font.family": "Arial",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "mathtext.default": "regular",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
Path("figures").mkdir(exist_ok=True)


def label_panels(axes, letters):
    for ax, letter in zip(axes, letters):
        ax.text(0, 1.05, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
