"""Shared Matplotlib settings for the manuscript's numerical figures."""

import matplotlib as mpl


FIGURE_WIDTH = 5.125  # SIAM final text width in inches.
INK, MUTED = "#191919", "#666666"
BLUE, RED = "#0000FF", "#FF0000"
RED_DASHES = (0, (4, 2))


def apply_figure_style():
    mpl.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\pagestyle{empty}",
        "font.family": "serif",
        "font.size": 10,
        "axes.formatter.use_mathtext": True,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
    })
