"""Figure 1: one target of family L3 (linear model), Algorithm 3.1 and its singleton-only control.

Run  python3 figure_block_descent.py  to regenerate paper-block_descent.pdf (about 20 s).
Requires NumPy, SciPy, matplotlib and pdfLaTeX with PGF and Latin Modern.
"""
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np

import blocks_line as bl
from figure_style import BLUE, RED, RED_DASHES, FIGURE_WIDTH, apply_figure_style
from run_block_descent import SETTINGS as S, SIGMA_LINE, draw


def traces(index=0):
    atoms, P = draw("L3", index)
    c = S["line"]
    prob = bl.Problem(SIGMA_LINE, 0.0, atoms, box=c["box"], pad=c["pad"], nodes=c["nodes"])
    geom = bl.Geometry(box=c["box"], spread=S["spread"], mbound=S["mbound"], unit_e=c["unit_e"] + (1.0,),
                       unit_m=c["unit_m"], unit_mu=c["unit_mu"])
    kw = dict(P=P, rho=S["rho_over_sigma"] * SIGMA_LINE, tol=S["tol"], alpha0=S["alpha0"], dec=S["dec"],
              shrink=S["shrink"], varsigma=S["varsigma"], trace_every=1)
    blocks = bl.run(prob, geom, rmax=c["rmax"], max_steps=S["passes"]["blocks"], **kw)
    ordinary = bl.run(prob, geom, rmax=1, max_steps=S["passes"]["ordinary_line"], **kw)
    amp = abs(atoms[0][0])
    tb = np.array([(t[0], t[1], t[4] / amp) for t in blocks["trace"]])
    to = np.array([(t[0], t[1], t[5] / amp) for t in ordinary["trace"]])
    return tb, to


def main():
    tb, to = traces()
    apply_figure_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.05), constrained_layout=True)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(1, 5000)
        ax.set_xlabel("passes")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    a, b = axes
    a.plot(tb[:, 0], tb[:, 1], color=BLUE, linewidth=1.5, label="Algorithm 3.1", zorder=3)
    a.plot(to[:, 0], to[:, 1], color=RED, linewidth=1.5, linestyle=RED_DASHES, label="singleton-only control")
    a.set_yscale("log")
    a.set_ylim(1e-10, 3)
    a.set_yticks([1e-9, 1e-6, 1e-3, 1])
    a.set_ylabel(r"relative $H^1$ error $e_H$")
    b.plot(tb[:, 0], tb[:, 2], color=BLUE, linewidth=1.5, zorder=3)
    b.plot(to[:, 0], to[:, 2], color=RED, linewidth=1.5, linestyle=RED_DASHES)
    b.set_ylim(0, 6.2)
    b.set_ylabel("weight norm")
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False, handlelength=2.6)
    out = Path(__file__).with_name("paper-block_descent.pdf")
    fig.savefig(out)
    print("wrote", out, "| Algorithm 3.1: %d passes, final e_H %.1e | singleton-only control: %d passes, final e_H %.1e, weight/amplitude %.2f"
          % (tb[-1, 0], tb[-1, 1], to[-1, 0], to[-1, 1], to[-1, 2]))


if __name__ == "__main__":
    main()
