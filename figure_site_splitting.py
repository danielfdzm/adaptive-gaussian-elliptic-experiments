"""Plot the local fits and the two-site opening program from Section 4.2.

Run python3 figure_site_splitting.py with mpmath, NumPy, SciPy, matplotlib
and pdfLaTeX with PGF and Latin Modern.
"""

from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import mpmath as mp
import numpy as np

from check_release import four_center_problem
from check_two_site_release import two_site_problem
from figure_style import BLUE, FIGURE_WIDTH, INK, RED, RED_DASHES, apply_figure_style


def plot_single_site(ax):
    with mp.workdps(85):
        _, _, fit_at = four_center_problem()
        epsilons = ["0.0001", "0.0004", "0.001", "0.0025", "0.005", "0.0075", "0.01"]
        gaps = []
        for value in epsilons:
            epsilon = mp.mpf(value)
            ratio, _ = fit_at(epsilon, 3)
            gaps.append(float(ratio * mp.sqrt(8 * epsilon / 3)))

    # Positions relative to the mean of all four centers (multiplicities 3 and 1).
    gap = np.asarray(gaps)
    epsilon = np.asarray(epsilons, dtype=float)
    curve_x = np.linspace(0, 0.1, 240)**2
    leading_gap = np.sqrt(8 * curve_x / 3)
    ax.axhline(0, color="#d8d8d8", linewidth=0.6, zorder=0)
    legend_handles = []
    for offset, color, marker, style, label in [
            (-0.25, BLUE, "s", "-", "triple site"),
            (0.75, RED, "o", RED_DASHES, "single center")]:
        ax.plot(curve_x, offset * leading_gap, color=color, linestyle=style,
                linewidth=1.5, zorder=1)
        ax.plot(epsilon, offset * gap, linestyle="none", marker=marker,
                markerfacecolor="white", markeredgecolor=color,
                markersize=4.6, markeredgewidth=1.05, zorder=2)
        legend_handles.append(Line2D([], [], color=color, linestyle=style, linewidth=1.5,
                                     marker=marker, markersize=4.6, markerfacecolor="white",
                                     markeredgewidth=1.05, label=label))
    ax.plot(0, 0, marker="o", markersize=3.2, color=INK)
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncols=2, frameon=False, handlelength=1.45, columnspacing=0.7,
              handletextpad=0.4, borderaxespad=0)
    ax.set(xlim=(-0.00045, 0.01045), ylim=(-0.053, 0.137),
           xlabel=r"load perturbation $\varepsilon$", ylabel="offset from mean")
    ax.set_xticks([0, 0.005, 0.01], ["0", "0.005", "0.01"])
    ax.set_yticks([-0.05, 0, 0.05, 0.1], [r"$-0.05$", "0", "0.05", "0.10"])


def plot_two_sites(ax):
    with mp.workdps(60):
        gram, load, independent, fit_at = two_site_problem()
        result = fit_at(mp.mpf("0.0001"))
        if not result.success:
            raise RuntimeError(result.message)
        coupled = np.array(gram.tolist(), dtype=float)
        direction = np.array(list(load), dtype=float)
    left_fit, right_fit = result.x[2:]

    left = np.linspace(0, 1.85, 240)
    right = np.linspace(0, 0.92, 180)
    x, y = np.meshgrid(left, right)
    objective = (0.5 * (coupled[0, 0] * x**2 + 2 * coupled[0, 1] * x*y
                        + coupled[1, 1] * y**2) - direction[0] * x - direction[1] * y)
    optimum = 0.5 * coupled[0, 0] - direction[0]  # value at r = (1,0)
    excess = (objective - optimum) / coupled[0, 0]
    levels = [0.0, 0.035, 0.10, 0.21, 0.36, 0.55, 0.80, 1.05, 1.40]
    shades = LinearSegmentedColormap.from_list("opening", ["#ACD2D0", "#FFFFFF"])
    ax.contourf(x, y, excess, levels=levels, cmap=shades, extend="max")
    ax.contour(x, y, excess, levels=levels[1:], colors="#719B9E", linewidths=0.55)
    ax.plot(left_fit, right_fit, linestyle="none", marker="o", markersize=6,
            markeredgewidth=0.8, markeredgecolor="white", markerfacecolor=BLUE,
            clip_on=False, zorder=4, label="fitted")
    ax.plot(*independent, linestyle="none", marker="D", markersize=5.3,
            markeredgewidth=1.1, markeredgecolor=RED, markerfacecolor="white",
            zorder=3, label="uncoupled")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False,
              handlelength=1, columnspacing=0.7, handletextpad=0.35, borderaxespad=0)
    ax.set(xlim=(0, left[-1]), ylim=(0, right[-1]),
           xlabel=r"left opening $q_1/\varepsilon$", ylabel=r"right opening $q_2/\varepsilon$")
    ax.set_xticks([0, 0.5, 1.0, 1.5], ["0", "0.5", "1", "1.5"])
    ax.set_yticks([0, 0.25, 0.5, 0.75], ["0", "0.25", "0.5", "0.75"])
    print(f"Two-site fit q/epsilon = ({left_fit:.5f}, {right_fit:.5f})")


def main():
    apply_figure_style()
    fig, (single, double) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.05), layout="constrained")
    for ax in (single, double):
        ax.spines[["top", "right"]].set_visible(False)
    plot_single_site(single)
    plot_two_sites(double)
    destination = Path(__file__).with_name("paper-site_splitting.pdf")
    fig.savefig(destination)
    plt.close(fig)
    print("Wrote", destination)


if __name__ == "__main__":
    main()
