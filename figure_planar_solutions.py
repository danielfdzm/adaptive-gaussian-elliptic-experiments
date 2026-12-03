"""Figure 2 compares the semilinear six-center solutions in Section 4.1.

Run python3 run_block_descent.py to generate block_descent_results.json, then
python3 figure_planar_solutions.py to regenerate paper-planar_solutions.pdf.
Requires NumPy, SciPy, Matplotlib, and pdfLaTeX with PGF and Latin Modern.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
import numpy as np

from blocks_plane import Problem2D, block_fields, is_pair, pair_centers
from figure_style import FIGURE_WIDTH, INK, apply_figure_style


HERE = Path(__file__).resolve().parent


def endpoint_comparison():
    results = HERE / "block_descent_results.json"
    if not results.is_file():
        raise SystemExit("Run python3 run_block_descent.py first to generate block_descent_results.json.")
    record = json.loads(results.read_text())
    runs = [r for r in record["runs"] if r["family"] == "P6" and r["lam"] == 1]
    controls = sorted((r for r in runs if r["method"] == "ordinary"),
                      key=lambda r: r["error"])
    control = controls[len(controls) // 2]  # Upper median, rank 26 among 50.
    adaptive = next(r for r in runs if r["idx"] == control["idx"] and r["method"] == "blocks")
    assert control["atoms"] == adaptive["atoms"]
    settings = record["settings"]["plane"]
    sigma = record["sigma"]["plane"]
    problem = Problem2D(sigma, control["lam"], control["atoms"], box=settings["box"],
                        pad=settings["pad"], nodes=settings["nodes"])
    axis = np.linspace(-6, 6, 401)
    x1, x2 = np.meshgrid(axis, axis)
    points = np.stack((x1.ravel(), x2.ravel()))
    reference = problem.target(points)[0].reshape(x1.shape)
    solutions, centers = [], []
    for run in (adaptive, control):
        blocks = [np.asarray(z) for z in run["blocks"]]
        fields = [block_fields(z, problem.x, sigma, jac=False) for z in blocks]
        values, gradients = zip(*fields)
        error = problem.rel_error(np.sum(values, axis=0), np.sum(gradients, axis=0))
        np.testing.assert_allclose(error, run["error"], rtol=1e-6, atol=1e-15)
        field = sum(block_fields(z, points, sigma, jac=False)[0] for z in blocks)
        solutions.append(field.reshape(x1.shape))
        centers.append(np.concatenate([pair_centers(z, sigma) if is_pair(z)
                                       else z[None, :2] for z in blocks]))
        print(f'{run["method"]}: target {run["idx"]}, {run["passes"]} passes, '
              f'e_H={error:.9g}, max plotted absolute error {np.max(abs(solutions[-1] - reference)):.4g}')
    return axis, reference, solutions, centers


def main():
    axis, reference, solutions, centers = endpoint_comparison()
    apply_figure_style()
    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.18))
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, .05),
                            left=.088, right=.858, bottom=.095, top=.93,
                            wspace=.15, hspace=.12)
    field_scale = Normalize(-1.1, 1.1)
    field_colors = LinearSegmentedColormap.from_list(
        "ochre_teal", ["#943800", "#df6905", "#ffbd68", "#fbfaf8",
                       "#75d8c9", "#039c91", "#00585e"], N=257)
    error_scale = LogNorm(1e-12, 2e-2, clip=True)
    half_pixel = (axis[1] - axis[0]) / 2
    extent = (axis[0] - half_pixel, axis[-1] + half_pixel) * 2
    for col, (solution, center, method) in enumerate(zip(
            solutions, centers, ("With block merging", "Without block merging"))):
        for row in (0, 1):
            ax = fig.add_subplot(grid[row, col])
            ax.spines[["top", "right"]].set_visible(True)
            if row == 0:
                field_image = ax.imshow(solution, origin="lower", extent=extent, cmap=field_colors,
                                        norm=field_scale, interpolation="bilinear")
                ax.contour(axis, axis, reference, levels=[-.6, -.3, .3, .6],
                           colors=INK, linewidths=.5,
                           linestyles=["dashed", "dashed", "solid", "solid"])
                ax.scatter(*center.T, s=8, facecolors="white", edgecolors=INK,
                           linewidths=.65, zorder=3)
                ax.set_title(method, fontsize=10, pad=5)
            else:
                error_image = ax.imshow(abs(solution - reference), origin="lower",
                                        extent=extent, norm=error_scale, cmap="plasma",
                                        interpolation="nearest")
                ax.set_xlabel(r"$x_1$", labelpad=1)
            if col == 0:
                ax.set_ylabel(r"$x_2$", labelpad=0)
            ax.set(xlim=(-6, 6), ylim=(-6, 6), xticks=(-4, 0, 4), yticks=(-4, 0, 4))
            ax.tick_params(labelbottom=row == 1, labelleft=col == 0, pad=2)
    for row, image, label, ticks in (
            (0, field_image, r"$v$", [-1, -.5, 0, .5, 1]),
            (1, error_image, r"$|v-u^\ast|$", [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2])):
        ax = fig.add_subplot(grid[row, 2])
        bar = fig.colorbar(image, cax=ax, ticks=ticks)
        bar.ax.minorticks_off()
        bar.ax.tick_params(pad=2)
        bar.set_label(label, labelpad=2)
    fig.savefig(HERE / "paper-planar_solutions.pdf", dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    main()
