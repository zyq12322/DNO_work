#!/usr/bin/env python3
"""Plot DNO order-convergence results from test_DNO_main.

The test writes RMSE and relative-L2 error for every (M, Mb) pair,
once with dealiasing and once without. Each Mb gets its own panel,
with the two dealiasing modes overlaid. The script writes
`dno_convergence_RMSE.png` and `dno_convergence_RelL2.png` into the output
directory (default: same as the data directory).
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def load_data(path: Path):
    data = np.loadtxt(path, comments="#")
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"unexpected data shape in {path}: {data.shape}")
    return data


def plot_metric(no_data, dl_data, col, ylabel, title, out_path: Path):
    m_vals = np.unique(no_data[:, 0])
    mb_vals = np.unique(no_data[:, 1])
    n_panels = len(mb_vals)
    n_cols = 4
    n_rows = int(np.ceil(n_panels / n_cols))

    all_vals = np.concatenate((no_data[:, col], dl_data[:, col]))
    all_vals = all_vals[all_vals > 0]
    y_min = 10.0 ** np.floor(np.log10(all_vals.min())) * 0.5
    y_max = 10.0 ** np.ceil(np.log10(all_vals.max()))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(14, 3.0 * n_rows + 0.8),
        sharex=True, sharey=True,
        dpi=160,
    )
    axes = np.atleast_1d(axes).ravel()

    color_off = "#d62728"
    color_on = "#1f77b4"

    for ax, mb in zip(axes, mb_vals):
        no_sel = no_data[no_data[:, 1] == mb]
        dl_sel = dl_data[dl_data[:, 1] == mb]
        no_sel = no_sel[np.argsort(no_sel[:, 0])]
        dl_sel = dl_sel[np.argsort(dl_sel[:, 0])]

        ax.plot(
            no_sel[:, 0], no_sel[:, col],
            color=color_off, ls="--", marker="s", ms=3.5, lw=1.3,
            label="Dealiasing off",
        )
        ax.plot(
            dl_sel[:, 0], dl_sel[:, col],
            color=color_on, ls="-", marker="o", ms=3.5, lw=1.3,
            label="Dealiasing on",
        )

        ax.set_yscale("log")
        ax.set_ylim(y_min, y_max)
        ax.set_xlim(m_vals.min() - 0.5, m_vals.max() + 0.5)
        ticks = np.linspace(m_vals.min(), m_vals.max(), 4)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{int(round(v))}" for v in ticks])
        ax.set_title(f"Mb = {int(mb)}", fontsize=10)
        ax.grid(True, which="major", ls=":", lw=0.6, alpha=0.6)
        ax.tick_params(labelsize=8, labelbottom=True)

    for ax in axes[n_panels:]:
        ax.set_visible(False)

    handles = [
        Line2D([0], [0], color=color_off, ls="--", marker="s",
               ms=4, label="Dealiasing off"),
        Line2D([0], [0], color=color_on, ls="-", marker="o",
               ms=4, label="Dealiasing on"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(title, fontsize=14, y=0.985)
    fig.supxlabel("Free-surface order M", fontsize=11)
    fig.supylabel(ylabel, fontsize=11)
    fig.subplots_adjust(
        top=0.90, bottom=0.08, left=0.07, right=0.99,
        hspace=0.35, wspace=0.16,
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path,
        default=here / "results" / "dno_convergence",
        help="directory with the two dno_error_results files",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="figure output directory (default: same as data-dir)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir or data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    no_data = load_data(data_dir / "dno_error_results_non_dealiased.txt")
    dl_data = load_data(data_dir / "dno_error_results_dealiased.txt")

    if not np.array_equal(no_data[:, :2], dl_data[:, :2]):
        raise ValueError("the two files do not have the same (M, Mb) grid")

    plot_metric(
        no_data, dl_data, 2,
        "RMSE",
        "DNO operator convergence: RMSE vs free-surface order M "
        "(N=64, Airy wave)",
        out_dir / "dno_convergence_RMSE.png",
    )
    plot_metric(
        no_data, dl_data, 3,
        "Relative L2 error",
        "DNO operator convergence: relative L2 error vs free-surface order M "
        "(N=64, Airy wave)",
        out_dir / "dno_convergence_RelL2.png",
    )


if __name__ == "__main__":
    main()
