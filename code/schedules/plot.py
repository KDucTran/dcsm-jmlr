"""Reproduce the two analyses of starting-point budgets in Figure 2."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
NAVY = "#173a56"
RED = "#aa3c17"
TEAL = "#007c70"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot(folder, output):
    paths = read(folder / "limits.csv")
    points = read(folder / "placement.csv")
    limits = ("6", "7", "8", "10", "12", "inf")
    gains = np.asarray([[float(r["gain"]) for r in paths if r["policy"] == k] for k in limits])
    relative = gains - gains[0]
    assert relative.shape == (6, 32)
    assert (relative[2] > 1e-8).sum() == 31
    assert np.isclose(np.median(relative[2]), .38, atol=.005)
    x, y = [np.array([float(r[k]) for r in points]) for k in ("from_answer", "delayed_from_answer")]
    over = y > 6.+1e-8
    np.testing.assert_array_equal(np.flatnonzero(over)+1, [4, 30])
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10.7,
                          "pdf.fonttype":42, "axes.spines.right":False, "axes.spines.top":False,
                          "axes.edgecolor":"#6d8392", "axes.labelcolor":NAVY, "xtick.color":NAVY,
                          "ytick.color":NAVY, "text.color":NAVY, "axes.axisbelow":True,
                          "axes.titleweight":"bold", "axes.titlecolor":NAVY, "axes.titlesize":11.2})
    fig, (a, b) = plt.subplots(1,2,figsize=(7.1,2.77),gridspec_kw={"wspace":.43})
    for ax in (a, b):
        ax.grid(axis="y", color="#d9e3ea", lw=.55)
        ax.tick_params(length=2.2)
    a.set_title("A   Interior limit", loc="left", pad=8)
    a.plot(relative[:, 1:], color="#aac3cf", lw=.75, alpha=.70)
    a.plot(relative[:, 0], color=RED, marker="D", markersize=3.0, lw=1.3)
    a.plot(np.median(relative, axis=1), color=TEAL, marker="o", markersize=4, lw=1.7)
    a.axhline(0, color=NAVY, lw=.6)
    a.set_xticks(range(len(limits)), [*limits[:-1], r"$\infty$"])
    a.set_xlabel("Interior limit (bits)")
    a.set_ylabel("Change in gain (bits)")
    a.set_yticks([-1,-.5,0,.5,1.])
    b.set_title("B   Delayed protection", loc="left", pad=8)
    b.set_xlabel("On time (bits)")
    b.set_ylabel("One token later (bits)")
    b.set_xlim(-.15,7.95)
    b.set_ylim(-.15,7.95)
    b.set_xticks([0,2,4,6])
    b.set_yticks([0,2,4,6])
    b.plot([0,7.8],[0,7.8], color="#88a4b5", lw=.8)
    b.axhline(6, color=NAVY, lw=.8, ls="--")
    b.scatter(x[~over], y[~over], s=18, c=TEAL, alpha=.75, edgecolors="white", linewidths=.35)
    b.scatter(x[over], y[over], s=28, c=RED, marker="D")
    for i, dy in [(3,7),(29,4)]:
        b.annotate("j = "+str(i+1), (x[i],y[i]), xytext=(-12,dy),
                   textcoords="offset points", ha="right", va="center", color=RED)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=.06,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE)
    cli.add_argument("--output", type=Path, default=HERE / "budgets.pdf")
    args = cli.parse_args()
    plot(args.folder, args.output)
