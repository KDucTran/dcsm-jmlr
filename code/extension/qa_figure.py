"""Recreate Figure 1 from the 32 paired assignment replays."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NAVY, RED, TEAL = "#173a56", "#aa3c17", "#007c70"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.7, "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#6d8392",
    "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
    "text.color": NAVY, "legend.frameon": False, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlecolor": NAVY,
    "axes.titlesize": 11.2, "lines.markersize": 3.3,
}


def plot(rows, output):
    """Write the two panels as one vector figure."""
    def column(method, key):
        selected = sorted((r for r in rows if r["method"] == method),
                          key=lambda r: int(r["start"]))
        return np.array([float(r[key]) for r in selected])

    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.77),
                                          gridspec_kw={"wspace": .39})
        x = np.arange(1, 33)
        for ax in (left, right):
            ax.set_xlim(.4, 32.6)
            ax.set_xticks([1, 8, 16, 24, 32])
            ax.set_xlabel("Start position (cyclic)")
            ax.grid(axis="y", color="#d9e3ea", lw=.55)
            ax.tick_params(length=2.2)
        left.set_title("A   Token drawdown", loc="left", pad=8)
        left.set_ylim(-.5, 35)
        left.set_yticks([0, 6, 12, 18, 24, 30])
        left.set_ylabel("Drawdown (bits)")
        for method, color, label, marker in [
            ("L(Q)", RED, "Bayes", "o"), ("G(Q)", NAVY, "Answer", "^"),
            ("DCSM(Q)", TEAL, "Token", "s"),
        ]:
            left.plot(x, column(method, "token_dd"), color=color, marker=marker,
                      lw=1.1, label=label, markersize=3.)
        left.axhline(6, color="#283136", ls="--", lw=.65)
        left.legend(loc="upper center", bbox_to_anchor=(.50, -.27), ncol=3,
                    fontsize=10.5, handlelength=.78, handletextpad=.26, columnspacing=.60)
        right.set_title("B   Switching the proposal", loc="left", pad=8)
        y = column("DCSM(T)", "gain") - column("DCSM(Q)", "gain")
        right.set_ylabel("Gain difference (bits)")
        right.set_ylim(-3, 13)
        right.set_yticks([-2, 0, 4, 8, 12])
        right.bar(x, y, color=[TEAL if v > 0 else RED for v in y], width=.78)
        right.axhline(0, color="#283136", lw=.8)
        right.text(.5, -.395, "Token DCSM for both", transform=right.transAxes,
                   ha="center", fontsize=10.5)
        fig.savefig(output, bbox_inches="tight", pad_inches=.05,
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
