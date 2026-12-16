"""Replay the two-prompt and neural output-bias experiments from frozen scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dcsm_grid import LN2, bayes, checked_dcsm, checked_tracker, dcsm, max_dd, origin_dd

DEFAULT_MAIN = Path(__file__).resolve().parent.parent / "main"
TOL = 1e-8  # bit tolerance when counting threshold crossings


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_pairs(data):
    """Pair aligned and shifted passage scores with the same question-only scores."""
    records, aligned, shifted = [], [], []
    for i in range(32):
        file = f"q{i:02}.json"
        x = json.loads((data / "qa" / file).read_text(encoding="utf-8"))
        y = json.loads((data / "alternate" / file).read_text(encoding="utf-8"))
        k = (i // 16) * 16 + (i + 1) % 16
        expected = (i, k) if i < 16 else (k, i)
        require(x["id"] == y["id"] and (x["doc_index"], y["doc_index"]) == expected,
                f"Mismatched question or passage in {file}")
        scores = np.asarray([*x["gold_logs"], y["logq"]], dtype=float)
        require(scores.ndim == 2 and len(scores) == 3 and scores.shape[1] > 0
                and np.isfinite(scores).all() and scores.max() <= 1e-10,
                f"Invalid recorded answer log probabilities in {file}")
        p, q, alternate = scores
        own, other = (q, alternate) if i < 16 else (alternate, q)
        aligned.append(own - p)
        shifted.append(other - p)
        records.append(x)
    require(len({x["article"] for x in records}) == 32, "Repeated SQuAD article")
    ends = np.cumsum([len(x) for x in aligned])
    require(ends[15] == 76 and ends[-1] == 180, "Unexpected target counts")
    return records, ends, aligned, shifted


def assignment(aligned, shifted, start):
    """One-based cyclic start of a 16-question aligned interval."""
    return np.concatenate([a if (i - start) % 32 < 16 else s
                           for i, (a, s) in enumerate(zip(aligned, shifted), 1)])


def metrics(gain, ends):
    return dict(gain=gain[-1], prefix=max(0., -gain.min()), token_dd=max_dd(gain),
                answer_dd=max_dd(gain[np.r_[0, ends]]), origin_dd=origin_dd(gain, ends))


def direct_curves(z, ends):
    return {"Bayes": bayes(z), "token": dcsm(z), "answer": checked_dcsm(z, ends)}


def table1(records, ends, z):
    """Separate teacher-forced scores from the archived greedy generations."""
    cut = ends[15]
    curves = {"P": np.zeros(len(z) + 1), "Q": np.r_[0., z.cumsum()] / LN2,
              "Bayes": bayes(z), "Guard": dcsm(z)}
    rows = []
    for method, gain in curves.items():
        greedy = [item["output"][method] for item in records]
        require(all(0 <= o["f1"] <= 1 and o["em"] in (0, 1)
                    and 1 <= len(o["ids"]) == len(o["ratios"]) <= 12 for o in greedy),
                f"Invalid archived output for {method}")
        rows.append(dict(method="DCSM(Q)" if method == "Guard" else method,
                         gain_aligned=gain[cut], gain_shifted=gain[-1] - gain[cut],
                         token_dd=max_dd(gain), em_aligned=sum(o["em"] for o in greedy[:16]),
                         em_shifted=sum(o["em"] for o in greedy[16:]),
                         f1_percent=100 * np.mean([o["f1"] for o in greedy])))
    outputs = [record["output"] for record in records]
    require(all(o["Bayes"]["ids"] == o["Guard"]["ids"] for o in outputs),
            "Mixture generations differ")
    require(sum(o["P"]["ids"] == o["Guard"]["ids"] for o in outputs) == 31,
            "Reference and DCSM agreement differs from the recorded experiment")
    return rows


def table2(tracking):
    rows = []
    for method in dict.fromkeys(r["method"] for r in tracking):
        sample = [r for r in tracking if r["method"] == method]
        rows.append(dict(method=method,
                         **{key: np.median([r[key] for r in sample])
                            for key in ("gain", "token_dd", "origin_dd", "answer_dd")},
                         **{key + "_breaches": sum(r[key] > limit + TOL for r in sample)
                            for key, limit in (("prefix", 1), ("token_dd", 6),
                                               ("origin_dd", 6), ("answer_dd", 6))}))
    return rows


def qa_replays(data):
    records, ends, aligned, shifted = load_pairs(data)
    initial = assignment(aligned, shifted, 1)
    raw_grid, tracking = [], []
    for name, z in (("Aligned", np.concatenate(aligned)), ("Shifted", np.concatenate(shifted))):
        for label, gain in direct_curves(z, ends).items():
            raw_grid.append(dict(condition=name, system=label, **metrics(gain, ends)))

    for start in range(1, 33):
        z = assignment(aligned, shifted, start)
        tracker_z = checked_tracker(z, ends)
        q = direct_curves(z, ends)
        t = direct_curves(tracker_z, ends)
        for label, gain in q.items():
            raw_grid.append(dict(condition=f"Start{start:02}", system=label,
                                 **metrics(gain, ends)))
        curves = {"L(Q)": q["Bayes"], "DCSM(Q)": q["token"], "G(Q)": q["answer"],
                  "T": np.r_[0., tracker_z.cumsum()] / LN2,
                  "L(T)": t["Bayes"], "DCSM(T)": t["token"], "G(T)": t["answer"]}
        for name, gain in curves.items():
            tracking.append(dict(start=start, method=name, **metrics(gain, ends)))

    return {"table1": table1(records, ends, initial), "table2": table2(tracking),
            "llm_tracking": tracking, "qa_grid": raw_grid}


def bias_replays(data):
    with np.load(data / "neural.npz", allow_pickle=False) as scores:
        log_probs = scores["lp"]
        scales = scores["scales"]
        require(log_probs.shape == (32768, 5) and np.isfinite(log_probs).all()
                and log_probs.max() <= 1e-10, "Invalid 1.7B conditional log probabilities")
        np.testing.assert_array_equal(scales, [0., .125, .25, .5, 1.])
        with np.load(data / "trigram.npz", allow_pickle=False) as trigram:
            require(scores["sha"].item() == trigram["first_sha"].item(),
                    "Neural and count scores refer to different target sequences")
    grid, table, suffixes = [], [], []
    for col, scale in enumerate(scales[1:], 1):
        z = log_probs[:, col] - log_probs[:, 0]
        mixture = bayes(z)
        for spacing in (1, 8, 32, 128, 512, 8192, 32768):
            ends = np.arange(spacing, len(z) + 1, spacing)
            gain = checked_dcsm(z, ends)
            grid.append(dict(col=col, spacing=spacing, gain=gain[-1], token_dd=max_dd(gain),
                             checkpoint_dd=max_dd(gain[np.r_[0, ends]])))
            if spacing == 1:
                table.append(dict(scale=scale, proposal_gain=z.sum() / LN2,
                                  bayes_gain=mixture[-1], bayes_dd=max_dd(mixture),
                                  dcsm_gain=gain[-1], dcsm_dd=max_dd(gain)))
    for block in range(64):
        z = log_probs[512 * block:, 2] - log_probs[512 * block:, 0]
        mixture, protected = bayes(z), dcsm(z)
        suffixes.append(dict(first_block=block + 1, targets=len(z), bayes_gain=mixture[-1],
                             bayes_dd=max_dd(mixture), dcsm_gain=protected[-1],
                             dcsm_dd=max_dd(protected)))
    return {"table6": table, "llm_grid": grid, "bias_suffixes": suffixes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=DEFAULT_MAIN,
                        help="Directory containing data/ (default: sibling main/)")
    parser.add_argument("--output", type=Path, default=Path("replay_results"),
                        help="Directory for CSV tables and the vector figure")
    args = parser.parse_args()
    data = args.main / "data"
    results = {**qa_replays(data), **bias_replays(data)}
    from check_results import verify
    from qa_figure import plot
    verify(results)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        write_csv(args.output / f"{name}.csv", rows)
    plot(results["llm_tracking"], args.output / "qa.pdf")
    print(f"Verified the manuscript scores. Wrote {len(results)} CSVs and qa.pdf to {args.output}.")


if __name__ == "__main__":
    main()
