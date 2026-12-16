"""Variable limits, the checkpoint identity and bounded drawdown on SQuAD.

Only paired, teacher-forced scores are rearranged. Greedy continuations are
read as recorded and used solely for the initial assignment.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from dcsm import DCSM, LN2, envelope

HERE = Path(__file__).resolve().parent
LIMITS = (6., 7., 8., 10., 12., np.inf)


def load_pairs(folder):
    pairs, generated = [], []
    for i in range(32):
        file = f"q{i:02}.json"
        base = json.loads((folder / "qa" / file).read_text())
        other = json.loads((folder / "alternate" / file).read_text())
        assert base["id"] == other["id"]
        scores = {base["doc_index"]: base["gold_logs"][1], other["doc_index"]: other["logq"]}
        j = i // 16 * 16 + (i + 1) % 16
        assert set(scores) == {i, j}
        pairs.append(np.column_stack([base["gold_logs"][0], scores[i], scores[j]]))
        greedy = base["output"]
        assert greedy["Bayes"]["ids"] == greedy["Guard"]["ids"]
        np.testing.assert_allclose(greedy["Bayes"]["ratios"], greedy["Guard"]["ratios"],
                                   rtol=0., atol=1e-12)
        generated.extend(greedy["Bayes"]["ratios"])
    return pairs, np.asarray(generated)


def observe(p, q, ends, inner):
    """Update after observing each target, including the end markers."""
    budget = np.where(ends, 6., inner)
    state = DCSM(prefix_bits=1.)
    gain = np.r_[0., [state.observe(a, b, next_bits=d) for a, b, d in zip(p, q, budget)]]
    proposal = (q - p).sum() / LN2
    bound, _ = envelope(np.r_[1., budget[:-1]], proposal)
    assert gain[-1] >= bound - 1e-9
    return gain, bound


def metrics(g, boundaries):
    token = np.maximum.accumulate(g) - g
    from_end = np.maximum.accumulate(np.where(boundaries, g, -np.inf)) - g
    return dict(gain=g[-1], prefix=max(0., -g.min()), token_dd=token.max(),
                origin_dd=from_end.max(), answer_dd=from_end[boundaries].max())


def check_identity(log_u, gain, boundaries, protected):
    # All entries include time zero. An answer can still be in progress.
    log_v = np.maximum.accumulate(np.where(boundaries, log_u, -np.inf))
    log_alpha = -np.logaddexp(0., log_v)  # c = 1/2
    if protected:
        log_alpha = np.maximum(log_alpha, -6. * LN2)
    with np.errstate(divide="ignore"):
        predicted = -np.minimum(0., np.logaddexp(log_alpha,
                      np.log(-np.expm1(log_alpha)) + log_u - log_v)) / LN2
    measured = np.maximum(0., np.maximum.accumulate(
                np.where(boundaries, gain, -np.inf)) - gain)
    np.testing.assert_allclose(predicted, measured, atol=1e-10, rtol=0.)
    return np.max(np.abs(predicted - measured))


def run(data, output):
    pairs, generated = load_pairs(data)
    marks = np.zeros(sum(map(len, pairs)), dtype=bool)
    marks[np.cumsum(list(map(len, pairs))) - 1] = True
    boundaries = np.r_[True, marks]
    assert len(generated) == 146 and len(marks) == 180
    greedy_peak = np.max(np.cumsum(generated)) / LN2
    assert greedy_peak < np.log2(63.)  # floor never moves
    print(f"Generated history: {len(generated)} tokens, max log2 U after time zero {greedy_peak:.8f}")
    results, matched = [], []
    # Move the 31 interior end-marker commitments one token to the right.
    # An assignment after the final observation is irrelevant to its score.
    delayed = np.r_[False, marks[:-1]]
    assert delayed[:-1].sum() == marks[:-1].sum() == 31
    error = 0.
    p = np.concatenate([a[:, 0] for a in pairs])
    for j in range(len(pairs)):
        q = np.concatenate([a[:, 1 if (i - j) % 32 < 16 else 2] for i, a in enumerate(pairs)])
        log_u = np.r_[0., (q-p).cumsum()]
        bayes = np.logaddexp(0., log_u) / LN2 - 1.
        error = max(error, check_identity(log_u, bayes, boundaries, False))
        results.append(dict(start=j+1, policy="Bayes", **metrics(bayes, boundaries), bound=""))
        for cap in LIMITS:
            g, b = observe(p, q, marks, cap)
            m = metrics(g, boundaries)
            assert m["origin_dd"] <= 6.+1e-9 and m["token_dd"] <= cap+1e-9
            assert m["prefix"] <= 1.+1e-9
            if cap == 8.:
                alt, other_bound = observe(p, q, delayed, cap)
                assert abs(other_bound-b) < 1e-10
                moved = metrics(alt, np.r_[True, delayed])
                assert moved["origin_dd"] <= 6.+1e-9 and moved["token_dd"] <= 8.+1e-9
                matched.append(dict(start=j+1, bound=b, delayed_bound=other_bound,
                                    gain=g[-1], delayed_gain=alt[-1], delta=alt[-1]-g[-1],
                                    from_answer=m["origin_dd"],
                                    delayed_from_answer=metrics(alt, boundaries)["origin_dd"],
                                    delayed_from_protected=moved["origin_dd"]))
            if np.isinf(cap):
                error = max(error, check_identity(log_u, g, boundaries, True))
            results.append(dict(start=j+1, policy=f"{cap:g}", **m, bound=b))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.with_name("placement.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=matched[0])
        writer.writeheader()
        writer.writerows(matched)
    delta = np.array([m["delta"] for m in matched])
    print("Moving 31 starts by one token: gains min, median, max", np.quantile(delta,[0,.5,1]))
    print("Increases, decreases, losses over 6 from original boundaries:",
          sum(delta>1e-9), sum(delta < -1e-9),
          sum(m["delayed_from_answer"]>6.+1e-9 for m in matched))
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(f"Maximum boundary identity error {error:.3g} bits")
    print("Limits     median gain   token DD   origin DD   answer DD    max token DD")
    for policy in dict.fromkeys(r["policy"] for r in results):
        rows = [r for r in results if r["policy"] == policy]
        cols = np.array([[r[k] for k in ("gain", "token_dd", "origin_dd", "answer_dd")] for r in rows])
        print(f"{policy:6s}    ", "   ".join(f"{n:9.4f}" for n in np.median(cols, axis=0)),
              f"      {cols[:,1].max():9.4f}")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE.parent / "main" / "data")
    cli.add_argument("--output", type=Path, default=HERE / "limits.csv")
    args = cli.parse_args()
    run(args.data, args.output)
