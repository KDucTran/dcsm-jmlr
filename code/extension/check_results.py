"""Regression checks against rounded manuscript values, separate from estimation."""
import numpy as np


def _check_table(rows, expected, columns):
    """Compare each reported column at its own reported precision."""
    if [r["method"] for r in rows] != list(expected):
        raise AssertionError("Unexpected predictor list")
    for col, (name, precision) in enumerate(columns):
        values = [round(float(r[name]), precision) for r in rows]
        np.testing.assert_array_equal(values, [x[col] for x in expected.values()],
                                      err_msg=f"Mismatch in {name}")


def verify(results):
    """Validate all displayed cells and the reported paired differences."""
    _check_table(results["table1"], {
        "P":       (0., 0., 0., 6, 4, 36.8),
        "Q":       (146.65, 0.75, 20.36, 11, 2, 49.0),
        "Bayes":   (145.65, 0.75, 20.36, 6, 4, 36.8),
        "DCSM(Q)": (145.00, 1.98, 6.00, 6, 4, 36.8),
    }, [("gain_aligned", 2), ("gain_shifted", 2), ("token_dd", 2),
        ("em_aligned", 0), ("em_shifted", 0), ("f1_percent", 1)])
    _check_table(results["table2"], {
        "L(Q)":    (181.91, 16.15, 11.87, 10.12, 0, 32, 21, 19),
        "DCSM(Q)": (181.14, 6.00, 4.29, 4.29, 0, 0, 0, 0),
        "G(Q)":    (181.65, 11.32, 5.97, 5.89, 0, 29, 0, 0),
        "T":       (186.59, 11.12, 4.04, 3.91, 3, 22, 0, 0),
        "L(T)":    (185.59, 9.86, 4.04, 3.91, 0, 22, 0, 0),
        "DCSM(T)": (184.81, 5.96, 3.22, 3.21, 0, 0, 0, 0),
        "G(T)":    (185.31, 9.86, 3.73, 3.62, 0, 22, 0, 0),
    }, [("gain", 2), ("token_dd", 2), ("origin_dd", 2), ("answer_dd", 2),
        ("prefix_breaches", 0), ("token_dd_breaches", 0), ("origin_dd_breaches", 0),
        ("answer_dd_breaches", 0)])

    tracking = results["llm_tracking"]

    def series(method, key="gain"):
        subset = [r for r in tracking if r["method"] == method]
        np.testing.assert_array_equal([r["start"] for r in subset], np.arange(1, 33))
        return np.array([r[key] for r in subset])

    gain = series("DCSM(T)") - series("DCSM(Q)")
    cost = series("L(T)") - series("DCSM(T)")
    np.testing.assert_array_equal([sum(gain > 1e-8), sum(cost > 1e-8)], [22, 32])
    np.testing.assert_array_equal(np.round([np.median(gain), np.median(cost)], 2),
                                  [4.53, 0.77])
    np.testing.assert_array_equal(np.flatnonzero(series("DCSM(Q)") - series("L(Q)") > 1e-8),
                                  [0])
    np.testing.assert_array_equal(np.round([series("G(Q)", "answer_dd")[0],
                                           series("G(Q)", "token_dd")[0],
                                           series("G(Q)", "token_dd").max()], 2),
                                  [5.97, 13.24, 18.32])
    for method in ("G(Q)", "G(T)", "DCSM(Q)", "DCSM(T)"):
        if series(method, "origin_dd").max() > 6 + 1e-8:
            raise AssertionError(f"{method} failed the protected-start guarantee")

    # The neural bias experiment has four settings and 64 candidate starts.
    rows = results["table6"]
    np.testing.assert_array_equal([r["scale"] for r in rows], [.125, .25, .5, 1.])
    keys = ("proposal_gain", "bayes_gain", "bayes_dd", "dcsm_gain", "dcsm_dd")
    np.testing.assert_array_equal(np.round([[r[k] for k in keys] for r in rows], 2), [
        [-1820.13, -1., 10.69, 3.64, 6.],
        [-6349.79, -1., 14.00, 6.92, 6.],
        [-21964.93, -1., 6.51, -.49, 6.],
        [-69808.60, -1., 2.98, -1., 2.98],
    ])
    grid = {r["spacing"]: r for r in results["llm_grid"] if r["col"] == 2}
    np.testing.assert_array_equal(np.round(
        [[grid[spacing][key] for key in ("gain", "token_dd", "checkpoint_dd")]
         for spacing in (1, 32, 512)], 2),
        [[6.92, 6., 6.], [6.75, 6.20, 6.], [-1., 14., 5.09]])
    starts = results["bias_suffixes"]
    np.testing.assert_array_equal([r["first_block"] for r in starts], np.arange(1, 65))
    np.testing.assert_array_equal([r["first_block"] for r in starts if r["dcsm_gain"] > 0], [1])
    np.testing.assert_array_equal([r["first_block"] for r in starts if r["bayes_dd"] > 6], [1])
