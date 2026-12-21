"""Experiment 9: is the cross-family robustness difference real, or is it noise?

Why this exists
---------------
The headline E5 result is deterministic and can be quoted exactly. The CROSS-FAMILY
result cannot. Adversarial training was done on PGD, a gradient attack, and the honest
test of generalisation is HopSkipJump, which is decision-based. Two consecutive runs of
that comparison gave opposite answers:

    run A   baseline recall 0.117   defended recall 0.350   (defense looks better)
    run B   baseline recall 0.300   defended recall 0.083   (defense looks worse)

ART exposes no seed for HopSkipJump's internal random directions, and the comparison ran
on 60 rows. A single run therefore cannot support a claim in either direction, so this
script runs the comparison across several seeds and reports the spread.

Design
------
Paired: both models are attacked on the SAME rows with the same budget inside one seed,
so the difference per seed is not confounded by which rows were drawn. The statistic of
interest is the per-seed difference (defended recall - baseline recall). The conclusion
is read off the sign of that difference across seeds: if it changes sign, the honest
answer is "not measurable at this sample size", and that is what gets written down.

    python blue/soar/experiment_cross_family.py --seeds 5 --rows 60
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import adversarial_art as art

REPORT = Path("blue/soar/reports/e9_cross_family_stability.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--rows", type=int, default=60)
    parser.add_argument("--max-iter", type=int, default=5)
    parser.add_argument("--max-eval", type=int, default=250)
    parser.add_argument("--eps", type=float, default=0.50)
    args = parser.parse_args()

    data = art.load_dataset(7)
    constraints = art.build_constraints(
        data["X_train"], data["feature_names"], data["num_cols"], data["cat_cols"]
    )
    print(f"[data] {data['source']}")

    # The two models are rebuilt exactly as adversarial_art.main does, rather than by
    # refactoring that script, so its behaviour is not disturbed by this experiment.
    baseline = LogisticRegression(max_iter=1000, random_state=7)
    baseline.fit(data["X_train"], data["y_train"])
    threshold = art.tune_threshold(baseline.predict_proba(data["X_cal"])[:, 1], data["y_cal"])
    classifier = art.wrap(baseline, constraints)

    train_attacks = data["X_train"][data["y_train"] == 1][:6000]
    batches = [
        art.generate_attack(classifier, train_attacks, constraints, family, args.eps)
        for family in ("pgd", "deepfool")
    ]
    X_adv = np.vstack(batches)
    defended = LogisticRegression(max_iter=1000, random_state=7)
    defended.fit(
        np.vstack([data["X_train"], X_adv]),
        np.concatenate([data["y_train"], np.ones(len(X_adv), dtype=int)]),
    )
    defended_threshold = art.tune_threshold(
        defended.predict_proba(data["X_cal"])[:, 1], data["y_cal"]
    )
    print(f"[model] baseline thr={threshold:.2f}  defended thr={defended_threshold:.2f}")

    attack_rows = data["X_eval"][data["y_eval"] == 1][: args.rows]
    print(f"[setup] {len(attack_rows)} attack rows, {args.seeds} seeds, paired per seed")

    per_seed = []
    for seed in range(args.seeds):
        started = time.time()
        base = art.run_black_box(
            baseline, constraints, attack_rows, threshold, args.max_iter, args.max_eval, seed
        )
        deff = art.run_black_box(
            defended, constraints, attack_rows, defended_threshold, args.max_iter, args.max_eval, seed
        )
        row = {
            "seed": seed,
            "baseline_evasion_rate_on_detected": base["evasion_rate_on_detected_rows"],
            "defended_evasion_rate_on_detected": deff["evasion_rate_on_detected_rows"],
            "baseline_adversarial_recall": base["adversarial"]["recall"],
            "defended_adversarial_recall": deff["adversarial"]["recall"],
            "seconds": round(time.time() - started, 1),
        }
        # Positive means the defended model kept MORE attacks detected than the baseline.
        row["defended_minus_baseline_recall"] = round(
            row["defended_adversarial_recall"] - row["baseline_adversarial_recall"], 4
        )
        per_seed.append(row)
        print(
            f"[seed {seed}] baseline recall={row['baseline_adversarial_recall']:.3f} "
            f"defended recall={row['defended_adversarial_recall']:.3f} "
            f"diff={row['defended_minus_baseline_recall']:+.3f} ({row['seconds']}s)"
        )

    diffs = [r["defended_minus_baseline_recall"] for r in per_seed]
    positive = sum(1 for d in diffs if d > 0)
    negative = sum(1 for d in diffs if d < 0)
    sign_is_stable = positive == 0 or negative == 0

    verdict = (
        "The sign of the difference is stable across every seed, so the direction is "
        "reportable (though the magnitude is not precise)."
        if sign_is_stable
        else "The sign of the difference CHANGES across seeds. At this sample size the "
        "cross-family comparison does not support a claim in either direction, and no "
        "claim is made from it."
    )

    report = {
        "question": "Does adversarial training on PGD help or hurt against a decision-based attack?",
        "why_it_needs_repeating": (
            "ART exposes no seed for HopSkipJump's internal randomness, so a single run is "
            "an unreliable estimate. Two earlier runs disagreed in direction."
        ),
        "design": "paired per seed: both models attacked on identical rows with identical budget",
        "rows": len(attack_rows),
        "seeds": args.seeds,
        "per_seed": per_seed,
        "defended_minus_baseline_recall": {
            "values": diffs,
            "mean": round(statistics.fmean(diffs), 4),
            "stdev": round(statistics.stdev(diffs), 4) if len(diffs) > 1 else None,
            "min": min(diffs),
            "max": max(diffs),
            "seeds_favouring_defended": positive,
            "seeds_favouring_baseline": negative,
        },
        "sign_is_stable": sign_is_stable,
        "verdict": verdict,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[verdict] {verdict}")
    print(f"[OK] {REPORT}")


if __name__ == "__main__":
    main()
