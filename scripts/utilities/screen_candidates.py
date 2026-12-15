"""Rank emission wavelengths and screen Poly-MoX candidates for chemical review."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bo_acquisition import (PHASE_WEIGHTS, minmax_normalize, restrict_to_phosphine,
                            select_round_batch, synth_filter_topk)

PREDICTIONS = ROOT / "results" / "predictions"
ID = "Training Data"
TARGETS = ["λex_pred", "λem_pred", "QY_pred"]


def final_group_ranks():
    """Rank predicted and measured emission wavelengths for the final group in Table S5."""
    group = pd.read_csv(PREDICTIONS / "repro_final_target_pred_lem.csv")
    display = group[[ID, "λem_pred", "λem"]].copy()
    for column in ("λem_pred", "λem"):
        display[column + "_rank"] = display[column].rank(ascending=False, method="min").astype(int)
    return display.sort_values("λem_pred_rank")


def screen(pool, phase, em_weight, seed):
    """Combine predicted emission wavelength and PLQY with structural diversity."""
    pool = pool.sort_values(ID).reset_index(drop=True)
    if phase == 3:
        pool = restrict_to_phosphine(pool)
    if pool.empty or not np.isfinite(pool[TARGETS].to_numpy(dtype=float)).all():
        raise ValueError("Expected a nonempty pool with complete predictions")

    # Scale wavelength and PLQY separately before weighting.
    em = minmax_normalize(pool["λem_pred"].to_numpy())
    qy = minmax_normalize(pool["QY_pred"].to_numpy())
    mu = em_weight * em + (1 - em_weight) * qy
    # Use a shared standard deviation for the independent Gaussian draws.
    sigma = 0.1 * np.std(mu) + 0.001
    trace = []
    ids = select_round_batch(
        pool, mu, pred_sigma=np.full(len(mu), sigma), round_idx=phase,
        acquisition="thompson", seed=seed, batch_size=24, cache_dir=None, trace=trace,
    )
    if len(ids) != min(24, len(pool)) or len(set(ids)) != len(ids):
        raise ValueError("Check candidate IDs and fingerprint coverage")
    scores = pd.DataFrame(trace)
    details = pool.assign(scaled_em=em, scaled_qy=qy, mu=mu, sigma=sigma)
    result = scores.merge(details, on=ID, validate="one_to_one", sort=False)
    if result[ID].tolist() != ids:
        raise ValueError("Candidate order changed during the join")
    return result, len(pool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=sorted(PHASE_WEIGHTS), default=1,
                        help="Diversity preset. Preset 3 also filters phosphorus initiators.")
    parser.add_argument("--em-weight", type=float, default=0.5,
                        help="Weight for scaled emission wavelength in [0, 1]. PLQY gets the remaining weight.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feasible-ids", nargs="+", type=int,
                        help="IDs approved by a chemist after reviewing this shortlist.")
    parser.add_argument("--output", type=Path, help="Optional path for the 24-row review CSV.")
    args = parser.parse_args()
    if not 0 <= args.em_weight <= 1 or args.seed < 0:
        parser.error("Use an emission weight in [0, 1] and a nonnegative seed.")

    print("Table S5 | Emission wavelength (nm) and rank within the final nine")
    print(final_group_ranks().round(1).to_string(index=False))
    print("\nActive learning example | Screening the final prediction library")
    pool = pd.read_csv(PREDICTIONS / "pred_all_structures_merged.csv")
    review, count = screen(pool, args.phase, args.em_weight, args.seed)
    print(f"Candidates: {count:,} | emission weight: {args.em_weight:g} | "
          f"diversity weight: {PHASE_WEIGHTS[args.phase]:g} | seed: {args.seed}")
    print(review[["step", ID, *TARGETS, "mu", "scaled_acquisition", "scaled_diversity",
                  "score_at_step"]].round(4).to_string(index=False))

    if args.feasible_ids is None:
        print("Candidate shortlist ready for experimental review.")
    else:
        ranked = review[ID].tolist()
        unknown = set(args.feasible_ids) - set(ranked)
        if unknown:
            parser.error(f"IDs outside this shortlist: {sorted(unknown)}")
        chosen = synth_filter_topk(ranked, args.feasible_ids, K=24, batch_size=12)
        review["feasible"] = review[ID].isin(args.feasible_ids)
        review["selected"] = review[ID].isin(chosen)
        print("Approved formulations in selection order (up to 12):", chosen)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        review.to_csv(args.output, index=False, mode="x")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
