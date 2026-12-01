"""Reaggregate the published Section VI-D table from paired saved scores."""

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

EXPECTED = {
    "noise_x2": (-0.0583, -0.3941),
    "v2e": (0.4691, 5.5621),
    "focal_110": (0.1211, 1.8141),
    "focal_120": (0.1062, 1.1492),
    "stationary_overlay": (0.0, 0.0),
    "moving_overlay": (0.1732, 4.6325),
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    groups = defaultdict(dict)
    with Path(__file__).with_name("paired_scores.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            group = groups[row["contrast"]]
            key = row["clip"], int(row["window"]), row["seed"]
            require(key not in group, f"Duplicate paired row: {key}")
            require(
                re.fullmatch(r"[a-f0-9]{64}", row["reference_mask"])
                and row["reference_mask"] == row["treatment_mask"]
                and int(row["reference_pixels"]) == int(row["treatment_pixels"]) > 0,
                f"Unmatched support: {key}",
            )
            e0, e1 = (float(row[f"{arm}_epe"]) for arm in ("reference", "treatment"))
            o0, o1 = (
                float(row[f"{arm}_strict_gt3_pct"])
                for arm in ("reference", "treatment")
            )
            require(
                all(math.isfinite(x) and x >= 0 for x in (e0, e1))
                and all(0 <= x <= 100 for x in (o0, o1)),
                f"Invalid metrics: {key}",
            )
            group[key] = e1 - e0, o1 - o0

    require(set(groups) == set(EXPECTED), "Unexpected contrast roster")
    roster = {(clip, win) for clip, win, _ in groups["v2e"]}
    clips = {clip for clip, _ in roster}
    require(
        len(clips) == 4 and all(sum(c == clip for c, _ in roster) == 2 for clip in clips),
        "Expected two windows in each of four clips",
    )
    print("Contrast                ΔEPE (px)  Δstrict >3 px (pp)")
    for contrast, expected in EXPECTED.items():
        group = groups[contrast]
        seeds = {"412226", "916312", "1944567"} if contrast == "noise_x2" else {"412226"}
        require(set(group) == {(c, w, s) for c, w in roster for s in seeds}, contrast)
        actual = tuple(
            mean(
                mean(
                    mean(group[c, w, s][metric] for s in sorted(seeds))
                    for c, w in sorted(roster)
                    if c == clip
                )
                for clip in sorted(clips)
            )
            for metric in range(2)
        )
        require(tuple(round(x, 4) for x in actual) == expected, (contrast, actual))
        print(f"{contrast:23} {actual[0]:+10.4f} {actual[1]:+18.4f}")
    print("64 paired score rows; all six table entries verified.")


if __name__ == "__main__":
    main()
