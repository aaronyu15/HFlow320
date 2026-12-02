"""Audit saved HFlow320 score rows. No training, prediction or GPU required."""
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
EXPECTED_MASK = "0c2ceff0ef384ee1f34d3b448a356b423888f8f56eeed54e9fcd6f4a649fa01b"
CANONICAL = ("canonical_epe", "canonical_aae", "canonical_strict_gt3_pct")
EXTERNAL = ("epe", "aae_deg", "strict_gt3_pct")
runs = {}
with ZipFile(ROOT / "diagnostics/benchmark_scores.zip") as archive:
    assert archive.testzip() is None and len(archive.namelist()) == 14
    anchor = None
    for name in archive.namelist():
        rows = list(csv.DictReader(io.StringIO(archive.read(name).decode())))
        keys = {(r["sequence"], int(r["index"])): r["canonical_mask_hash"] for r in rows}
        assert len(rows) == len(keys) == 5539, name
        if anchor is None:
            anchor = keys
            payload = "\n".join(f"{s}\t{i}\t{m}" for (s, i), m in sorted(keys.items()))
            assert hashlib.sha256(payload.encode()).hexdigest() == EXPECTED_MASK
        assert keys == anchor, name
        averages = []
        for key, count in zip(EXTERNAL if "per_frame" in name else CANONICAL, (5539, 5248, 5539)):
            values = [float(row[key]) for row in rows]
            finite = [v for v in values if math.isfinite(v)]
            assert len(finite) == count, (name, key)
            averages.append(fmean(finite))
        runs[Path(name).stem] = averages
for group in ("emflow", "size25", "size50", "size100"):
    triples = [runs[f"{group}_seed{seed}"] for seed in (1, 2, 3)]
    print(group, [(round(fmean(c), 7), round(stdev(c), 7)) for c in zip(*triples)])
    epe = {"emflow": 2.3769, "size25": 2.516, "size50": 2.402, "size100": 2.374}
    tol = 5e-5 if group == "emflow" else 5e-4
    assert math.isclose(fmean(r[0] for r in triples), epe[group], abs_tol=tol)
for group in ("eraft", "idnet"):
    print(f"frozen {group}", [round(x, 7) for x in runs[f"{group}_per_frame"]])

fixture = ROOT / "blender_fixture"
geometry = json.loads((fixture / "GEOMETRY_SMOKE.json").read_text())
expected = json.loads((fixture / "PAIRED_SCORES.json").read_text())
groups = defaultdict(list)
seen = set()
with (fixture / "PER_WINDOW_SCORES.csv").open(newline="") as file:
    for row in csv.DictReader(file):
        key = tuple(row[k] for k in ("kind", "arm", "motion", "window", "checkpoint_seed"))
        assert key not in seen and int(row["n"]) > 0
        seen.add(key)
        groups["/".join(key[:2])].append(row)
assert len(seen) == 288 and set(groups) == set(expected)
with ZipFile(fixture / "stimuli.zip") as archive:
    assert archive.testzip() is None
    assert set(archive.namelist()) == {f"{key}/stimulus.npz" for key in geometry}
for key, rows in sorted(groups.items()):
    assert len(rows) == 36
    for col in ("epe_px", "zero_px", "skill"):
        actual = fmean(float(r[col]) for r in rows)
        assert math.isclose(actual, expected[key][col], rel_tol=0, abs_tol=1e-12), (key, col)
    if key.startswith("common_occlusion_support"):
        print(key, f"EPE {expected[key]['epe_px']:.3f} px")
for a,b,ea,eb,drop_expected in (
    ("front","occluded",2.432,2.449,30.8),
    ("yaw35","yaw35_occluded",2.560,2.551,26.4),
):
    for arm, score in ((a, ea), (b, eb)):
        assert round(expected[f"common_occlusion_support/{arm}"]["epe_px"], 3) == score
    cell_ids = {k.split("/")[0] for k in geometry}
    loss = fmean(100*(1-geometry[f"{k}/{b}"]["actor_visible_pixels"] /
                         geometry[f"{k}/{a}"]["actor_visible_pixels"]) for k in cell_ids)
    assert round(loss, 1) == drop_expected
    rows = [{(r["motion"],r["window"],r["checkpoint_seed"]):(r["n"],r["mask_sha256"])
             for r in groups[f"common_occlusion_support/{arm}"]} for arm in (a,b)]
    assert rows[0] == rows[1]
print("PASS: shared benchmark masks, 14 score receipts, 48 fixture cells, 288 fixture rows.")
