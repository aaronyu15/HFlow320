"""Reproduce the matched and roster table entries from saved, derived statistics."""
import json
import math
import statistics
from pathlib import Path

data = json.loads(Path(__file__).with_name("table_inputs.json").read_text())
paired = data["paired_seed_metrics"]
assert tuple(paired) == ("1", "2", "3")
measures = ("epe", "aae_deg", "strict_gt3_pct")
for seed, pair in paired.items():
    assert pair["reference_mask_sha256"] == data["paired_support"]["reference_mask_sha256"]
    for name in ("emflow", "idnet"):
        print(seed, name, *(f"{pair['metrics'][metric][name]:.4f}" for metric in measures))
for name in ("idnet", "emflow"):
    values = [p["metrics"]["epe"][name] for p in paired.values()]
    print(name, "mean and sample SD, px:", f"{statistics.mean(values):.4f}", f"{statistics.stdev(values):.4f}")
for name, panel in data["native_factorial"].items():
    print(name, *(f"{panel['cell_epe'][k]:.3f}" for k in ("I2_M8","I2_M12","I3_M8","I3_M12")), f"{panel['zero_epe']:.3f}")
    for stat in panel["contrasts"].values():
        assert math.isclose(stat["mean_delta"], statistics.fmean(stat["clip_deltas"]), rel_tol=1e-10, abs_tol=1e-12)
