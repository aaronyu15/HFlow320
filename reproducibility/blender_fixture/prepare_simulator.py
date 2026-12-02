"""Prepare a local fixture adapter from the pinned upstream simulator. No download."""
import argparse
import hashlib
from pathlib import Path
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
source = args.checkout / "src"
pins = {
    "simulator.py": "a6f58406ea8b12b9848fb73f46ba2d6ad788c13f86cdc6a228cbd618149e15a0",
    "simulator_utils.py": "88b2ab9ca4a2cdfa278dd89721d46d0a59c07ff8d753982b249afdfff0f2f73e",
}
for name, digest in pins.items():
    if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{name} does not match pinned DVS-Voltmeter source.")
text = (source / "simulator.py").read_text()
start = text.index("        # set parameters in model")
end = text.index("        # init", start)
text = text[:start] + """        # Reproduce the fixture's seeded nuisance-parameter draws in seconds.
        self.k1 = np.random.uniform(4, 6)
        self.k2 = np.random.uniform(18, 25)
        self.k3 = np.random.uniform(0.5e-4, 2.5e-4)
        self.k4 = 1e-7
        self.k5 = np.random.uniform(5e-8, 5e-9)
        self.k6 = 1e-5

""" + text[end:]
# Use the released fixture convention: fractional seconds, y/x, signed polarity.
edits = {
    "            cfg,\n": "",
    "            e_t = torch.round(e_t).int()\n": "",
    "[e_t, e_x, e_y, e_p]": "[e_t, e_y, e_x, 2 * e_p - 1]",
    ".numpy().astype(np.int32)": ".numpy()",
}
for old, new in edits.items():
    if text.count(old) != 1:
        raise SystemExit(f"Could not adapt pinned simulator: {old!r}")
    text = text.replace(old, new, 1)
target = args.output / "dvs_voltmeter"
target.mkdir(parents=True, exist_ok=False)
(target / "simulator.py").write_text(text)
shutil.copyfile(source / "simulator_utils.py", target / "simulator_utils.py")
shutil.copyfile(args.checkout / "LICENSE.md", target / "LICENSE.md")
