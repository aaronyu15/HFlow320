# Section VI-E: procedural view and occlusion fixture

The original scene is defined by `render.py`: the geometry, materials,
camera, physical blocker and motion are authored procedurally. It starts from
Blender factory settings and does not open an external scene or rig. A
separate `.blend` file is not required. The scene contains one articulated
figure, three motions, four windows per motion, and four conditions (0°
or 35° camera, with or without the same blocker). Each stimulus contains the
300 Hz linear luminance frames, the projected dense flow and the visibility
masks. This is not the original HFlow320 dataset generator.

To regenerate the fixture, use Blender 5.2.1 LTS (recorded build
`9e2066aef7ef`) and a fresh output directory:

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python reproducibility/blender_fixture/render.py -- /path/to/new-stimuli
```

`stimuli.zip` contains the exact 48 original rendered input arrays, so it
is not necessary to rerender to use them. The paired observations are in
`PER_WINDOW_SCORES.csv`, and the recorded geometry and score summaries
are in `GEOMETRY_SMOKE.json` and `PAIRED_SCORES.json`. Run
`python3 reproducibility/check_evidence.py` from the repo root to verify
the reported comparisons from these files without Blender or Torch.

## Score the included stimuli

The scoring entry point uses this repository's EmFlow implementation,
the three corrected epoch-50 checkpoints, and a local copy of
[DVS-Voltmeter](https://github.com/Lynn0306/DVS-Voltmeter) (Lin et al.,
ECCV 2022). The PR does not distribute checkpoints or simulator files.
`DEPENDENCY_SHA256SUMS` records the checkpoint hashes and the historical
internal scorer dependencies for provenance. The public replay path was
checked with Python 3.14, NumPy 2.5.4 and PyTorch 2.15.0 on CPU.

```sh
git clone https://github.com/Lynn0306/DVS-Voltmeter.git dvs-source
git -C dvs-source checkout 9d86353ecfaaa1af82b9eb66b162f0bf80cd4861
python3 reproducibility/blender_fixture/prepare_simulator.py dvs-source /path/to/new-local-simulator
unzip reproducibility/blender_fixture/stimuli.zip -d /path/to/stimuli
python3 reproducibility/blender_fixture/score.py /path/to/stimuli \
  --checkpoint-dir /path/to/checkpoints \
  --simulator-source /path/to/new-local-simulator \
  --output /path/to/new-scores
```

Name the checkpoint files `emflow_seed1_epoch50.pth`,
`emflow_seed2_epoch50.pth`, and `emflow_seed3_epoch50.pth`. The
checksums in the manifest identify the exact files; they are not a
download or a licence grant. With those files, the public model and
local simulator adapter reproduced the two archived score files
byte for byte. Fresh rendering across platforms is not assumed to
be bitwise deterministic; the included stimuli are the frozen inputs.

At 0° the blocker changes EPE from 2.432 to 2.449 px on surviving common
support; at 35° it changes EPE from 2.560 to 2.551 px. These are paired
results for this fixture, not an estimate of general occlusion robustness.
