# HFlow320 revision reproducibility

Run these commands from the repository root. The three checks below need only
Python's standard library:

```sh
python3 reproducibility/replay_tables.py
python3 reproducibility/check_evidence.py
python3 reproducibility/source_image_replays/check.py
```

| Evidence | What it checks |
| --- | --- |
| `replay_tables.py` and `table_inputs.json` | Rebuild the matched-IDNet table entries and exploratory four-roster summaries from saved statistics. |
| `diagnostics/benchmark_scores.zip` | Per-frame score columns for the corrected EmFlow benchmark (three seeds), frozen E-RAFT and IDNet benchmarks, and fixed-update training-size sweep (nine runs). The audit verifies 5,539 frame/mask associations independent of row order, the canonical mask digest and reaggregated metrics. Frozen results are not matched-training runs. |
| `diagnostics/identity_motion_epe.csv` and `mvsec_low_label_paired_deltas.csv` | Transcribed grouped-split and limited-label transfer summaries. No independent inference or rerun is implied by these CSVs. |
| [`source_image_replays/`](source_image_replays/) | Saved paired scores and a standard-library table check for all six Section VI-D source-image noise, simulator, focal and overlay contrasts. |
| [`blender_fixture/`](blender_fixture/) | The original procedural 3D scene, its frozen synthetic stimuli and flow labels, and the reported view/occlusion score rows. The offline audit recomputes the reported EPE and actor coverage changes. |

The ZIP of benchmark scores retains only public-dataset sequence/frame keys,
canonical mask digests and derived metrics; it does not contain raw data or
per-pixel predictions. The frozen-model provenance records are in
`diagnostics/frozen_baseline_provenance.json`.
To score fresh predictions, use the corrected evaluator and commands in the
main README. The data are available from [HFlow320 on Zenodo](https://doi.org/10.5281/zenodo.19669509)
under CC BY 4.0 (Aaron Yu, Arash Ahmadi and Leonard MacEachern). There are
no real-sensor recordings, third-party source trees, or model weights here.
This package is an audit of the saved results and a release of the procedural
fixture, not a one-command reproduction of every training run in the paper.

To check boundary behavior in a Python environment with NumPy and h5py:

```sh
python3 tools/canonical_mask_selfcheck.py --require-hdf5
```
