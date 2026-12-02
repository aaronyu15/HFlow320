# Source-image event replays (Section VI-D)

From the repository root, run:

```sh
python3 reproducibility/source_image_replays/check.py
```

The check uses only the Python standard library. It reconstructs the six
published paired contrasts from 64 saved score pairs. Each pair records both
mask hashes, both pixel counts, and both arms' endpoint error and strict
greater-than-3-pixel outlier rate. The script verifies matching support within
each pair, averages the three paired seeds for the noise contrast, averages two
windows within each clip, and weights the four clips equally. It checks the
displayed table precision. Masks can differ across contrasts.

The results use four released HFlow320 clips and the frozen EmFlow seed-1
checkpoint. Noise and simulator contrasts use the canonical mask; focal
contrasts use the primary matched mask with flow mapped back to original pixel
units; overlay contrasts use the guarded center mask. The receipt filenames
and their SHA-256 hashes identify the archived runs. The seed column identifies
the event simulation setting (the fixed nominal setup for focal and overlay),
not training seeds.

The original input data are listed in [HFlow320 on Zenodo](https://doi.org/10.5281/zenodo.19669509).
This package contains only derived score rows, not recordings, predictions,
model weights, or simulator code. This check verifies aggregation from saved
scores; it does not regenerate events or run inference. The separate
[Blender fixture](../blender_fixture/) supports Section VI-E.
