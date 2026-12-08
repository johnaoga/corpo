# Changelog

## 1.0.0 (2026-12-04) — release with the JAIR submission

The code that produced the paper's results (harness v3, frozen 3 December 2026), packaged:

- `src/` layout, PyPI metadata, `oprec` command line, Python API (`Recommender`, the five semantics as presets,
  user-supplied anchors, explanations of each pick).
- `csv:<path>` datasets and `datasets.frames_to_raw` for any rating table; the paper's split applies to them.
- `--data-dir` / `--results-dir` everywhere; condition ids no longer depend on paths (ids of every released
  condition unchanged, checked by `tests/unit/test_condition_ids.py`).
- The evaluation scripts (truth evaluation, MiniZinc comparison, calibration, model size, dataset statistics) are
  modules of the package (`op_rec_cp.tools`).
- A warning when the rating scale of the data differs from `K`; Yahoo! R3 loader accepts the tab-separated Webscope
  files.
- No change to any computation: every released condition id, split, operator and slate is reproduced.
