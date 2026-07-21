# :yum: CHANGELOG :yum:

This file tracks the major updates of the [detection](https://github.com/yui-mhcp/detection) project. For the global, cross-project overview of all the `yui-mhcp` repositories, see the [central CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) :smile:

## [v1.0.0] - 21/07/2026 - Major refactoring release ! :yum:

First tagged release (`v1.0.0`) following a large refactoring of the detection models, built on top of the shared `BaseModel` core (see the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) and the shared `utils` / `loggers` socle (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md)) !

### Major updates

- The installation now relies on `pyproject.toml` instead of `requirements.txt` : install with `pip install -e .[tf]` (or `[torch]`) — the **image** stack is a core dependency (YOLOv2 + EAST both operate on images) — plus the optional helpers you need (`datasets`, `dev`)
- The backend is no longer hard-coded : it is selected at runtime through the `KERAS_BACKEND` environment variable, and the base install ships no backend
- The test suite has been migrated to `pytest`, mirroring the `utils` / `loggers` and model tree, with auto-skipped markers (`tensorflow`, `torch`, `keras`, `cv2`, `gpu`, `slow`, ...)
- The version is single-sourced in `__version__.py`
- **[BREAKING CHANGE]** the model interfaces have been fully restructured : the old `models/interfaces/base_*_model.py` classes are gone. `BaseModel` now lives in `models/core/base_model.py` and is composed from small, reusable **mixins** in `models/core/mixins/` (`audio`, `image`, `text`, `classification`, `processing`, `checkpoint`, `training`)
- **[BREAKING CHANGE]** model-core internals (saving / loading, legacy migration, description) have moved to `models/core/utils/{saving, migration, describe}.py`
- **[BREAKING CHANGE]** `architectures/common_blocks.py` has been renamed to `architectures/current_blocks.py`

### Minor updates

- The `models.detection` detectors have been consolidated on the new `BaseModel` core : `base_detector.py` (abstract `BaseDetector`), `yolo.py` (YOLOv2) and `east.py` (EAST for scene-text detection), all loadable via `models.get_pretrained` / the top-level `detect` / `stream` helpers
- The bounding-box tooling (format conversion, IoU / metrics, NMS and the Locality-Aware NMS from the EAST paper, drawing / extraction) now lives in the shared `utils/image/bounding_box/` package
- `custom_train_objects` cleanup : callbacks (`checkpoint_callback`, `history_callback`), losses (incl. the detection-specific `yolo_loss`), metrics, optimizers (`lr_schedulers`), generators and the `CheckpointManager` / `History` classes
- The `architectures` module keeps the generic layers, transformer architectures and `simple_models` helpers, plus the detection-specific `yolo_arch` and `east_arch`
- The `detection.ipynb` and `example_yolo.ipynb` notebooks have been reworked around the new interface
