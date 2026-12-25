# :yum: CHANGELOG :yum:

This file tracks the major updates of the [detection](https://github.com/yui-mhcp/detection) project. For the global, cross-project overview of all the `yui-mhcp` repositories, see the [central CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) :smile:

## [v1.2.0] - 25/12/2026 - Christmas update ! :yum:

Minor release, synced with the shared foundation !

### Major updates

- This repository becomes a **read-only copy** of [companion](https://github.com/yui-mhcp/companion), the new main repository of the `yui-mhcp` projects. It keeps its own documentation and notebooks, but the issues and pull requests are now welcome in [companion](https://github.com/yui-mhcp/companion/issues) !
- **[BREAKING CHANGE]** The runtimes have moved from `utils/keras/runtimes` to the new `runtimes` module, at the root of the project : replace `from utils.keras import build_runtime` by `from runtimes import build_runtime`
- **[BREAKING CHANGE]** The legacy TensorRT-LLM engines have been removed (`runtime = 'trt_llm'`, `CustomModelRunnerCpp` and the `BERT` runtime) : use the `LLM API` instead (`runtime = 'trt_llm_api'`)

### Minor updates

- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) : new `llama_cpp` runtime, better pdf parsing, new `Tokenizer.escape_special_tokens` and new tests
- The [installation guide](INSTALLATION.md) has been updated : `llama.cpp` section, and `tensorrt_llm 1.4.0rc6` with `torch 2.15`

### Bugs fixed

- The saving of the predictions (`detect(save = True)` and `stream(save = True)`) works again
- The weights are downloaded with a `User-Agent`, as some servers refuse the default one (e.g., the official `YOLOv2` weights)

## [v1.1.0] - 01/11/2026 - November update ! :yum:

Minor release : the `YOLOv2` training works end-to-end ! :smile:

### Major updates

- The `example_yolo` notebook is now functional end-to-end : dataset loading (`kangaroo` toy dataset), box-safe data augmentation (`augment_methods` / `augment_prct` in `fit`), training, evaluation, prediction and streaming
- **[BREAKING CHANGE]** The `YOLO` training target has been refactored : the encoding is performed by `encode_output` (`get_output` is replaced by `encode_boxes`), and the target now stores the class index instead of a one-hot vector (shape `(grid_h, grid_w, nb_box, 6)` : `x, y, w, h, confidence, class index`). The `YOLOLoss` has been updated accordingly
- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) : new `image_augmentation` module, `Tokenizer` support of `transformers 5`, new `TensorRTLLMAPIRuntime` (TensorRT-LLM `LLM API`), new append-only `JSONLDatabase`, `keras 3.16` compatibility and an extended test suite

### Minor updates

- `keras 3.16` compatibility of the shared `architectures` : the RNN masking is explicitly re-enabled (`enable_rnn_masking`), `backend_rnn` resolves the moved `keras.src.backend.rnn` module, and the masks are handled through `get_keras_mask` / `set_keras_mask` instead of the private `_keras_mask` attribute

### Bugs fixed

- `pip install -e .` works again with the recent `setuptools` versions : the `License ::` classifier, superseded by the PEP 639 `license` expression (`AGPL-3.0-or-later`), has been removed from the `pyproject.toml`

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
