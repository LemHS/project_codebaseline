# Project Baseline README

This repository is intended to serve as a clean and modular code baseline for future machine learning projects. The structure is organized around four main concerns: data handling, model definition, training entrypoint, and shared utilities.

## Overview

The project is designed to be easy to extend. New datasets, models, losses, and training logic can be added without rewriting the whole pipeline. The main idea is to keep responsibilities separated so that future experiments can reuse the same foundation.

## Folder Structure and Purpose

### Root files
- `train.py`  
  The main training entrypoint. This file is where the experiment pipeline is usually connected and executed.

### `src/`
The core package of the project. It contains the reusable components that power the training and evaluation workflow.

#### `src/config/`
Stores configuration-related files and constants. This folder is suitable for keeping experiment settings, shared parameter names, and other configuration values centralized.

#### `src/dataset/`
Contains everything related to data loading and preprocessing.
- `augmentation.py`: Defines image augmentation and preprocessing pipelines used before training.
- `dataclass.py`: Contains dataset classes and dataset-specific logic.
- `dataloader.py`: Implements or wraps the data loading process for training and validation.
- `registry.py`: Provides a registry mechanism for registering datasets.
- `transform/`: A place for additional transformation utilities or custom transforms.

#### `src/model/`
Contains model-related code and architecture definitions.
- `backbones/`: Reusable backbone networks or feature extractors.
- `baseline/`: Simple baseline models that can be used as starting points for experiments.
- `i_jepa/`: A folder for implementations or experiments related to I-JEPA-style models.
- `loss/`: Custom loss functions or task-specific loss definitions.
- `registry.py`: A registry for models and model components.

#### `src/utils/`
Contains shared helper code and common definitions used across the project.
This folder is meant for reusable utilities such as constants, helper functions, and common support logic.

## Suggested Usage for Future Projects

1. Keep data-related logic inside `src/dataset/`.
2. Add new model architectures under `src/model/`.
3. Register new modules using the registry files when possible.
4. Keep training orchestration simple and centralized in `train.py`.
5. Place shared helpers in `src/utils/` to avoid duplication.

## Design Principles

- Modular: each part of the pipeline has a dedicated location.
- Extensible: adding new datasets or models should be straightforward.
- Reusable: common utilities are separated from experiment-specific code.
- Maintainable: the structure is simple enough to understand and expand over time.

This baseline can be adapted for future computer vision, segmentation, or self-supervised learning projects by replacing or extending the existing modules.
