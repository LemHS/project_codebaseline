# dataset

This folder contains everything related to datasets and data pipelines.

## Purpose
It is responsible for preparing data for training, including loading, augmentation, transformation, and dataset-specific logic.

## Main Components
- `augmentation.py`: defines preprocessing and augmentation transforms
- `dataclass.py`: dataset classes and related logic
- `dataloader.py`: loading logic for batches during training
- `registry.py`: registration mechanism for datasets
- `transform/`: additional transformation utilities

## Notes
Keep all dataset-specific logic here so the training code remains focused on the experiment itself.
