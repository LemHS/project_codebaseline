from pathlib import Path
from typing import Callable, Any

from toolz import *
from toolz.curried import *
from toolz.curried.operator import *

from monai.data.dataset import (
    PersistentDataset,  # if not this, though slower its not constrained by RAM size.
    Dataset
)

from dataset.augmentation import image_aug
from dataset.registry import data_registry
from utils.definitions import *

from sklearn.model_selection import train_test_split

from operator import methodcaller as mc
import json
import os
import regex as re


class ImageDataset(PersistentDataset):
    dataset_name: str
    roi_size: list[int]
    intensity_scale: list[float]
    divisible_k: list[int]
    spacing: list[float]
    do_deform: bool

    transform = None
    root_dir: Path = Path(__file__).resolve().parent
    cache_dir_name: str = "persistent_cache"
    vol_key: str
    lab_key: str
    source_key: str
    case_id_key: str
    vols_to_exclude: list[str] = []
    dataset_json_filename: str

    def __init__(self, transform, cache_dir):
        super().__init__(self.datas, transform, cache_dir=cache_dir)