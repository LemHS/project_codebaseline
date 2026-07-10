import torch
from monai.data import DataLoader, ThreadDataLoader
from monai.data.utils import list_data_collate
from toolz import *
from toolz.curried import *
from toolz.curried.operator import *
from utils.definitions import *



class ImageDataLoader(DataLoader):
    def __init__(
        self,
        dataset,
        batch_size=1,
        shuffle=False,
        sampler=None,
        batch_sampler=None,
        num_workers=8,
        iteration_per_epoch: int | None = None,
        collate_fn=None,
        pin_memory=True,
        drop_last=False,
        timeout=0,
        worker_init_fn=None,
        multiprocessing_context=None,
        generator=None,
        prefetch_factor=None,
        persistent_workers=False,
        **kwargs
    ):

        if iteration_per_epoch is not None:
            sampler = torch.utils.data.RandomSampler(
                dataset, replacement=False, num_samples=iteration_per_epoch
            )
        else:
            sampler = None

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=drop_last,
            timeout=timeout,
            worker_init_fn=worker_init_fn,
            multiprocessing_context=multiprocessing_context,
            generator=generator,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            **kwargs
        )