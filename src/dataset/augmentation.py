from typing import Callable
from toolz import *
from toolz.curried import *
from toolz.curried.operator import *
from utils.definitions import *
from monai.transforms import (
    Compose,
    CropForegroundd,
    LoadImaged,
    Orientationd,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    ScaleIntensityRangePercentilesd,
    Spacingd,
    ToTensord,
    EnsureChannelFirstd,
    SelectItemsd,
    RandAffined,
    RandSimulateLowResolutiond,
    RandAdjustContrastd,
    RandGaussianSmoothd,
    RandGaussianNoised,
    RandScaleIntensityd,
    IdentityD,
    DivisiblePadD,
    ResizeWithPadOrCropd,
    Resized,
    SpatialPadD,
    RandCropByPosNegLabelD,
    CopyItemsD,
    RandGridDistortiond,
    ConcatItemsD,
)

from pathlib import Path
import torch

def flatten_list(lst):
    result = []
    for item in lst:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result

def image_aug(
    spacing: list[float],
    roi_size: list[int],
    intensity_scale: list[float],
    divisible_k: list[int],
    old_label_rule: list[str],
    new_label_rule: dict[str, list[str]] | None = None,
    rand_aug_type=["none", "heavy"][-1],
    do_deform: bool = True,  # grid deformation if the dataset has little training sample,
    vol: list[str] | str = VOL,
    lab: str = LAB,
    source: str = VOL,
) -> Callable[[dict[str, Path]], dict[str, torch.Tensor]]:
    
    vol_lab_key = flatten_list([vol, lab])

    pre_aug = [
        LoadImaged(keys=vol_lab_key),
        EnsureChannelFirstd(keys=vol_lab_key),
        ScaleIntensityRangePercentilesd(
            keys=vol,
            lower=intensity_scale[0],
            upper=intensity_scale[1],
            b_min=intensity_scale[2],
            b_max=intensity_scale[3],
            clip=True,
        ),
        CropForegroundd(keys=vol_lab_key, source_key=source),
        Spacingd(keys=vol_lab_key, pixdim=spacing, mode=tuple(["bilinear"] * (len(vol_lab_key) - 1) + ["nearest"])),
        SelectItemsd(vol_lab_key + [CASE_ID]),
        ############################################
        # PAD IF VOLUME IS SMALLLER THAN ROIs
        SpatialPadD(
            keys=[vol] if isinstance(vol, str) else vol,
            spatial_size=roi_size,
            mode=("constant",) if isinstance(vol, str) else ("constant",) * len(vol),
            value=-0.1,
        ),
        SpatialPadD(
            keys=[lab],
            spatial_size=roi_size,
            mode=("constant",),
            value=0,
        ),
        ToTensord(keys=vol_lab_key),
    ]

    if rand_aug_type == "heavy":
        # Closely follows nnunet's augmentation rule
        random_aug = [
            RandShiftIntensityd(
                keys=[vol] if isinstance(vol, str) else vol,
                offsets=0.10,
                prob=0.20,
            ),
            RandAffined(
                keys=vol_lab_key,
                prob=1.0,
                mode=["bilinear"] * (len(vol_lab_key) - 1) + ["nearest"],
                padding_mode="zeros",
                translate_range=[50.0, 50.0, 50.0],
            ),
            RandAffined(
                keys=vol_lab_key,
                prob=0.3,
                mode=["bilinear"] * (len(vol_lab_key) - 1) + ["nearest"],
                padding_mode="zeros",
                rotate_range=[0.52, 0.52, 0.52],
                scale_range=[0.2, 0.2, 0.3],  # more zooming in axial direction
                translate_range=[10.0, 10.0, 50.0],
            ),
            RandGaussianNoised(prob=0.1, keys=[vol] if isinstance(vol, str) else vol),
            RandGaussianSmoothd(
                prob=0.2,
                sigma_x=(0.5, 1.0),
                sigma_y=(0.5, 1.0),
                sigma_z=(0.5, 1.0),
                keys=[vol] if isinstance(vol, str) else vol,
            ),
            RandScaleIntensityd(
                prob=0.15,
                factors=(-0.25, 0.25),
                keys=[vol] if isinstance(vol, str) else vol,
            ),
            RandSimulateLowResolutiond(
                prob=0.25,
                zoom_range=(0.5, 1),
                keys=[vol] if isinstance(vol, str) else vol,
            ),
            RandAdjustContrastd(
                prob=0.1,
                gamma=(0.7, 1.5),
                invert_image=True,
                retain_stats=True,
                keys=[vol] if isinstance(vol, str) else vol,
            ),
            RandAdjustContrastd(
                prob=0.3,
                gamma=(0.7, 1.5),
                invert_image=False,
                retain_stats=True,
                keys=[vol] if isinstance(vol, str) else vol,
            ),
            (
                RandGridDistortiond(
                    prob=0.3,
                    num_cells=5,
                    distort_limit=(-0.05, 0.05),
                    keys=vol_lab_key,
                    mode=["bilinear"] * (len(vol_lab_key) - 1) + ["nearest"],
                )
                if do_deform
                else IdentityD(keys=vol_lab_key)
            ),
        ]

    elif rand_aug_type == "none":
        random_aug = [
            # random to save before padding
            RandShiftIntensityd(
                keys=[vol] if isinstance(vol, str) else vol,
                offsets=0.0,
                prob=0.01,
            ),
            IdentityD(
                keys=vol_lab_key,
            ),
        ]

    else:
        raise ValueError(
            f"`rand_aug_type`:{rand_aug_type} is not one of [heavy | light | none]"
        )

    post_aug = [
        {
            1: MergeLabelD(
                keys=lab,
                old_label_rule=old_label_rule,
                new_label_rule=new_label_rule,
            ),
            0: IdentityD(keys=lab),
        }[new_label_rule != None],
        ############################################
        # MAKE SURE THE VOL CAN BE DOWN_SAMPLED ATLEAST 4TIMES, AS REQUIRED BY MOST SEGMENTATION BACKBONE.
        ############################################
        DivisiblePadD(
            keys=vol_lab_key,
            k=divisible_k,
            mode=["constant"] * (len(vol_lab_key) - 1) + ["constant"],
        ),
        ############################################
        # UNIFY the volume size.
        ############################################
        ResizeWithPadOrCropd(
            keys=[vol] if isinstance(vol, str) else vol,
            spatial_size=roi_size,
            mode=("constant") if isinstance(vol, str) else ("constant",) * len(vol),
            value=-0.1,
        ),  #
        ResizeWithPadOrCropd(
            keys=[lab],
            spatial_size=roi_size,
            mode="constant" if isinstance(lab, str) else ("constant",),
            value=0,
        ),
        SelectItemsd(keys=[VOL, LAB, CASE_ID]),
    ]
    return Compose(pre_aug + random_aug + post_aug)