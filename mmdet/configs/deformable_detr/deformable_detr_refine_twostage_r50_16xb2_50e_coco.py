# Copyright (c) OpenMMLab. All rights reserved.





from mmengine.config import read_base

with read_base():
    from .deformable_detr_refine_r50_16xb2_50e_coco import *

model.update(dict(as_two_stage=True))
