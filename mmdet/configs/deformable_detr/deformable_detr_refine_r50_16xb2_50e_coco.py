# Copyright (c) OpenMMLab. All rights reserved.





from mmengine.config import read_base

with read_base():
    from .deformable_detr_r50_16xb2_50e_coco import *

model.update(dict(with_box_refine=True))
