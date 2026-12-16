# Copyright (c) OpenMMLab. All rights reserved.





from mmengine.config import read_base

with read_base():
    from .._base_.datasets.coco_instance import *
    from .._base_.default_runtime import *
    from .._base_.models.cascade_mask_rcnn_r50_fpn import *
    from .._base_.schedules.schedule_1x import *
