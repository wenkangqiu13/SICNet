# Copyright (c) OpenMMLab. All rights reserved.





from mmengine.config import read_base

with read_base():
    from .mask_rcnn_r50_fpn_2x_coco import *

from mmengine.model.weight_init import PretrainedInit

model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(
            type=PretrainedInit, checkpoint='torchvision://resnet101')))
