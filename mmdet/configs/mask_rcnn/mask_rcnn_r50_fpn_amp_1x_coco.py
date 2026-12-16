# Copyright (c) OpenMMLab. All rights reserved.





from mmengine.config import read_base

with read_base():
    from .mask_rcnn_r50_fpn_1x_coco import *

from mmengine.optim.optimizer.amp_optimizer_wrapper import AmpOptimWrapper

optim_wrapper.update(dict(type=AmpOptimWrapper))
