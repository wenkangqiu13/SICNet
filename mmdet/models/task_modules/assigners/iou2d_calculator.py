# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmdet.registry import TASK_UTILS
from mmdet.structures.bbox import bbox_overlaps, get_box_tensor


def cast_tensor_type(x, scale=1., dtype=None):
    if dtype == 'fp16':

        x = (x / scale).half()
    return x


@TASK_UTILS.register_module()
class BboxOverlaps2D:


    def __init__(self, scale=1., dtype=None):
        self.scale = scale
        self.dtype = dtype

    def __call__(self, bboxes1, bboxes2, mode='iou', is_aligned=False):



















        bboxes1 = get_box_tensor(bboxes1)
        bboxes2 = get_box_tensor(bboxes2)
        assert bboxes1.size(-1) in [0, 4, 5]
        assert bboxes2.size(-1) in [0, 4, 5]
        if bboxes2.size(-1) == 5:
            bboxes2 = bboxes2[..., :4]
        if bboxes1.size(-1) == 5:
            bboxes1 = bboxes1[..., :4]

        if self.dtype == 'fp16':

            bboxes1 = cast_tensor_type(bboxes1, self.scale, self.dtype)
            bboxes2 = cast_tensor_type(bboxes2, self.scale, self.dtype)
            overlaps = bbox_overlaps(bboxes1, bboxes2, mode, is_aligned)
            if not overlaps.is_cuda and overlaps.dtype == torch.float16:

                overlaps = overlaps.float()
            return overlaps

        return bbox_overlaps(bboxes1, bboxes2, mode, is_aligned)

    def __repr__(self):

        repr_str = self.__class__.__name__ + f'(' \
            f'scale={self.scale}, dtype={self.dtype})'
        return repr_str


@TASK_UTILS.register_module()
class BboxOverlaps2D_GLIP(BboxOverlaps2D):

    def __call__(self, bboxes1, bboxes2, mode='iou', is_aligned=False):
        TO_REMOVE = 1
        area1 = (bboxes1[:, 2] - bboxes1[:, 0] + TO_REMOVE) * (
            bboxes1[:, 3] - bboxes1[:, 1] + TO_REMOVE)
        area2 = (bboxes2[:, 2] - bboxes2[:, 0] + TO_REMOVE) * (
            bboxes2[:, 3] - bboxes2[:, 1] + TO_REMOVE)

        lt = torch.max(bboxes1[:, None, :2], bboxes2[:, :2])
        rb = torch.min(bboxes1[:, None, 2:], bboxes2[:, 2:])

        wh = (rb - lt + TO_REMOVE).clamp(min=0)
        inter = wh[:, :, 0] * wh[:, :, 1]

        iou = inter / (area1[:, None] + area2 - inter)
        return iou
