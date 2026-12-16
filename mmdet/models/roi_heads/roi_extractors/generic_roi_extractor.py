# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Tuple

from mmcv.cnn.bricks import build_plugin_layer
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.utils import OptConfigType
from .base_roi_extractor import BaseRoIExtractor


@MODELS.register_module()
class GenericRoIExtractor(BaseRoIExtractor):
















    def __init__(self,
                 aggregation: str = 'sum',
                 pre_cfg: OptConfigType = None,
                 post_cfg: OptConfigType = None,
                 **kwargs) -> None:
        super().__init__(**kwargs)

        assert aggregation in ['sum', 'concat']

        self.aggregation = aggregation
        self.with_post = post_cfg is not None
        self.with_pre = pre_cfg is not None

        if self.with_post:
            self.post_module = build_plugin_layer(post_cfg, '_post_module')[1]
        if self.with_pre:
            self.pre_module = build_plugin_layer(pre_cfg, '_pre_module')[1]

    def forward(self,
                feats: Tuple[Tensor],
                rois: Tensor,
                roi_scale_factor: Optional[float] = None) -> Tensor:












        out_size = self.roi_layers[0].output_size
        num_levels = len(feats)
        roi_feats = feats[0].new_zeros(
            rois.size(0), self.out_channels, *out_size)


        if roi_feats.shape[0] == 0:
            return roi_feats

        if num_levels == 1:
            return self.roi_layers[0](feats[0], rois)

        if roi_scale_factor is not None:
            rois = self.roi_rescale(rois, roi_scale_factor)


        start_channels = 0
        for i in range(num_levels):
            roi_feats_t = self.roi_layers[i](feats[i], rois)
            end_channels = start_channels + roi_feats_t.size(1)
            if self.with_pre:

                roi_feats_t = self.pre_module(roi_feats_t)
            if self.aggregation == 'sum':

                roi_feats += roi_feats_t
            else:

                roi_feats[:, start_channels:end_channels] = roi_feats_t

            start_channels = end_channels

        if self.aggregation == 'concat':
            assert start_channels == self.out_channels

        if self.with_post:

            roi_feats = self.post_module(roi_feats)
        return roi_feats
