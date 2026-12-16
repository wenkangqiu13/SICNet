# Copyright (c) OpenMMLab. All rights reserved.
from typing import List

import torch
import torch.nn.functional as F
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_overlaps
from mmdet.utils import InstanceList, OptConfigType, OptInstanceList
from ..utils import multi_apply
from .retina_head import RetinaHead

EPS = 1e-12


@MODELS.register_module()
class FreeAnchorRetinaHead(RetinaHead):






















    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 stacked_convs: int = 4,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: OptConfigType = None,
                 pre_anchor_topk: int = 50,
                 bbox_thr: float = 0.6,
                 gamma: float = 2.0,
                 alpha: float = 0.5,
                 **kwargs) -> None:
        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            stacked_convs=stacked_convs,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            **kwargs)

        self.pre_anchor_topk = pre_anchor_topk
        self.bbox_thr = bbox_thr
        self.gamma = gamma
        self.alpha = alpha

    def loss_by_feat(
            self,
            cls_scores: List[Tensor],
            bbox_preds: List[Tensor],
            batch_gt_instances: InstanceList,
            batch_img_metas: List[dict],
            batch_gt_instances_ignore: OptInstanceList = None) -> dict:





















        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.prior_generator.num_levels

        device = cls_scores[0].device

        anchor_list, _ = self.get_anchors(
            featmap_sizes=featmap_sizes,
            batch_img_metas=batch_img_metas,
            device=device)
        concat_anchor_list = [torch.cat(anchor) for anchor in anchor_list]


        cls_scores = [
            cls.permute(0, 2, 3,
                        1).reshape(cls.size(0), -1, self.cls_out_channels)
            for cls in cls_scores
        ]
        bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(bbox_pred.size(0), -1, 4)
            for bbox_pred in bbox_preds
        ]
        cls_scores = torch.cat(cls_scores, dim=1)
        cls_probs = torch.sigmoid(cls_scores)
        bbox_preds = torch.cat(bbox_preds, dim=1)

        box_probs, positive_losses, num_pos_list = multi_apply(
            self.positive_loss_single, cls_probs, bbox_preds,
            concat_anchor_list, batch_gt_instances)

        num_pos = sum(num_pos_list)
        positive_loss = torch.cat(positive_losses).sum() / max(1, num_pos)


        box_probs = torch.stack(box_probs, dim=0)



        negative_loss = self.negative_bag_loss(cls_probs, box_probs).sum() / \
            max(1, num_pos * self.pre_anchor_topk)



        if num_pos == 0:
            positive_loss = bbox_preds.sum() * 0

        losses = {
            'positive_bag_loss': positive_loss,
            'negative_bag_loss': negative_loss
        }
        return losses

    def positive_loss_single(self, cls_prob: Tensor, bbox_pred: Tensor,
                             flat_anchors: Tensor,
                             gt_instances: InstanceData) -> tuple:




















        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels
        with torch.no_grad():
            if len(gt_bboxes) == 0:
                image_box_prob = torch.zeros(
                    flat_anchors.size(0),
                    self.cls_out_channels).type_as(bbox_pred)
            else:

                pred_boxes = self.bbox_coder.decode(flat_anchors, bbox_pred)


                object_box_iou = bbox_overlaps(gt_bboxes, pred_boxes)


                t1 = self.bbox_thr
                t2 = object_box_iou.max(
                    dim=1, keepdim=True).values.clamp(min=t1 + 1e-12)
                object_box_prob = ((object_box_iou - t1) / (t2 - t1)).clamp(
                    min=0, max=1)


                num_obj = gt_labels.size(0)
                indices = torch.stack(
                    [torch.arange(num_obj).type_as(gt_labels), gt_labels],
                    dim=0)
                object_cls_box_prob = torch.sparse_coo_tensor(
                    indices, object_box_prob)


                """
                from "start" to "end" implement:
                image_box_iou = torch.sparse.max(object_cls_box_prob,
                                                 dim=0).t()

                """

                box_cls_prob = torch.sparse.sum(
                    object_cls_box_prob, dim=0).to_dense()

                indices = torch.nonzero(box_cls_prob, as_tuple=False).t_()
                if indices.numel() == 0:
                    image_box_prob = torch.zeros(
                        flat_anchors.size(0),
                        self.cls_out_channels).type_as(object_box_prob)
                else:
                    nonzero_box_prob = torch.where(
                        (gt_labels.unsqueeze(dim=-1) == indices[0]),
                        object_box_prob[:, indices[1]],
                        torch.tensor(
                            [0]).type_as(object_box_prob)).max(dim=0).values


                    image_box_prob = torch.sparse_coo_tensor(
                        indices.flip([0]),
                        nonzero_box_prob,
                        size=(flat_anchors.size(0),
                              self.cls_out_channels)).to_dense()

            box_prob = image_box_prob


        match_quality_matrix = bbox_overlaps(gt_bboxes, flat_anchors)
        _, matched = torch.topk(
            match_quality_matrix, self.pre_anchor_topk, dim=1, sorted=False)
        del match_quality_matrix


        matched_cls_prob = torch.gather(
            cls_prob[matched], 2,
            gt_labels.view(-1, 1, 1).repeat(1, self.pre_anchor_topk,
                                            1)).squeeze(2)


        matched_anchors = flat_anchors[matched]
        matched_object_targets = self.bbox_coder.encode(
            matched_anchors,
            gt_bboxes.unsqueeze(dim=1).expand_as(matched_anchors))
        loss_bbox = self.loss_bbox(
            bbox_pred[matched],
            matched_object_targets,
            reduction_override='none').sum(-1)
        matched_box_prob = torch.exp(-loss_bbox)


        num_pos = len(gt_bboxes)
        positive_loss = self.positive_bag_loss(matched_cls_prob,
                                               matched_box_prob)

        return box_prob, positive_loss, num_pos

    def positive_bag_loss(self, matched_cls_prob: Tensor,
                          matched_box_prob: Tensor) -> Tensor:
















  # noqa: E501, W605

        matched_prob = matched_cls_prob * matched_box_prob
        weight = 1 / torch.clamp(1 - matched_prob, 1e-12, None)
        weight /= weight.sum(dim=1).unsqueeze(dim=-1)
        bag_prob = (weight * matched_prob).sum(dim=1)

        return self.alpha * F.binary_cross_entropy(
            bag_prob, torch.ones_like(bag_prob), reduction='none')

    def negative_bag_loss(self, cls_prob: Tensor, box_prob: Tensor) -> Tensor:

















  # noqa: E501, W605
        prob = cls_prob * (1 - box_prob)


        prob = prob.clamp(min=EPS, max=1 - EPS)
        negative_bag_loss = prob**self.gamma * F.binary_cross_entropy(
            prob, torch.zeros_like(prob), reduction='none')
        return (1 - self.alpha) * negative_bag_loss
