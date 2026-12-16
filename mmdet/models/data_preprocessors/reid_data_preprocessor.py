# Copyright (c) OpenMMLab. All rights reserved.
import math
from numbers import Number
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from mmengine.model import BaseDataPreprocessor, stack_batch

from mmdet.registry import MODELS

try:
    import mmpretrain
    from mmpretrain.models.utils.batch_augments import RandomBatchAugment
    from mmpretrain.structures import (batch_label_to_onehot, cat_batch_labels,
                                       tensor_split)
except ImportError:
    mmpretrain = None


def stack_batch_scores(elements, device=None):









    item = elements[0]
    if 'score' not in item._data_fields:
        return None

    batch_score = torch.stack([element.score for element in elements])
    if device is not None:
        batch_score = batch_score.to(device)
    return batch_score


@MODELS.register_module()
class ReIDDataPreprocessor(BaseDataPreprocessor):





































    def __init__(self,
                 mean: Sequence[Number] = None,
                 std: Sequence[Number] = None,
                 pad_size_divisor: int = 1,
                 pad_value: Number = 0,
                 to_rgb: bool = False,
                 to_onehot: bool = False,
                 num_classes: Optional[int] = None,
                 batch_augments: Optional[dict] = None):
        if mmpretrain is None:
            raise RuntimeError('Please run "pip install openmim" and '
                               'run "mim install mmpretrain" to '
                               'install mmpretrain first.')
        super().__init__()
        self.pad_size_divisor = pad_size_divisor
        self.pad_value = pad_value
        self.to_rgb = to_rgb
        self.to_onehot = to_onehot
        self.num_classes = num_classes

        if mean is not None:
            assert std is not None, 'To enable the normalization in ' \
                'preprocessing, please specify both `mean` and `std`.'

            self._enable_normalize = True
            self.register_buffer('mean',
                                 torch.tensor(mean).view(-1, 1, 1), False)
            self.register_buffer('std',
                                 torch.tensor(std).view(-1, 1, 1), False)
        else:
            self._enable_normalize = False

        if batch_augments is not None:
            self.batch_augments = RandomBatchAugment(**batch_augments)
            if not self.to_onehot:
                from mmengine.logging import MMLogger
                MMLogger.get_current_instance().info(
                    'Because batch augmentations are enabled, the data '
                    'preprocessor automatically enables the `to_onehot` '
                    'option to generate one-hot format labels.')
                self.to_onehot = True
        else:
            self.batch_augments = None

    def forward(self, data: dict, training: bool = False) -> dict:










        inputs = self.cast_data(data['inputs'])

        if isinstance(inputs, torch.Tensor):




            if self.to_rgb and inputs.size(1) == 3:
                inputs = inputs.flip(1)


            inputs = inputs.float()
            if self._enable_normalize:
                inputs = (inputs - self.mean) / self.std


            if self.pad_size_divisor > 1:
                h, w = inputs.shape[-2:]

                target_h = math.ceil(
                    h / self.pad_size_divisor) * self.pad_size_divisor
                target_w = math.ceil(
                    w / self.pad_size_divisor) * self.pad_size_divisor
                pad_h = target_h - h
                pad_w = target_w - w
                inputs = F.pad(inputs, (0, pad_w, 0, pad_h), 'constant',
                               self.pad_value)
        else:



            processed_inputs = []
            for input_ in inputs:

                if self.to_rgb and input_.size(0) == 3:
                    input_ = input_.flip(0)


                input_ = input_.float()
                if self._enable_normalize:
                    input_ = (input_ - self.mean) / self.std

                processed_inputs.append(input_)

            inputs = stack_batch(processed_inputs, self.pad_size_divisor,
                                 self.pad_value)

        data_samples = data.get('data_samples', None)
        sample_item = data_samples[0] if data_samples is not None else None
        if 'gt_label' in sample_item:
            gt_labels = [sample.gt_label for sample in data_samples]
            gt_labels_tensor = [gt_label.label for gt_label in gt_labels]
            batch_label, label_indices = cat_batch_labels(gt_labels_tensor)
            batch_label = batch_label.to(self.device)

            batch_score = stack_batch_scores(gt_labels, device=self.device)
            if batch_score is None and self.to_onehot:
                assert batch_label is not None, \
                    'Cannot generate onehot format labels because no labels.'
                num_classes = self.num_classes or data_samples[0].get(
                    'num_classes')
                assert num_classes is not None, \
                    'Cannot generate one-hot format labels because not set ' \
                    '`num_classes` in `data_preprocessor`.'
                batch_score = batch_label_to_onehot(batch_label, label_indices,
                                                    num_classes)


            if training and self.batch_augments is not None:
                inputs, batch_score = self.batch_augments(inputs, batch_score)


            if batch_label is not None:
                for sample, label in zip(
                        data_samples, tensor_split(batch_label,
                                                   label_indices)):
                    sample.set_gt_label(label)
            if batch_score is not None:
                for sample, score in zip(data_samples, batch_score):
                    sample.set_gt_score(score)

        return {'inputs': inputs, 'data_samples': data_samples}
