import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmengine.model import BaseModule
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm

from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from ..layers import CSPLayer


class MSBlockSPPF(BaseModule):




    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv_cfg: OptConfigType = None,
        norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg: ConfigType = dict(type='SiLU')
    ):
        super().__init__()
        hidden = in_channels // 2
        self.conv1 = ConvModule(
            in_channels, hidden, 1, stride=1, padding=0,
            conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg
        )
        self.num_branches = 3
        branch_ch = hidden // self.num_branches
        self.branches = nn.ModuleList()
        for i in range(self.num_branches):
            if i == 0:
                self.branches.append(nn.Identity())
            else:
                self.branches.append(
                    DepthwiseSeparableConvModule(
                        branch_ch, branch_ch,
                        kernel_size=3, stride=1, padding=1,
                        conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg
                    )
                )
        self.conv2 = ConvModule(
            hidden, out_channels, 1, stride=1, padding=0,
            conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        splits = torch.split(x, x.shape[1] // self.num_branches, dim=1)
        outputs = []
        for i, split in enumerate(splits):
            if i == 0:
                outputs.append(self.branches[i](split))
            else:
                prev = outputs[-1]
                outputs.append(self.branches[i](prev + split))
        x = torch.cat(outputs, dim=1)
        return self.conv2(x)

@MODELS.register_module()
class SCM(BaseModule):

    arch_settings = {
        'P5': [[64, 128, 3, True, False], [128, 256, 6, True, False],
               [256, 512, 6, True, False], [512, 1024, 3, False, True]],
        'P6': [[64, 128, 3, True, False], [128, 256, 6, True, False],
               [256, 512, 6, True, False], [512, 768, 3, True, False],
               [768, 1024, 3, False, True]]
    }

    def __init__(
        self,
        arch: str = 'P5',
        deepen_factor: float = 1.0,
        widen_factor: float = 1.0,
        out_indices: Sequence[int] = (2, 3, 4),
        frozen_stages: int = -1,
        use_depthwise: bool = False,
        expand_ratio: float = 0.5,
        channel_attention: bool = True,
        arch_ovewrite: dict = None,
        conv_cfg: OptConfigType = None,
        norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg: ConfigType = dict(type='SiLU'),
        norm_eval: bool = False,
        init_cfg: OptMultiConfig = dict(
            type='Kaiming', layer='Conv2d', a=math.sqrt(5),
            distribution='uniform', mode='fan_in', nonlinearity='leaky_relu'
        )
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        setting = self.arch_settings[arch]
        if arch_ovewrite:
            setting = arch_ovewrite
        assert set(out_indices).issubset(i for i in range(len(setting) + 1))
        if frozen_stages not in range(-1, len(setting) + 1):
            raise ValueError('frozen_stages must be in valid range')

        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.use_depthwise = use_depthwise
        self.norm_eval = norm_eval
        self.channel_attention = channel_attention
        conv_layer = DepthwiseSeparableConvModule if use_depthwise else ConvModule


        self.stem = nn.Sequential(
            ConvModule(3, int(setting[0][0] * widen_factor // 2), 3, stride=2, padding=1,
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(int(setting[0][0] * widen_factor // 2),
                       int(setting[0][0] * widen_factor // 2), 3, stride=1, padding=1,
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(int(setting[0][0] * widen_factor // 2),
                       int(setting[0][0] * widen_factor), 3, stride=1, padding=1,
                       norm_cfg=norm_cfg, act_cfg=act_cfg)
        )
        self.layers = ['stem']


        for i, (in_c, out_c, num_blocks, add_id, use_spp) in enumerate(setting):
            in_ch = int(in_c * widen_factor)
            out_ch = int(out_c * widen_factor)
            num_b = max(round(num_blocks * deepen_factor), 1)
            modules = []
            modules.append(
                conv_layer(in_ch, out_ch, 3, stride=2, padding=1,
                           conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
            )
            if use_spp:
                modules.append(
                    MSBlockSPPF(out_ch, out_ch,
                               conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
                )
            modules.append(
                CSPLayer(out_ch, out_ch, num_blocks=num_b, add_identity=add_id,
                         use_depthwise=use_depthwise, use_cspnext_block=True,
                         expand_ratio=expand_ratio, channel_attention=self.channel_attention,
                         conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
            )
            self.add_module(f'stage{i+1}', nn.Sequential(*modules))
            self.layers.append(f'stage{i+1}')

    def _freeze_stages(self) -> None:
        if self.frozen_stages >= 0:
            for i in range(self.frozen_stages + 1):
                m = getattr(self, self.layers[i])
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False

    def train(self, mode=True) -> None:
        super().train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()

    def forward(self, x: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        outs = []
        for idx, name in enumerate(self.layers):
            layer = getattr(self, name)
            x = layer(x)
            if idx in self.out_indices:
                outs.append(x)
        return tuple(outs)
