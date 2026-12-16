import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptMultiConfig
from ..layers import CSPLayer


class GRPPAM(nn.Module):

    def __init__(self, channels: int, reduction: int = 16, groups: int = 4):
        super().__init__()
        self.groups = groups
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.pool2 = nn.AdaptiveAvgPool2d(2)

        self.conv_group = nn.Conv1d(channels, channels, kernel_size=1, groups=groups, bias=False)
        self.fc = nn.Sequential(
            nn.Linear(channels * 3, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        b, c, _, _ = x.shape
        p1 = (self.avg(x) + self.max(x)).view(b, c)
        p2 = self.pool2(x).view(b, c, -1).mean(dim=2)
        g = self.conv_group(p2.unsqueeze(2)).squeeze(2)
        cat = torch.cat([p1, p2, g], dim=1)
        w = self.fc(cat).view(b, c, 1, 1)
        return x * w + x


class DPAMRes(nn.Module):

    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3, bias=False)
        self.pointwise = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        mix = avg + max_
        cat = torch.cat([avg, max_, mix], dim=1)
        att = self.depthwise(cat)
        att = self.pointwise(att)
        w = self.sigmoid(att)
        return x * w + x


class GRPDPAM(nn.Module):

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ppam = GRPPAM(channels, reduction)
        self.dpam = DPAMRes()

    def forward(self, x: Tensor) -> Tensor:
        return 0.5 * self.ppam(x) + 0.5 * self.dpam(x)


@MODELS.register_module()
class SIMBA(BaseModule):


    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int,
        num_csp_blocks: int = 3,
        use_depthwise: bool = False,
        expand_ratio: float = 0.5,
        upsample_cfg: ConfigType = dict(scale_factor=2, mode='nearest'),
        conv_cfg: bool = None,
        norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg: ConfigType = dict(type='Swish'),
        init_cfg: OptMultiConfig = dict(
            type='Kaiming',
            layer='Conv2d',
            a=math.sqrt(5),
            distribution='uniform',
            mode='fan_in',
            nonlinearity='leaky_relu'
        )
    ) -> None:
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule

        self.att_in = nn.ModuleList([GRPDPAM(ch) for ch in in_channels])

        self.upsample = nn.Upsample(**upsample_cfg)
        self.reduce_layers = nn.ModuleList()
        self.top_down_blocks = nn.ModuleList()
        for idx in range(len(in_channels) - 1, 0, -1):
            self.reduce_layers.append(
                ConvModule(
                    in_channels[idx], in_channels[idx - 1], 1,
                    conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg
                )
            )
            self.top_down_blocks.append(
                CSPLayer(
                    in_channels[idx - 1] * 2,
                    in_channels[idx - 1],
                    num_blocks=num_csp_blocks,
                    add_identity=True,
                    use_depthwise=use_depthwise,
                    use_cspnext_block=True,
                    expand_ratio=expand_ratio,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg
                )
            )

        self.downsamples = nn.ModuleList()
        self.bottom_up_blocks = nn.ModuleList()
        for idx in range(len(in_channels) - 1):
            self.downsamples.append(
                conv(
                    in_channels[idx], in_channels[idx + 1], 3, stride=2, padding=1,
                    conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg
                )
            )
            self.bottom_up_blocks.append(
                CSPLayer(
                    in_channels[idx + 1] * 2,
                    in_channels[idx + 1],
                    num_blocks=num_csp_blocks,
                    add_identity=True,
                    use_depthwise=use_depthwise,
                    use_cspnext_block=True,
                    expand_ratio=expand_ratio,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg
                )
            )

        self.out_convs = nn.ModuleList()
        for ch in in_channels:
            self.out_convs.append(
                conv(
                    ch, out_channels, 3, padding=1,
                    conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg
                )
            )

        self.att_out = nn.ModuleList([GRPDPAM(out_channels) for _ in in_channels])

    def forward(self, inputs: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        assert len(inputs) == len(self.in_channels)
        feats = [self.att_in[i](inputs[i]) for i in range(len(inputs))]

        inner_outs = [feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            hi = inner_outs[0]
            lo = feats[idx - 1]
            hi = self.reduce_layers[len(self.in_channels) - 1 - idx](hi)
            up = self.upsample(hi)
            td = self.top_down_blocks[len(self.in_channels) - 1 - idx](torch.cat([up, lo], 1))
            inner_outs.insert(0, td)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            lo = outs[-1]
            hi = inner_outs[idx + 1]
            down = self.downsamples[idx](lo)
            bu = self.bottom_up_blocks[idx](torch.cat([down, hi], 1))
            outs.append(bu)

        for i, conv_layer in enumerate(self.out_convs):
            outs[i] = conv_layer(outs[i])
            outs[i] = self.att_out[i](outs[i])

        return tuple(outs)
