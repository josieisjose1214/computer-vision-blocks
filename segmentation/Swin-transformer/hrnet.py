import torch
import torch.nn as nn
import torch.nn.functional as F
#head前的downsampler和hrnet head
class Downsampler(nn.Module):
    def __init__(self, dims, channels, input_res, bias=False, enabled=True):
        super(Downsampler, self).__init__()
        # self.input_res = [28, 14, 7, 7]
        # self.dims = [192, 384, 768, 768]
        # channels=[18, 36, 72, 144]
        self.dims = dims
        self.input_res = input_res
        self.enabled = enabled
        if self.enabled:
            self.downsample_0 = torch.nn.Conv2d(
                dims[0], channels[0], 1, bias=bias)
            self.downsample_1 = torch.nn.Conv2d(
                dims[1], channels[1], 1, bias=bias)
            self.downsample_2 = torch.nn.Conv2d(
                dims[2], channels[2], 1, bias=bias)
            self.downsample_3 = torch.nn.Conv2d(
                dims[3], channels[3], 1, bias=bias)

    def forward(self, x):
        s_3 = (
            x[3]
            .view(-1, self.input_res[3], self.input_res[3], self.dims[3])
            .permute(0, 3, 1, 2)
        )

        s_2 = (
            x[2]
            .view(-1, self.input_res[2], self.input_res[2], self.dims[2])
            .permute(0, 3, 1, 2)
        )
        s_1 = (
            x[1]
            .view(-1, self.input_res[1], self.input_res[1], self.dims[1])
            .permute(0, 3, 1, 2)
        )
        s_0 = (
            x[0]
            .view(-1, self.input_res[0], self.input_res[0], self.dims[0])
            .permute(0, 3, 1, 2)
        )

        if self.enabled:
            return [
                self.downsample_0(s_0),
                self.downsample_1(s_1),
                self.downsample_2(s_2),
                self.downsample_3(s_3),
            ]
        else:
            return [s_0, s_1, s_2, s_3]

class HighResolutionHead(nn.Module):
    def __init__(self, backbone_channels, num_outputs):
        super(HighResolutionHead, self).__init__()
        last_inp_channels = sum(backbone_channels)
        self.last_layer = nn.Sequential(
            nn.Conv2d(
                in_channels=last_inp_channels,
                out_channels=last_inp_channels*4,
                kernel_size=1,
                stride=1,
                padding=0),
            nn.BatchNorm2d(last_inp_channels*4, momentum=0.1),
            nn.ReLU(inplace=False),
            nn.Conv2d(
                in_channels=last_inp_channels*4,
                out_channels=num_outputs,
                kernel_size=1,
                stride=1,
                padding=0))

    def forward(self, x):
        x0_h, x0_w = x[0].size(2), x[0].size(3)
        x1 = F.interpolate(x[1], (x0_h, x0_w), mode='bilinear')
        x2 = F.interpolate(x[2], (x0_h, x0_w), mode='bilinear')
        x3 = F.interpolate(x[3], (x0_h, x0_w), mode='bilinear')

        x = torch.cat([x[0], x1, x2, x3], 1)
        x = self.last_layer(x)
        return x