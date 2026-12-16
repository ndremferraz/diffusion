import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv4d(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int, int, int],
        stride: tuple[int, int, int, int] = (1, 1, 1, 1),
        padding: int = 0):

        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = tuple(stride)
        self.padding = padding

        self.layers_conv3d = nn.ModuleList(
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=self.kernel_size[1:],
                stride=self.stride[1:],
                padding=padding,
                bias=False,
            )
            for _ in range(self.kernel_size[0])
        )

        fan_in = self.in_channels * math.prod(self.kernel_size)
        bound = 1 / math.sqrt(fan_in)
        for layer in self.layers_conv3d:
            nn.init.uniform_(layer.weight, -bound, bound)

    def forward(self, input):

        if input.ndim != 6:
            raise ValueError("expected input shaped (N, C, L, D, H, W)")

        if input.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels")

        b, c, t_i, d_i, h_i, w_i = input.shape
        t_k, d_k, h_k, w_k = self.kernel_size
        t_s, d_s, h_s, w_s = self.stride
        p = self.padding

        t_o = (t_i + 2 * p - t_k) // t_s + 1
        d_o = (d_i + 2 * p - d_k) // d_s + 1
        h_o = (h_i + 2 * p - h_k) // h_s + 1
        w_o = (w_i + 2 * p - w_k) // w_s + 1

        if any(size <= 0 for size in (t_o, d_o, h_o, w_o)):
            raise ValueError("kernel_size exceeds the padded input size")

        # Pad only the temporal dimension
        padded = F.pad(input, (0, 0, 0, 0, 0, 0, p, p))

        output = None

        for j, layer in enumerate(self.layers_conv3d):

            # Gather the corresponding temporal slices
            x = padded[:, :, j:j + t_o * t_s:t_s]

            # Merge temporal and batch dimensions
            x = x.permute(0, 2, 1, 3, 4, 5)
            x = x.reshape(b * t_o, c, d_i, h_i, w_i)

            # Apply convolution to all selected slices
            out3d = layer(x)

            # Accumulate kernel contributions
            output = out3d if output is None else output + out3d

        # Restore the temporal dimension
        output = output.reshape(
            b, t_o, self.out_channels, d_o, h_o, w_o
        )

        return output.permute(0, 2, 1, 3, 4, 5)


class ConvTranspose4d(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: tuple[int, int, int, int],
                 stride: tuple[int, int, int, int] = (1, 1, 1, 1)
                 ):

        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = tuple(stride)

        self.layers_transpose3d = nn.ModuleList(
            nn.ConvTranspose3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=self.kernel_size[1:],
                stride=self.stride[1:],
                bias=False,
            )
            for _ in range(self.kernel_size[0])
        )

    def forward(self, input):

        if input.ndim != 6:
            raise ValueError("expected input shaped (N, C, L, D, H, W)")

        if input.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels")

        b, c, t_i, d_i, h_i, w_i = input.shape
        t_k, d_k, h_k, w_k = self.kernel_size
        t_s, d_s, h_s, w_s = self.stride

        t_o = (t_i - 1) * t_s + t_k
        d_o = (d_i - 1) * d_s + d_k
        h_o = (h_i - 1) * h_s + h_k
        w_o = (w_i - 1) * w_s + w_k

        output = input.new_zeros(
            (b, self.out_channels, t_o, d_o, h_o, w_o)
        )

        x = input.permute(0, 2, 1, 3, 4, 5)
        x = x.reshape(b * t_i, c, d_i, h_i, w_i)

        base_indices = torch.arange(t_i, device=input.device) * t_s

        for j, layer in enumerate(self.layers_transpose3d):

            out3d = layer(x)

            out3d = out3d.reshape(
                b, t_i, self.out_channels, d_o, h_o, w_o
            )
            out3d = out3d.permute(0, 2, 1, 3, 4, 5)

            indices = base_indices + j

            output.index_add_(2, indices, out3d)

        return output


def MaxUnpool4d(x: torch.Tensor, kernel_size: tuple[int, int, int, int] = (2, 2, 2, 2)):

    n, c, t, d, h, w = x.shape
    kt, kd, kh, kw = kernel_size

    output = x.new_zeros((
        n,
        c,
        t * kt,
        d * kd,
        h * kh,
        w * kw,
    ))

    output[:, :, ::kt, ::kd, ::kh, ::kw] = x

    return output


def MaxPool4d(x: torch.Tensor, kernel_size: tuple[int, int, int, int] = (2,2,2,2)):

    org_shape = x.shape

    if len(org_shape) > 5:
        new_shape = (-1, *org_shape[-4:])
        x = x.reshape(*new_shape)

    x = F.max_pool3d(x, kernel_size[1:])

    x = x.reshape((x.shape[0],
               x.shape[1] // kernel_size[0],
               kernel_size[0],
               x.shape[2],
               x.shape[3],
               x.shape[4]))

    x, _ = torch.max(x,dim=2)

    return x.reshape((org_shape[0], 
                      org_shape[1],
                      *x.shape[1:])) 