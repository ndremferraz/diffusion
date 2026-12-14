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


        _, _, t_i, d_i, h_i, w_i = input.shape
        (t_k, d_k, h_k, w_k) = self.kernel_size
        (t_s, d_s, h_s, w_s) = self.stride


        output_shape = ( (t_i + 2 * self.padding - t_k) // t_s + 1,
                                 (d_i + 2 * self.padding - d_k) // d_s + 1,
                                 (h_i + 2 * self.padding - h_k)  // h_s + 1,
                                 (w_i + 2 * self.padding - w_k) // w_s + 1)

    
        if any(size <= 0 for size in output_shape):
            raise ValueError("kernel_size exceeds the padded input size")

        # This torch functional padding works in a strange way
        # The arguments more to the left are the respective padding to the last dimensions
        # This way we add (0,0) padding to -1 dimension, (0,0) to -2 dimension
        # (0,0) to -3 dimension and (p,p) to -4 dimension
        padded = F.pad(input, (0, 0, 0, 0, 0, 0, self.padding, self.padding))
        frame_results = []

        for output_frame in range(output_shape[0]):

            start = output_frame * t_s
            frame = self.layers_conv3d[0](padded[:, :, start])

            for kernel_frame in range(1, t_k):
                frame = frame + self.layers_conv3d[kernel_frame](
                    padded[:, :, start + kernel_frame]
                )
            frame_results.append(frame)

        output = torch.stack(frame_results, dim=2)
        return output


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
            raise ValueError(
                "expected input shaped (N, C, L, D, H, W)"
            )

        if input.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels"
            )

        b, _, t_i, d_i, h_i, w_i = input.shape
        t_k, d_k, h_k, w_k = self.kernel_size
        t_s, d_s, h_s, w_s = self.stride

        output_shape = (
            (t_i - 1) * t_s + t_k,
            (d_i - 1) * d_s + d_k,
            (h_i - 1) * h_s + h_k,
            (w_i - 1) * w_s + w_k
        )

        output = input.new_zeros(
            (b, self.out_channels, *output_shape)
        )

        for i in range(t_i):

            for j, layer in enumerate(self.layers_transpose3d):

                out3d = layer(input[:, :, i])
                idx = i * t_s + j
                output[:, :, idx] += out3d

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