import torch
import torch.nn as nn
import torch.nn.functional as F

from conv4d import Conv4d, MaxPool4d, MaxUnpool4d

class ResNetBlock(nn.Module):

    def __init__(self,
                 dropout,
                 channels,

                 ):

        super().__init__()

        self.norm1 = nn.GroupNorm(num_groups=32,
                                  num_channels=channels,
                                  eps=1e-6,
                                  affine=True)
        
        self.conv1 = Conv4d(in_channels=channels,
                            out_channels=channels,
                            kernel_size=(3,3,3,3),
                            padding=1)

        self.norm2 = nn.GroupNorm(num_groups=32,
                                  num_channels=channels,
                                  eps=1e-6,
                                  affine=True)

        self.drouput = nn.Dropout(dropout) 

        self.conv2 = Conv4d(in_channels=channels,
                            out_channels=channels,
                            kernel_size=(3,3,3,3),
                            padding=1)

    def forward(self, x):

        h = x
        h = self.norm1(h)
        h = F.silu(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)

        return x+h


class Encoder(nn.Module):

    def __init__():

        super().__init__()

    def forward(self, x):

        return x


class Decoder(nn.Module):

    def __init__():

        super.__init__()

    def forward(self, x):

        return x


class Autoencoder(nn.Modules):

    def __init_():

        super.__init__()

    def forward(self, x):

        return x
                