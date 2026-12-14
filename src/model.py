import torch
import torch.nn as nn
import torch.nn.functional as F

from conv4d import Conv4d, ConvTranspose4d, MaxPool4d, MaxUnpool4d

class ResNetBlock(nn.Module):

    def __init__(self,
                 dropout,
                 channels,
                 groups):

        super().__init__()

        self.norm1 = nn.GroupNorm(num_groups=groups,
                                  num_channels=channels,
                                  eps=1e-6,
                                  affine=True)
        
        self.conv1 = Conv4d(in_channels=channels,
                            out_channels=channels,
                            kernel_size=(3,3,3,3),
                            padding=1)

        self.norm2 = nn.GroupNorm(num_groups=groups,
                                  num_channels=channels,
                                  eps=1e-6,
                                  affine=True)

        self.dropout = nn.Dropout(dropout) 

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
        h = self.dropout(h)
        h = self.conv2(h)

        return x+h


class Encoder(nn.Module):

    def __init__(self,
                 dropout):

        super().__init__()

        self.conv1 = Conv4d(in_channels=1,
                            out_channels=32,
                            kernel_size=(3,3,3,3),
                            padding=1)

        self.s1 = nn.Sequential( ResNetBlock(dropout=dropout, 
                                             channels=32,
                                             groups=32),
                                 ResNetBlock(dropout=dropout, 
                                             channels=32,
                                             groups=32))

        self.down1 = Conv4d(in_channels=32, 
                            out_channels=64,
                            kernel_size=(3,3,3,3),
                            stride=(2,2,2,2),
                            padding=1)

        self.s2 = nn.Sequential( ResNetBlock(dropout=dropout, 
                                             channels=64,
                                             groups=16),
                                 ResNetBlock(dropout=dropout, 
                                             channels=64,
                                             groups=16))

        self.down2 = Conv4d(in_channels=64, 
                            out_channels=128,
                            kernel_size=(3,3,3,3),
                            stride=(2,2,2,2),
                            padding=1)


        self.s3 = nn.Sequential( ResNetBlock(dropout=dropout, 
                                             channels=128,
                                             groups=8),
                                 ResNetBlock(dropout=dropout, 
                                             channels=128,
                                             groups=8))

        self.down3 = Conv4d(in_channels=128, 
                            out_channels=256,
                            kernel_size=(3,3,3,3),
                            stride=(1,2,2,2),
                            padding=1)

    def forward(self, x):

        x = x.unsqueeze(dim=1)

        x = self.conv1(x)
        x = F.silu(x)

        x = self.s1(x)
        x = self.down1(x)

        x = self.s2(x)
        x = self.down2(x)

        x = self.s3(x)
        x = self.down3(x)

        return x


class Decoder(nn.Module):

    def __init__():

        super.__init__()

    def forward(self, x):

        return x


class Autoencoder(nn.Module):

    def __init_():

        super.__init__()

    def forward(self, x):

        return x
                