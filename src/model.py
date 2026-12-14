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
                            out_channels=16,
                            kernel_size=(3,3,3,3),
                            padding=1)

        self.s1 = ResNetBlock(dropout=dropout, 
                              channels=16,
                              groups=8)

        self.down1 = Conv4d(in_channels=16, 
                            out_channels=32,
                            kernel_size=(3,3,3,3),
                            stride=(2,2,2,2),
                            padding=1)

        self.s2 = ResNetBlock(dropout=dropout, 
                              channels=32,
                              groups=8)

        self.down2 = Conv4d(in_channels=32, 
                            out_channels=64,
                            kernel_size=(3,3,3,3),
                            stride=(2,2,2,2),
                            padding=1)


        self.s3 = ResNetBlock(dropout=dropout, 
                              channels=64,
                              groups=8)

        self.down3 = Conv4d(in_channels=64, 
                            out_channels=128,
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
        z = self.down3(x)

        return z


class Decoder(nn.Module):

    def __init__(self,
                 dropout):

        super().__init__()

        self.up1 = ConvTranspose4d(in_channels=128,
                                   out_channels=64,
                                   kernel_size=(1,2,2,2),
                                   stride=(1,2,2,2))

        self.s1 = ResNetBlock(dropout=dropout, 
                              channels=64,
                              groups=8)

        self.up2 = ConvTranspose4d(in_channels=64,
                                   out_channels=32,
                                   kernel_size=(2,2,2,2),
                                   stride=(2,2,2,2))

        self.s2 = ResNetBlock(dropout=dropout, 
                              channels=32,
                              groups=8)

        self.up3 = ConvTranspose4d(in_channels=32,
                                   out_channels=16,
                                   kernel_size=(2,2,2,2),
                                   stride=(2,2,2,2))

        self.s3 = ResNetBlock(dropout=dropout, 
                              channels=16,
                              groups=8)

        self.conv_out = Conv4d(in_channels=16,
                               out_channels=1,
                               kernel_size=(3,3,3,3),
                               padding=1)

    def forward(self, z):

        x = self.up1(z)
        x = self.s1(x)

        x = self.up2(x)
        x = self.s2(x)

        x = self.up3(x)
        x = self.s3(x)

        x = self.conv_out(x)
        x = F.sigmoid(x)

        return x


class Autoencoder(nn.Module):

    def __init__(self, dropout):

        super().__init__()

        self.encoder = Encoder(dropout=dropout)
        self.decoder = Decoder(dropout=dropout)

    def forward(self, x):

        z = self.encoder(x)
        x_tilda = self.decoder(z)

        return z, x_tilda


class UNet(nn.Module):

    def __init__(self, 
                 dropout):

        super().__init__()

        self.down_channeling1 = Conv4d(in_channels=128,
                                       out_channels=256,
                                       kernel_size=(3,3,3,3),
                                       padding=1)

        self.block1 = nn.Sequential(ResNetBlock(dropout=dropout,
                                                channels=256,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=256,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=256,
                                                groups=128))
        
        self.down_channeling2 = Conv4d(in_channels=256,
                                       out_channels=512,
                                       kernel_size=(3,3,3,3),
                                       padding=1)

        self.block2 = nn.Sequential(ResNetBlock(dropout=dropout,
                                                channels=512,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=512,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=512,
                                                groups=128))

        self.up_channeling1 = Conv4d(in_channels=512,
                                       out_channels=256,
                                       kernel_size=(3,3,3,3),
                                       padding=1)

        self.block3 = nn.Sequential(ResNetBlock(dropout=dropout,
                                                channels=256,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=256,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=256,
                                                groups=128))
        
        self.up_channeling2 = Conv4d(in_channels=256,
                                       out_channels=128,
                                       kernel_size=(3,3,3,3),
                                       padding=1)

        self.block4 = nn.Sequential(ResNetBlock(dropout=dropout,
                                                channels=128,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=128,
                                                groups=128),
                                    ResNetBlock(dropout=dropout,
                                                channels=128,
                                                groups=128))       

        self.conv_out = Conv4d(in_channels=128,
                               out_channels=128,
                               kernel_size=(3,3,3,3),
                               padding=1)

    def forward(self, x):

        res1 = x
        x = self.down_channeling1(x)
        x = F.silu(x)
        x = self.block1(x)
        
        res2 = x
        x = self.down_channeling2(x)
        x = F.silu(x)
        x = self.block2(x)

        x = self.up_channeling1(x)
        x = F.silu(x)
        x = self.block3(x) 

        x = self.up_channeling2(x + res2)
        x = F.silu(x)
        x = self.block4(x)
        
        x = self.conv_out(x + res1)
        x = F.silu(x)

        return x              