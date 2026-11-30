import torch
import torch.nn as nn
import torch.nn.functional as F

from conv4d import Conv4d, MaxPool4d, MaxUnpool4d

# My Sequences are 16x32x32x32 So the Network must be sized accordingly

class Block(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: tuple[int,...],
                 kernel_size: tuple[int, int, int, int] = (3,3,3,3),
                 stride: tuple[int, int, int, int] = (1,1,1,1),
                 padding: int = 0):

        super().__init__()


        self.channels = (in_channels, *out_channels) 
        self.conv_blocks = len(out_channels)
        self.kernel_size = tuple(kernel_size) 
        self.stride = tuple(stride) 
        self.padding = padding 

        self.conv_layers = nn.ModuleList(
            Conv4d(
                in_channels=self.channels[i],
                out_channels=self.channels[i+1], 
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
            for i in range(self.conv_blocks)
        )

    def forward(self, x):

        for layer in self.conv_layers:

            x = layer(x)
            x = F.relu(x)

        return x

class Autoencoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder1 = Block(in_channels=1,
                              out_channels=(16,64), 
                              padding=1
                             )

        self.encoder2 = Block(in_channels=64,
                              out_channels=(128,128), 
                              padding=1
                             )

        self.encoder3 = Block(in_channels=128,
                              out_channels=(256,256), 
                              padding=1
                             )

        self.encoder4 = Block(in_channels=256,
                              out_channels=(512,512), 
                              padding=1
                              )

        self.encoder5 = Block(in_channels=512,
                              out_channels=(1024,512),
                              kernel_size=(1,1,1,1))

        self.decoder1 = Block(in_channels=1024,
                              out_channels=(512,256),
                              padding=1)

        self.decoder2 = Block(in_channels=512,
                              out_channels=(256,128), 
                              padding=1
                              )
        
        self.decoder3 = Block(in_channels=256,
                              out_channels=(128,64), 
                              padding=1
                              )

        self.decoder4 = Block(in_channels=128,
                              out_channels=(64,64,1), 
                              padding=1
                              )

    def forward(self, x):

        res1 = self.encoder1(x)
        x = MaxPool4d(res1)

        res2 = self.encoder2(x)
        x = MaxPool4d(res2)

        res3 = self.encoder3(x)
        x = MaxPool4d(res3, (2,4,4,4))

        res4 = self.encoder4(x)
        x = MaxPool4d(res4)

        x = self.encoder5(x)
        x = MaxUnpool4d(x, )

        x = self.decoder1( torch.cat((x,res4), dim=1) )
        x = MaxUnpool4d(x, (2,4,4,4))

        x = self.decoder2( torch.cat((x,res3), dim=1))
        x = MaxUnpool4d(x)

        x = self.decoder3( torch.cat((x,res2), dim=1))
        x = MaxUnpool4d(x)

        x = self.decoder4( torch.cat((x,res1), dim=1))

        return x
        

        
                
                
        
        




