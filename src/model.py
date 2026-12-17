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
        x = self.down3(x)

        mu, logvar = torch.chunk(x, 2, dim=1)
        logvar = torch.clamp(logvar, min=-30.0, max=20.0)

        return mu, logvar


class Decoder(nn.Module):

    def __init__(self,
                 dropout):

        super().__init__()

        self.up1 = ConvTranspose4d(in_channels=64,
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

        return x


class Autoencoder(nn.Module):

    def __init__(self, dropout):

        super().__init__()

        self.encoder = Encoder(dropout=dropout)
        self.decoder = Decoder(dropout=dropout)

    def forward(self, x):

        mu, logvar = self.encoder(x)

        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        z = mu + std * epsilon        

        x_tilda = self.decoder(z)

        return z, x_tilda, mu, logvar


class VAELoss(nn.Module):

    def __init__(self,
                 lambda_rec: float = 1.0,
                 lambda_kl: float = 1e-4):

        super().__init__()

        self.lambda_rec = lambda_rec
        self.lambda_kl = lambda_kl

        self.bce = nn.BCEWithLogitsLoss(reduction="mean")

    def reconstruction_loss(self, x, x_tilda):

        return self.bce(x_tilda.float(), x.float())

    def kl_loss(self, mu, logvar):

        mu = mu.float()
        logvar = logvar.float()

        return -0.5 * torch.mean(
            1 + logvar - mu.square() - logvar.exp()
        )

    def forward(self, x, x_tilda, mu, logvar):

        x = x.unsqueeze(dim=1)

        loss_rec = self.reconstruction_loss(x, x_tilda)
        loss_kl = self.kl_loss(mu, logvar)

        loss = (
            self.lambda_rec * loss_rec
            + self.lambda_kl * loss_kl
        )

        return loss, loss_rec, loss_kl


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
                                       out_channels=64,
                                       kernel_size=(3,3,3,3),
                                       padding=1)

        self.block4 = nn.Sequential(ResNetBlock(dropout=dropout,
                                                channels=64,
                                                groups=64),
                                    ResNetBlock(dropout=dropout,
                                                channels=64,
                                                groups=64),
                                    ResNetBlock(dropout=dropout,
                                                channels=64,
                                                groups=64))

        self.conv_out = Conv4d(in_channels=64,
                               out_channels=64,
                               kernel_size=(3,3,3,3),
                               padding=1)

    def forward(self, x, t):

        if x.shape != t.shape:
            raise ValueError("x and t must have the same shape")

        res1 = x
        x = torch.cat((x, t), dim=1)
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

        return x     


class NoiseScheduler(nn.Module):

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 0.0015,
        beta_end: float = 0.0195
    ):
        super().__init__()

        self.timesteps = timesteps

        betas = torch.linspace(
            beta_start ** 0.5,
            beta_end ** 0.5,
            timesteps,
            dtype=torch.float64
        ).square()

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat((torch.ones_like(alphas_cumprod[:1]), alphas_cumprod[:-1]))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("posterior_variance", posterior_variance.float())
        self.register_buffer(
            "alphas_cumprod", alphas_cumprod.float()
        )

        self.register_buffer(
            "sqrt_alphas_cumprod",
            alphas_cumprod.sqrt().float()
        )

        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            (1.0 - alphas_cumprod).sqrt().float()
        )

    def extract(self, coefficients, t, z):
        return coefficients[t].reshape(
            -1, *([1] * (z.ndim - 1))
        )

    def q_sample(self, z, t, noise=None):

        if noise is None:
            noise = torch.randn_like(z)

        signal = self.extract(
            self.sqrt_alphas_cumprod, t, z
        )

        noise_scale = self.extract(
            self.sqrt_one_minus_alphas_cumprod, t, z
        )

        return signal * z + noise_scale * noise

    @torch.no_grad()
    def p_sample(self, z, t, noise_pred, noise=None):
        """Sample one reverse DDPM step using the predicted forward noise."""
        beta = self.extract(self.betas, t, z)
        alpha = self.extract(self.alphas, t, z)
        noise_scale = self.extract(self.sqrt_one_minus_alphas_cumprod, t, z)
        mean = (z - beta * noise_pred / noise_scale) / alpha.sqrt()

        if noise is None:
            noise = torch.randn_like(z)

        # The posterior variance is zero at t=0, so the last step adds no noise.
        variance = self.extract(self.posterior_variance, t, z)
        return mean + variance.sqrt() * noise
