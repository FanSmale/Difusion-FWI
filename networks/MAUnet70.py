import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    The improved residual block.
    The feature map size does not change
    """

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, x):
        return F.relu(x + self.conv(x))


class FM_Module(nn.Module):
    """
    Feature extraction module corresponding to the illustration in the paper
    """

    def __init__(self, in_channels=1):
        super().__init__()
        # 7x7 convolution (channel expansion)
        self.conv7 = nn.Sequential(
            nn.Conv2d(in_channels, 16, 7, stride=1, padding=3),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        self.res_block1 = self._make_res_block(16, 32, downsample=True)

        self.res_block2 = self._make_res_block(32, 64, downsample=True)

    def _make_res_block(self, in_ch, out_ch, downsample):
        """
        Downsampled residual block
        """

        layers = []
        if downsample:
            layers.append(nn.MaxPool2d(2))
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            shortcut = nn.Sequential(
                nn.MaxPool2d(2),
                nn.Conv2d(in_ch, out_ch, 1)
            )
        else:
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            shortcut = nn.Identity()

        layers += [
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch)
        ]
        return nn.ModuleDict({'main': nn.Sequential(*layers), 'shortcut': shortcut})

    def forward(self, x):
        # Stage 1: 7x7 convolution
        x = self.conv7(x)  # [B,1,H,W] -> [B,32,H,W]

        residual = self.res_block1['shortcut'](x)
        x = self.res_block1['main'](x) + residual  # [B,32,H,W] -> [B,64,H/2,W/2]
        x = F.relu(x)

        residual = self.res_block2['shortcut'](x)
        x = self.res_block2['main'](x) + residual  # [B,64,H/2,W/2] fixed
        return F.relu(x)


class ConvBlock(nn.Module):
    """
    Convolutional blocks in U-Net.
    The first channel changes; the second remains.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNetMain(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.enc_blocks = nn.ModuleList([
            self._make_enc_block(64, 128),  # 阶段1
            self._make_enc_block(128, 256),  # 阶段2
            self._make_enc_block(256, 512),  # 阶段3
            self._make_enc_block(512, 1024)  # 阶段4
        ])

        # Decoder
        self.dec_blocks = nn.ModuleList([
            self._make_dec_block(1024, 512),  # 阶段1
            self._make_dec_block(512, 256),  # 阶段2
            self._make_dec_block(256, 128),  # 阶段3
            self._make_dec_block(128, 64)  # 阶段4
        ])
        self.attentions = nn.ModuleList([
            AttentionGate(512),
            AttentionGate(256),
            AttentionGate(128),
            AttentionGate(64)
        ])

    def _make_enc_block(self, in_ch, out_ch):
        """
        Encoding stage: includes two convolutions and downsampling
        """
        return nn.Sequential(
            ConvBlock(in_ch, out_ch),
            ConvBlock(out_ch, out_ch),
            nn.MaxPool2d(2)
        )

    def _make_dec_block(self, in_ch, out_ch):
        """
        Decoding stage: includes upsampling and two convolutions
        """
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            ConvBlock(out_ch + in_ch, out_ch),
            ConvBlock(out_ch, out_ch)
        )

    def forward(self, x):
        skips = []
        # Encoding process (saving features before downsampling)
        for enc in self.enc_blocks:
            x_before_pool = enc[:-1](x)
            x = enc[-1](x_before_pool)
            skips.append(x_before_pool)

        # Decoding process (reverse order of encoding)
        for i, (dec, att) in enumerate(zip(self.dec_blocks, self.attentions)):
            x = dec[0](x)
            # Align feature map size
            if x.shape[2:] != skips[-(i + 1)].shape[2:]:
                x = F.interpolate(x, size=skips[-(i + 1)].shape[2:],
                                  mode='bilinear', align_corners=True)
            # Att gate
            att_out = att(skips[-(i + 1)], x)
            x = torch.cat([att_out, x], dim=1)
            x = dec[1:](x)

        return x


class AttentionGate(nn.Module):
    """
    Improved attention gate that supports asymmetric sizes
    """

    def __init__(self, channels):
        super().__init__()
        self.W_g = nn.Conv2d(channels, channels, 1)
        self.W_x = nn.Conv2d(2 * channels, channels, 1)
        self.psi = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x, g):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=True)

        g_conv = self.W_g(g)
        x_conv = self.W_x(x)
        psi = F.relu(g_conv + x_conv)
        att = self.psi(psi)

        return x * att


class ModelBranch(nn.Module):
    """
    Branch Network
    """

    def __init__(self):
        super().__init__()
        # 初始处理层
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, 64, 1),
            ConvBlock(64, 64),
            ConvBlock(64, 64)
        )

        self.encoder = nn.ModuleList([
            self._make_encoder_stage(64, 128),
            self._make_encoder_stage(128, 256)
        ])

        self.decoder = nn.ModuleList([
            self._make_decoder_stage(256, 128),
            self._make_decoder_stage(128, 64)
        ])

    def _make_encoder_stage(self, in_ch, out_ch):
        """
        Encoding stage: includes two convolutions and downsampling
        """
        return nn.Sequential(
            ConvBlock(in_ch, out_ch),
            ConvBlock(out_ch, out_ch),
            nn.MaxPool2d(2)
        )

    def _make_decoder_stage(self, in_ch, out_ch):
        """
        Decoding stage: includes upsampling and two convolutions
        """
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            ConvBlock(out_ch + in_ch, out_ch),
            ConvBlock(out_ch, out_ch)
        )

    def forward(self, x):
        # [B,1,70,70] -> [B,64,70,70]
        x = self.init_conv(x)
        skips = []
        # Encoding process (saving features before downsampling)
        for enc in self.encoder:
            x_before_pool = enc[:-1](x)
            x = enc[-1](x_before_pool)
            skips.append(x_before_pool)

        # Decoding process (reverse order of encoding)
        for i, dec in enumerate(self.decoder):
            x = dec[0](x)
            if x.shape[2:] != skips[-(i + 1)].shape[2:]:
                x = F.interpolate(x, size=skips[-(i + 1)].shape[2:],
                                  mode='bilinear', align_corners=True)
            x = torch.cat([skips[-(i + 1)], x], dim=1)
            x = dec[1:](x)

        return x


class MAUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fm = FM_Module()
        self.unet_main = UNetMain()
        self.model_branch = ModelBranch()

        # 融合层
        self.fusion_conv = nn.Conv2d(64, 1, kernel_size=1)

    def _center_crop(self, x, target_h, target_w):
        """
        Center crop function
        """

        _, _, h, w = x.shape
        start_h = (h - target_h) // 2
        start_w = (w - target_w) // 2
        return x[:, :, start_h:start_h + target_h, start_w:start_w + target_w]

    def forward(self, seismic, prior):
        # RD module
        b, c, h, w = seismic.shape
        seismic_permuted = seismic.permute(0, 2, 1, 3)  # [1,1000,7,70]
        new_seismic = seismic_permuted.reshape(b, 1, h, c * w)

        # Main network
        main_feat = self.fm(new_seismic)  # [B,64,250,122]
        main_out = self.unet_main(main_feat)  # [B,64,250,122]
        main_cropped = self._center_crop(main_out, 70, 70)  # [B,64,70,70]

        # Branch network
        branch_out = self.model_branch(prior)  # [B,64,70,70]

        output = self.fusion_conv(main_cropped + branch_out)  # [B,1,70,70]

        return output


def one_minus_ssim(x, y, window_size=11, size_average=True):
    """
    1 - SSIM
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=window_size // 2)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=window_size // 2)

    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=window_size // 2) - mu_x ** 2
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=window_size // 2) - mu_y ** 2
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=window_size // 2) - mu_x * mu_y

    SSIM_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    SSIM_d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)

    ssim_map = SSIM_n / SSIM_d
    if size_average:
        return torch.clamp((1 - ssim_map.mean()) / 2, 0, 1)
    else:
        return torch.clamp((1 - ssim_map) / 2, 0, 1)


class LossMSESSIM:
    """
    Joint loss function with MSE and SSIM, in the form of: MSE - λ * SSIM
    """
    def __init__(self, lambda_weight=0.05):
        """
        constructor

        :param lambda_weight: The weight for SSIM in the loss calculation.
        """
        self.mse = None
        self.one_minus_ssim = None

        self.mse_criterion = nn.MSELoss()
        self.lambda_weight = lambda_weight

    def __call__(self, outputs, targets):
        """
        :param outputs:        Model output
        :param targets:        Ground truth
        :return:               Combined loss
        """
        self.mse = self.mse_criterion(outputs, targets)
        self.one_minus_ssim = one_minus_ssim(outputs, targets)

        # MSE + λ * (1 - SSIM)
        total_loss = self.mse + self.lambda_weight * self.one_minus_ssim

        return total_loss


if __name__ == "__main__":
    # seismic = torch.randn(1, 7, 1000, 70)
    # prior = torch.randn(1, 1, 70, 70)
    #
    # model = MAUNet()
    # output = model(seismic, prior)
    # print(f"Output shape: {output.shape}")  # [1,1,70,70]

    model = MAUNet()
    device = torch.device('cuda:0')
    model.to(device)
    from torchsummary import summary

    summary(model, input_size=[(7, 1000, 70), (1, 70, 70)])
