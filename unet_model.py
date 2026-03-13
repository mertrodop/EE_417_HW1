import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

class UNet(nn.Module):
    def __init__(self, in_channels=4, num_classes=3, dropout_p=0.0,
                 filters=(64, 128, 256, 512, 1024)):
        super().__init__()
        f = filters

        # encoder (no dropout — keeps feature extraction stable)
        self.enc1 = self.conv_block(in_channels, f[0])
        self.enc2 = self.conv_block(f[0], f[1])
        self.enc3 = self.conv_block(f[1], f[2])
        self.enc4 = self.conv_block(f[2], f[3])

        # bottleneck + decoder get dropout
        self.bottleneck = self.conv_block(f[3], f[4], dropout_p)

        self.upconv1 = nn.ConvTranspose2d(f[4], f[3], kernel_size=2, stride=2)
        self.dec1 = self.conv_block(f[3] * 2, f[3], dropout_p)

        self.upconv2 = nn.ConvTranspose2d(f[3], f[2], kernel_size=2, stride=2)
        self.dec2 = self.conv_block(f[2] * 2, f[2], dropout_p)

        self.upconv3 = nn.ConvTranspose2d(f[2], f[1], kernel_size=2, stride=2)
        self.dec3 = self.conv_block(f[1] * 2, f[1], dropout_p)

        self.upconv4 = nn.ConvTranspose2d(f[1], f[0], kernel_size=2, stride=2)
        self.dec4 = self.conv_block(f[0] * 2, f[0], dropout_p)

        self.out = nn.Conv2d(f[0], num_classes, kernel_size=1)
        self.pool = nn.MaxPool2d(2, 2)

    def conv_block(self, in_c, out_c, dropout_p=0.0):
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # print("input shape:", x.shape) # debug
        
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        b = self.bottleneck(self.pool(e4))
        
        d1 = self.upconv1(b)
        d1 = torch.cat([TF.center_crop(e4, d1.shape[2:]), d1], dim=1)
        d1 = self.dec1(d1)
        
        d2 = self.upconv2(d1)
        d2 = torch.cat([TF.center_crop(e3, d2.shape[2:]), d2], dim=1)
        d2 = self.dec2(d2)
        
        d3 = self.upconv3(d2)
        d3 = torch.cat([TF.center_crop(e2, d3.shape[2:]), d3], dim=1)
        d3 = self.dec3(d3)
        
        d4 = self.upconv4(d3)
        d4 = torch.cat([TF.center_crop(e1, d4.shape[2:]), d4], dim=1)
        d4 = self.dec4(d4)
        
        return self.out(d4)


class UNet2(nn.Module):
    def __init__(self, in_channels=4, num_classes=3, dropout_p=0.0,
                 filters=(64, 128, 256)):
        super().__init__()
        f = filters

        # encoder (no dropout — keeps feature extraction stable)
        self.enc1 = self.conv_block(in_channels, f[0])
        self.enc2 = self.conv_block(f[0], f[1])

        # bottleneck + decoder get dropout
        self.bottleneck = self.conv_block(f[1], f[2], dropout_p)

        self.upconv1 = nn.ConvTranspose2d(f[2], f[1], kernel_size=2, stride=2)
        self.dec1 = self.conv_block(f[1] * 2, f[1], dropout_p)

        self.upconv2 = nn.ConvTranspose2d(f[1], f[0], kernel_size=2, stride=2)
        self.dec2 = self.conv_block(f[0] * 2, f[0], dropout_p)

        self.out = nn.Conv2d(f[0], num_classes, kernel_size=1)
        self.pool = nn.MaxPool2d(2, 2)

    def conv_block(self, in_c, out_c, dropout_p=0.0):
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        return nn.Sequential(*layers)

    def forward(self, x):
        # print("input shape:", x.shape) # debug

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))

        b = self.bottleneck(self.pool(e2))

        d1 = self.upconv1(b)
        d1 = torch.cat([TF.center_crop(e2, d1.shape[2:]), d1], dim=1)
        d1 = self.dec1(d1)

        d2 = self.upconv2(d1)
        d2 = torch.cat([TF.center_crop(e1, d2.shape[2:]), d2], dim=1)
        d2 = self.dec2(d2)

        return self.out(d2)


class UNet3(nn.Module):
    def __init__(self, in_channels=4, num_classes=3, dropout_p=0.0,
                 filters=(64, 128, 256, 512)):
        super().__init__()
        f = filters

        # encoder (no dropout — keeps feature extraction stable)
        self.enc1 = self.conv_block(in_channels, f[0])
        self.enc2 = self.conv_block(f[0], f[1])
        self.enc3 = self.conv_block(f[1], f[2])

        # bottleneck + decoder get dropout
        self.bottleneck = self.conv_block(f[2], f[3], dropout_p)

        self.upconv1 = nn.ConvTranspose2d(f[3], f[2], kernel_size=2, stride=2)
        self.dec1 = self.conv_block(f[2] * 2, f[2], dropout_p)

        self.upconv2 = nn.ConvTranspose2d(f[2], f[1], kernel_size=2, stride=2)
        self.dec2 = self.conv_block(f[1] * 2, f[1], dropout_p)

        self.upconv3 = nn.ConvTranspose2d(f[1], f[0], kernel_size=2, stride=2)
        self.dec3 = self.conv_block(f[0] * 2, f[0], dropout_p)

        self.out = nn.Conv2d(f[0], num_classes, kernel_size=1)
        self.pool = nn.MaxPool2d(2, 2)

    def conv_block(self, in_c, out_c, dropout_p=0.0):
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        return nn.Sequential(*layers)

    def forward(self, x):
        # print("input shape:", x.shape) # debug

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d1 = self.upconv1(b)
        d1 = torch.cat([TF.center_crop(e3, d1.shape[2:]), d1], dim=1)
        d1 = self.dec1(d1)

        d2 = self.upconv2(d1)
        d2 = torch.cat([TF.center_crop(e2, d2.shape[2:]), d2], dim=1)
        d2 = self.dec2(d2)

        d3 = self.upconv3(d2)
        d3 = torch.cat([TF.center_crop(e1, d3.shape[2:]), d3], dim=1)
        d3 = self.dec3(d3)

        return self.out(d3)
