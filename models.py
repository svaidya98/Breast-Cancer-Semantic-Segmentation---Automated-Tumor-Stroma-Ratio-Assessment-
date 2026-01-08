'''
Script defining the 4 possible models that can be used for this pipeline. Also defines the custom UNet architecture.
'''
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

#Defines Mish activation function
class Mish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.tanh(nn.functional.softplus(x))

#Defines structure of a SE Block
class SEBlock(nn.Module):
    def __init__(self, channel, reduction = 16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias = False),
            nn.ReLU(inplace = True),
            nn.Linear(channel // reduction, channel, bias = False),
            nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

#Defines structure of an Attention Block
class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size = 1, stride = 1, padding = 0, bias = True),
            nn.BatchNorm2d(F_int))
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size = 1, stride = 1, padding = 0, bias = True),
            nn.BatchNorm2d(F_int))
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size = 1, stride = 1, padding = 0, bias = True),
            nn.BatchNorm2d(1),
            nn.Sigmoid())
        self.relu = nn.ReLU(inplace = True)

    def forward(self, g, x):
        #g: Gating signal (from the layer below/upsampled)
        #x: Skip connection (from the encoder)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

#Defines customizable UNet architecture
class CustomUNet(nn.Module):
    def __init__(self, in_channels = 3, out_classes = 5):
        super(CustomUNet, self).__init__()
        # Encoder
        self.enc1 = self.conv_block(in_channels, 32, dropout_prob = 0.1)
        self.pool1 = nn.MaxPool2d(kernel_size = 2, stride = 2)

        self.enc2 = self.conv_block(32, 64, dropout_prob = 0.1)
        self.pool2 = nn.MaxPool2d(kernel_size = 2, stride = 2)

        self.enc3 = self.conv_block(64, 128, dropout_prob = 0.2)
        self.pool3 = nn.MaxPool2d(kernel_size = 2, stride = 2)

        self.enc4 = self.conv_block(128, 256, dropout_prob = 0.2)
        self.pool4 = nn.MaxPool2d(kernel_size = 2, stride = 2)

        # Bottleneck
        self.bottleneck = self.conv_block(256, 512, dropout_prob = 0.5)
        
        # Decoder with Attention Gates
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size = 2, stride = 2)
        self.att4 = AttentionBlock(F_g = 256, F_l = 256, F_int = 128)
        self.dec4 = self.conv_block(256 + 256, 256, dropout_prob = 0.2)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size = 2, stride = 2)
        self.att3 = AttentionBlock(F_g = 128, F_l = 128, F_int = 64)
        self.dec3 = self.conv_block(128 + 128, 128, dropout_prob = 0.2)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size = 2, stride = 2)
        self.att2 = AttentionBlock(F_g = 64, F_l = 64, F_int = 32)
        self.dec2 = self.conv_block(64 + 64, 64, dropout_prob = 0.1)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size = 2, stride = 2)
        self.att1 = AttentionBlock(F_g = 32, F_l = 32, F_int = 16)
        self.dec1 = self.conv_block(32 + 32, 32, dropout_prob = 0.1)

        self.final = nn.Conv2d(32, out_classes, kernel_size = 1)

    def conv_block(self, in_c, out_c, dropout_prob = 0.0):
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_c),
            Mish(),]
        if dropout_prob > 0:
            layers.append(nn.Dropout2d(p = dropout_prob))
            
        layers.extend([
            nn.Conv2d(out_c, out_c, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_c),
            nn.Mish(),
            SEBlock(out_c, reduction = 16)])
        
        return nn.Sequential(*layers)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)
        
        #Bottleneck
        b = self.bottleneck(p4)
        
        # Decoder
        d4 = self.up4(b)
        x4 = self.att4(g = d4, x = e4)
        d4 = torch.cat((x4, d4), dim = 1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        x3 = self.att3(g = d3, x = e3)
        d3 = torch.cat((x3, d3), dim = 1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        x2 = self.att2(g = d2, x = e2)
        d2 = torch.cat((x2, d2), dim = 1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        x1 = self.att1(g = d1, x = e1)
        d1 = torch.cat((x1, d1), dim = 1)
        d1 = self.dec1(d1)
        
        return self.final(d1)

#Contains the established models
class BCSSModel(nn.Module):
    def __init__(self, arch: str, encoder_name: str, in_channels = 3, out_classes = 5, **kwargs):
        super(BCSSModel, self).__init__()
        if arch == 'Custom':
            print(f'Initializing Custom SimpleUNet (No pre-training)')
            self.model = CustomUNet(in_channels = in_channels, out_classes = out_classes)
        else:
            model_map = {
                'Unet': smp.Unet,
                'DeepLabV3': smp.DeepLabV3Plus,
                'MAnet': smp.MAnet
            }
            
            if arch not in model_map:
                raise ValueError(f"Architecture '{arch}' not found.")
                
            self.model = model_map[arch](
                encoder_name = encoder_name,
                encoder_weights = 'imagenet',
                in_channels = in_channels,
                classes = out_classes,
                **kwargs
            )
        
    def forward(self, images):
        return self.model(images)
