import torch
import torch.nn as nn
import torch.nn.functional as F

class DilatedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=2, 
                 dilation=2, padding=None, activation='leaky_relu', use_bn=True):
        super(DilatedConv2d, self).__init__()
        
        if padding is None:
            padding = dilation * (kernel_size - 1) // 2
            
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, 
                             stride=stride, padding=padding, dilation=dilation)
        self.use_bn = use_bn
        if use_bn:
            self.bn = nn.BatchNorm2d(out_channels)
        
        if activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.3, inplace=True)
        elif activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            self.activation = None
    
    def forward(self, x):
        x = self.conv(x)
        if self.use_bn:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x

class DilatedConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=2, 
                 padding=2, output_padding=1, activation='leaky_relu', use_bn=True):
        super(DilatedConvTranspose2d, self).__init__()
        
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, 
                                               kernel_size, stride=stride,
                                               padding=padding, output_padding=output_padding)
        self.use_bn = use_bn
        if use_bn:
            self.bn = nn.BatchNorm2d(out_channels)
        
        if activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.3, inplace=True)
        elif activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            self.activation = None
    
    def forward(self, x):
        x = self.conv_transpose(x)
        if self.use_bn:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x

class Encoder(nn.Module):
    def __init__(self, input_channels=1, latent_dim=512):
        super(Encoder, self).__init__()
        
        self.noise_std = 0.0
        
        self.conv1 = DilatedConv2d(input_channels, 32, kernel_size=5, stride=2, dilation=2)
        self.conv2 = DilatedConv2d(32, 64, kernel_size=5, stride=2, dilation=2)
        self.conv3 = DilatedConv2d(64, 128, kernel_size=5, stride=2, dilation=2)
        self.conv4 = DilatedConv2d(128, 256, kernel_size=5, stride=2, dilation=2)
        self.conv5 = DilatedConv2d(256, 512, kernel_size=1, stride=2, dilation=1)
        
        # Calculate flatten size dynamically
        self.flatten_size = self._get_flatten_size()
        self.fc = nn.Linear(self.flatten_size, latent_dim)
        
    def _get_flatten_size(self):
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 160, 160)
            x = self._forward_conv(dummy_input)
            return x.numel()
    
    def _forward_conv(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return x
        
    def forward(self, x, add_noise=False):
        if add_noise and self.training:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        
        features = []
        
        x1 = self.conv1(x)
        features.append(x1)
        
        x2 = self.conv2(x1)
        features.append(x2)
        
        x3 = self.conv3(x2)
        features.append(x3)
        
        x4 = self.conv4(x3)
        features.append(x4)
        
        x5 = self.conv5(x4)
        features.append(x5)
        
        x_flat = x5.view(x5.size(0), -1)
        latent = self.fc(x_flat)
        
        return latent, features

class Decoder(nn.Module):
    def __init__(self, latent_dim=512, output_channels=1):
        super(Decoder, self).__init__()
        
        # Get encoder shape to match
        dummy_encoder = Encoder(1, latent_dim)
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 160, 160)
            _, features = dummy_encoder(dummy_input)
            self.reshape_size = features[-1].shape[1:]  # (C, H, W)
        
        self.fc = nn.Linear(latent_dim, features[-1].numel())
        
        # Fixed upsampling layers to get back to 160x160
        self.deconv1 = DilatedConvTranspose2d(512, 256, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.deconv2 = DilatedConvTranspose2d(256 + 256, 128, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.deconv3 = DilatedConvTranspose2d(128 + 128, 64, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.deconv4 = DilatedConvTranspose2d(64 + 64, 32, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.deconv5 = DilatedConvTranspose2d(32 + 32, 16, kernel_size=5, stride=2, padding=2, output_padding=1)
        
        self.final_conv = nn.Conv2d(16, output_channels, kernel_size=1, stride=1, padding=0)
        self.final_activation = nn.Tanh()
        
    def forward(self, latent, encoder_features):
        x = self.fc(latent)
        x = x.view(x.size(0), *self.reshape_size)
        
        # Upsample with skip connections
        x = self.deconv1(x)  # 5x5 -> 10x10
        x = torch.cat([x, encoder_features[3]], dim=1)  # Skip from conv4
        
        x = self.deconv2(x)  # 10x10 -> 20x20
        x = torch.cat([x, encoder_features[2]], dim=1)  # Skip from conv3
        
        x = self.deconv3(x)  # 20x20 -> 40x40
        x = torch.cat([x, encoder_features[1]], dim=1)  # Skip from conv2
        
        x = self.deconv4(x)  # 40x40 -> 80x80
        x = torch.cat([x, encoder_features[0]], dim=1)  # Skip from conv1
        
        x = self.deconv5(x)  # 80x80 -> 160x160
        
        x = self.final_conv(x)
        x = self.final_activation(x)
        
        return x

class Generator(nn.Module):
    def __init__(self, input_channels=1, latent_dim=512, output_channels=1):
        super(Generator, self).__init__()
        
        self.encoder = Encoder(input_channels, latent_dim)
        self.decoder = Decoder(latent_dim, output_channels)
        self.latent_dim = latent_dim
        
    def reparameterize(self, latent):
        mu = latent
        logvar = torch.zeros_like(latent)
        
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            constrained_latent = mu + eps * std
        else:
            constrained_latent = mu
            
        return constrained_latent, mu, logvar
    
    def forward(self, x, add_noise=False):
        latent, encoder_features = self.encoder(x, add_noise)
        constrained_latent, mu, logvar = self.reparameterize(latent)
        reconstructed = self.decoder(constrained_latent, encoder_features)
        
        return reconstructed, mu, logvar

class Discriminator(nn.Module):
    def __init__(self, input_channels=1):
        super(Discriminator, self).__init__()
        
        self.conv1 = DilatedConv2d(input_channels, 32, kernel_size=5, stride=2, dilation=2, use_bn=False)
        self.conv2 = DilatedConv2d(32, 64, kernel_size=5, stride=2, dilation=2)
        self.conv3 = DilatedConv2d(64, 128, kernel_size=5, stride=2, dilation=2)
        self.conv4 = DilatedConv2d(128, 256, kernel_size=5, stride=2, dilation=2, activation=None)
        
        # Calculate flatten size properly
        self.flatten_size = self._get_flatten_size()
        self.fc1 = nn.Linear(self.flatten_size, 1)
        self.sigmoid = nn.Sigmoid()
        
    def _get_flatten_size(self):
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 160, 160)
            x = self._forward_conv(dummy_input)
            return x.numel()
    
    def _forward_conv(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x
        
    def forward(self, x):
        x = self._forward_conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.sigmoid(x)
        return x

def test_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    generator = Generator(input_channels=1, latent_dim=512, output_channels=1).to(device)
    discriminator = Discriminator(input_channels=1).to(device)
    
    batch_size = 8
    sample_input = torch.randn(batch_size, 1, 160, 160).to(device)
    
    print("Testing Generator...")
    reconstructed, mu, logvar = generator(sample_input, add_noise=True)
    print(f"Input shape: {sample_input.shape}")
    print(f"Reconstructed shape: {reconstructed.shape}")
    
    print("\nTesting Discriminator...")
    disc_output = discriminator(reconstructed)
    print(f"Discriminator output shape: {disc_output.shape}")
    
    # Test with original input too
    disc_real = discriminator(sample_input)
    print(f"Discriminator real output shape: {disc_real.shape}")
    
    gen_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    disc_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    
    print(f"\nGenerator parameters: {gen_params:,}")
    print(f"Discriminator parameters: {disc_params:,}")
    
    return True

if __name__ == "__main__":
    test_models()
