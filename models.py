import torch
import torch.nn as nn
import torch.nn.functional as F

class DilatedConv2d(nn.Module):
    """Dilated convolution layer with batch normalization and activation"""
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=2, 
                 dilation=2, padding=None, activation='leaky_relu', use_bn=True):
        super(DilatedConv2d, self).__init__()
        
        if padding is None:
            # Calculate padding to maintain spatial dimensions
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
    """Dilated transpose convolution layer"""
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
    """Generator Encoder with dilated convolutions and skip connections"""
    def __init__(self, input_channels=1, latent_dim=512):
        super(Encoder, self).__init__()
        
        # Add Gaussian noise layer
        self.noise_std = 0.0  # Will be set to non-zero during training
        
        # Dilated convolution layers
        self.conv1 = DilatedConv2d(input_channels, 32, kernel_size=5, stride=2, dilation=2)
        self.conv2 = DilatedConv2d(32, 64, kernel_size=5, stride=2, dilation=2)
        self.conv3 = DilatedConv2d(64, 128, kernel_size=5, stride=2, dilation=2)
        self.conv4 = DilatedConv2d(128, 256, kernel_size=5, stride=2, dilation=2)
        self.conv5 = DilatedConv2d(256, 512, kernel_size=1, stride=2, dilation=1)
        
        # Calculate the flattened size dynamically
        self.flatten_size = None
        self._initialize_flatten_size()
        
        # Fully connected layer to latent space
        self.fc = nn.Linear(self.flatten_size, latent_dim)
        
    def _initialize_flatten_size(self):
        """Calculate the flattened size after convolutions"""
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 160, 160)
            x = self.conv1(dummy_input)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            self.flatten_size = x.numel()
        
    def forward(self, x, add_noise=False):
        # Add Gaussian noise during training
        if add_noise and self.training:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        
        # Store intermediate features for skip connections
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
        
        # Flatten and pass through FC layer
        x_flat = x5.view(x5.size(0), -1)
        latent = self.fc(x_flat)
        
        return latent, features

class Decoder(nn.Module):
    """Generator Decoder with skip connections"""
    def __init__(self, latent_dim=512, output_channels=1, encoder_flatten_size=None):
        super(Decoder, self).__init__()
        
        # Get the reshape size from encoder
        if encoder_flatten_size is None:
            # Calculate dynamically
            with torch.no_grad():
                dummy_encoder = Encoder(1, latent_dim)
                dummy_input = torch.zeros(1, 1, 160, 160)
                _, features = dummy_encoder(dummy_input)
                encoder_flatten_size = features[-1].numel()
        
        # Reshape latent vector to feature map
        self.fc = nn.Linear(latent_dim, encoder_flatten_size)
        
        # Calculate reshape dimensions dynamically
        with torch.no_grad():
            dummy_encoder = Encoder(1, latent_dim)
            dummy_input = torch.zeros(1, 1, 160, 160)
            _, features = dummy_encoder(dummy_input)
            self.reshape_size = features[-1].shape[1:]  # (C, H, W)
        
        # Transpose convolution layers
        self.deconv1 = DilatedConvTranspose2d(512, 128, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.deconv2 = DilatedConvTranspose2d(128 + 256, 64, kernel_size=5, stride=2, padding=2, output_padding=1)  # +256 for skip connection
        self.deconv3 = DilatedConvTranspose2d(64 + 128, 32, kernel_size=5, stride=2, padding=2, output_padding=1)   # +128 for skip connection
        self.deconv4 = DilatedConvTranspose2d(32 + 64, 32, kernel_size=5, stride=2, padding=2, output_padding=1)    # +64 for skip connection
        
        # Final layer to output channels
        self.final_conv = nn.Conv2d(32, output_channels, kernel_size=1, stride=1, padding=0)
        self.final_activation = nn.Tanh()
        
    def forward(self, latent, encoder_features):
        # Reshape latent vector to feature map
        x = self.fc(latent)
        x = x.view(x.size(0), *self.reshape_size)
        
        # Decoder with skip connections
        x = self.deconv1(x)
        
        # Skip connection from encoder conv4
        x = torch.cat([x, encoder_features[3]], dim=1)
        x = self.deconv2(x)
        
        # Skip connection from encoder conv3  
        x = torch.cat([x, encoder_features[2]], dim=1)
        x = self.deconv3(x)
        
        # Skip connection from encoder conv2
        x = torch.cat([x, encoder_features[1]], dim=1)
        x = self.deconv4(x)
        
        # Final output
        x = self.final_conv(x)
        x = self.final_activation(x)
        
        return x

class Generator(nn.Module):
    """Complete Generator (Encoder + Decoder) with constrained latent space"""
    def __init__(self, input_channels=1, latent_dim=512, output_channels=1):
        super(Generator, self).__init__()
        
        self.encoder = Encoder(input_channels, latent_dim)
        self.decoder = Decoder(latent_dim, output_channels, self.encoder.flatten_size)
        self.latent_dim = latent_dim
        
    def reparameterize(self, latent):
        """Apply reparameterization trick for latent space constraint"""
        # This constrains the latent space to follow standard normal distribution
        mu = latent
        logvar = torch.zeros_like(latent)  # Assume fixed variance for simplicity
        
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            constrained_latent = mu + eps * std
        else:
            constrained_latent = mu
            
        return constrained_latent, mu, logvar
    
    def forward(self, x, add_noise=False):
        # Encode
        latent, encoder_features = self.encoder(x, add_noise)
        
        # Apply latent space constraint
        constrained_latent, mu, logvar = self.reparameterize(latent)
        
        # Decode
        reconstructed = self.decoder(constrained_latent, encoder_features)
        
        return reconstructed, mu, logvar

class Discriminator(nn.Module):
    """Discriminator network for distinguishing real vs reconstructed frames"""
    def __init__(self, input_channels=1):
        super(Discriminator, self).__init__()
        
        # Dilated convolution layers
        self.conv1 = DilatedConv2d(input_channels, 32, kernel_size=5, stride=2, dilation=2, use_bn=False)
        self.conv2 = DilatedConv2d(32, 64, kernel_size=5, stride=2, dilation=2)
        self.conv3 = DilatedConv2d(64, 128, kernel_size=5, stride=2, dilation=2)
        self.conv4 = DilatedConv2d(128, 256, kernel_size=5, stride=2, dilation=2, activation=None)
        
        # Calculate flattened size dynamically
        self.flatten_size = None
        self._initialize_flatten_size()
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flatten_size, 1)
        self.sigmoid = nn.Sigmoid()
        
    def _initialize_flatten_size(self):
        """Calculate the flattened size after convolutions"""
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 160, 160)
            x = self.conv1(dummy_input)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            self.flatten_size = x.numel()
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Final classification
        x = self.fc1(x)
        x = self.sigmoid(x)
        
        return x

def test_models():
    """Test the model architectures"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create models
    generator = Generator(input_channels=1, latent_dim=512, output_channels=1).to(device)
    discriminator = Discriminator(input_channels=1).to(device)
    
    # Test with sample input
    batch_size = 2
    sample_input = torch.randn(batch_size, 1, 160, 160).to(device)
    
    print("Testing Generator...")
    reconstructed, mu, logvar = generator(sample_input, add_noise=True)
    print(f"Input shape: {sample_input.shape}")
    print(f"Reconstructed shape: {reconstructed.shape}")
    print(f"Latent mu shape: {mu.shape}")
    print(f"Latent logvar shape: {logvar.shape}")
    
    print("\nTesting Discriminator...")
    disc_output = discriminator(sample_input)
    print(f"Discriminator output shape: {disc_output.shape}")
    
    # Count parameters
    gen_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    disc_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    
    print(f"\nGenerator parameters: {gen_params:,}")
    print(f"Discriminator parameters: {disc_params:,}")
    print(f"Total parameters: {gen_params + disc_params:,}")
    
    # Print actual dimensions for debugging
    print(f"\nEncoder flatten size: {generator.encoder.flatten_size}")
    print(f"Discriminator flatten size: {discriminator.flatten_size}")
    print(f"Decoder reshape size: {generator.decoder.reshape_size}")

if __name__ == "__main__":
    test_models()