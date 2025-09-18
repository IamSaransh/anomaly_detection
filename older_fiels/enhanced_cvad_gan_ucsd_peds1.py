import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
import cv2
import os
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# ENHANCED CVAD-GAN - PRODUCTION VERSION (DEBUG PRINTS REMOVED)
# ============================================================================

class MultiScaleAttention(nn.Module):
    def __init__(self, channels):
        super(MultiScaleAttention, self).__init__()
        self.spatial_attention = SpatialAttention(channels)
        self.channel_attention = ChannelAttention(channels)

    def forward(self, x):
        spatial_att = self.spatial_attention(x)
        x = x * spatial_att
        channel_att = self.channel_attention(x)
        x = x * channel_att
        return x

class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_pool, max_pool], dim=1)
        attention = self.conv(attention)
        return self.sigmoid(attention)

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        reduced_channels = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced_channels),
            nn.ReLU(),
            nn.Linear(reduced_channels, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        avg_pool = self.avg_pool(x).view(b, c)
        max_pool = self.max_pool(x).view(b, c)
        avg_att = self.fc(avg_pool).view(b, c, 1, 1)
        max_att = self.fc(max_pool).view(b, c, 1, 1)
        attention = avg_att + max_att
        return attention

class DeformableDilatedBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation_rate=2, kernel_size=3):
        super(DeformableDilatedBlock, self).__init__()
        padding = dilation_rate * (kernel_size - 1) // 2

        self.dilated_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, 
            padding=padding, dilation=dilation_rate, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dilated_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class EnhancedGenerator(nn.Module):
    def __init__(self, input_channels=1, base_channels=64):
        super(EnhancedGenerator, self).__init__()

        # Encoder
        self.encoder1 = DeformableDilatedBlock(input_channels, base_channels, dilation_rate=1)
        self.encoder2 = DeformableDilatedBlock(base_channels, base_channels*2, dilation_rate=2)
        self.encoder3 = DeformableDilatedBlock(base_channels*2, base_channels*4, dilation_rate=4)
        self.encoder4 = DeformableDilatedBlock(base_channels*4, base_channels*8, dilation_rate=8)

        # Attention
        self.attention1 = MultiScaleAttention(base_channels)
        self.attention2 = MultiScaleAttention(base_channels*2)
        self.attention3 = MultiScaleAttention(base_channels*4)
        self.attention4 = MultiScaleAttention(base_channels*8)

        # Pooling
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels*8, base_channels*16, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels*16),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels*16, base_channels*8, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels*8),
            nn.ReLU(inplace=True)
        )

        # Decoder with corrected channels
        self.upconv4 = nn.ConvTranspose2d(base_channels*8, base_channels*4, 2, stride=2, bias=False)
        self.decoder4 = DeformableDilatedBlock(base_channels*12, base_channels*4, dilation_rate=4)  # 768 channels

        self.upconv3 = nn.ConvTranspose2d(base_channels*4, base_channels*2, 2, stride=2, bias=False)  
        self.decoder3 = DeformableDilatedBlock(base_channels*6, base_channels*2, dilation_rate=2)   # 384 channels

        self.upconv2 = nn.ConvTranspose2d(base_channels*2, base_channels, 2, stride=2, bias=False)
        self.decoder2 = DeformableDilatedBlock(base_channels*3, base_channels, dilation_rate=1)     # 192 channels

        self.upconv1 = nn.ConvTranspose2d(base_channels, base_channels, 2, stride=2, bias=False)
        self.decoder1 = DeformableDilatedBlock(base_channels*2, base_channels, dilation_rate=1)     # 128 channels

        # Final output
        self.final_conv = nn.Conv2d(base_channels, input_channels, 1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        input_size = x.size()

        # Encoder with attention
        e1 = self.encoder1(x)
        e1_att = self.attention1(e1)
        p1 = self.pool(e1_att)

        e2 = self.encoder2(p1)
        e2_att = self.attention2(e2)
        p2 = self.pool(e2_att)

        e3 = self.encoder3(p2)
        e3_att = self.attention3(e3)
        p3 = self.pool(e3_att)

        e4 = self.encoder4(p3)
        e4_att = self.attention4(e4)
        p4 = self.pool(e4_att)

        # Bottleneck
        bottleneck = self.bottleneck(p4)

        # Decoder with size matching
        up4 = self.upconv4(bottleneck)
        if up4.size()[2:] != e4_att.size()[2:]:
            up4 = F.interpolate(up4, size=e4_att.size()[2:], mode='bilinear', align_corners=False)
        merge4 = torch.cat([up4, e4_att], dim=1)
        d4 = self.decoder4(merge4)

        up3 = self.upconv3(d4)
        if up3.size()[2:] != e3_att.size()[2:]:
            up3 = F.interpolate(up3, size=e3_att.size()[2:], mode='bilinear', align_corners=False)
        merge3 = torch.cat([up3, e3_att], dim=1)
        d3 = self.decoder3(merge3)

        up2 = self.upconv2(d3)
        if up2.size()[2:] != e2_att.size()[2:]:
            up2 = F.interpolate(up2, size=e2_att.size()[2:], mode='bilinear', align_corners=False)
        merge2 = torch.cat([up2, e2_att], dim=1)
        d2 = self.decoder2(merge2)

        up1 = self.upconv1(d2)
        if up1.size()[2:] != e1_att.size()[2:]:
            up1 = F.interpolate(up1, size=e1_att.size()[2:], mode='bilinear', align_corners=False)
        merge1 = torch.cat([up1, e1_att], dim=1)
        d1 = self.decoder1(merge1)

        # Final output
        output = self.final_conv(d1)
        if output.size()[2:] != input_size[2:]:
            output = F.interpolate(output, size=input_size[2:], mode='bilinear', align_corners=False)
        output = self.tanh(output)

        return output

class EnhancedDiscriminator(nn.Module):
    def __init__(self, input_channels=1, base_channels=64):
        super(EnhancedDiscriminator, self).__init__()

        self.features = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(input_channels, base_channels, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(base_channels, base_channels*2, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(base_channels*2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(base_channels*2, base_channels*4, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(base_channels*4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(base_channels*4, base_channels*8, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(base_channels*8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.utils.spectral_norm(nn.Linear(base_channels*8, 1)),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.features(x)
        output = self.classifier(features)
        return output

class SimplePerceptualLoss(nn.Module):
    def __init__(self):
        super(SimplePerceptualLoss, self).__init__()
        self.mse_loss = nn.MSELoss()

    def forward(self, input, target):
        input_grad_x = torch.abs(input[:, :, :, 1:] - input[:, :, :, :-1])
        input_grad_y = torch.abs(input[:, :, 1:, :] - input[:, :, :-1, :])
        target_grad_x = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
        target_grad_y = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
        grad_loss_x = self.mse_loss(input_grad_x, target_grad_x)
        grad_loss_y = self.mse_loss(input_grad_y, target_grad_y)
        return grad_loss_x + grad_loss_y

class EnhancedLoss(nn.Module):
    def __init__(self, lambda_recon=1.0, lambda_adv=0.1, lambda_perceptual=0.1):
        super(EnhancedLoss, self).__init__()
        self.lambda_recon = lambda_recon
        self.lambda_adv = lambda_adv
        self.lambda_perceptual = lambda_perceptual

        self.l1_loss = nn.L1Loss()
        self.bce_loss = nn.BCELoss()
        self.perceptual_loss = SimplePerceptualLoss()

    def forward(self, real_frames, recon_frames, disc_real, disc_fake):
        recon_loss = self.l1_loss(recon_frames, real_frames)

        real_labels = torch.ones_like(disc_real)
        fake_labels = torch.zeros_like(disc_fake)

        d_loss_real = self.bce_loss(disc_real, real_labels)
        d_loss_fake = self.bce_loss(disc_fake, fake_labels)
        d_loss = (d_loss_real + d_loss_fake) * 0.5

        g_loss = self.bce_loss(disc_fake, real_labels)
        perceptual_loss = self.perceptual_loss(recon_frames, real_frames)

        total_g_loss = (self.lambda_recon * recon_loss + 
                       self.lambda_adv * g_loss + 
                       self.lambda_perceptual * perceptual_loss)

        return total_g_loss, d_loss, recon_loss, g_loss, perceptual_loss

class UCSDPeds1Dataset(Dataset):
    def __init__(self, root_dir, transform=None, is_train=True, target_size=(158, 238)):
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train
        self.target_size = target_size

        if is_train:
            self.data_dir = os.path.join(root_dir, 'Train')
        else:
            self.data_dir = os.path.join(root_dir, 'Test')

        self.frames = self._load_frames()

    def _load_frames(self):
        frames = []
        if os.path.exists(self.data_dir):
            for video_folder in sorted(os.listdir(self.data_dir)):
                video_path = os.path.join(self.data_dir, video_folder)
                if os.path.isdir(video_path):
                    for frame_file in sorted(os.listdir(video_path)):
                        if frame_file.lower().endswith(('.png', '.jpg', '.tif', '.jpeg')):
                            frames.append(os.path.join(video_path, frame_file))
        return frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame_path = self.frames[idx]

        try:
            frame = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
            if frame is None:
                frame = Image.open(frame_path).convert('L')
                frame = np.array(frame)

            frame = cv2.resize(frame, (self.target_size[1], self.target_size[0]))
            frame = frame.astype(np.float32) / 255.0
            frame = (frame - 0.5) / 0.5
            frame = torch.from_numpy(frame).unsqueeze(0)

            if self.transform:
                frame = self.transform(frame)

        except Exception as e:
            print(f"Error loading frame {frame_path}: {e}")
            frame = torch.zeros(1, self.target_size[0], self.target_size[1])

        return frame, frame_path

def add_white_noise(x, noise_factor=0.1):
    noise = torch.randn_like(x) * noise_factor
    return torch.clamp(x + noise, -1, 1)

def train_enhanced_cvad_gan(data_dir, num_epochs=5, batch_size=8, lr=0.0002):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    train_dataset = UCSDPeds1Dataset(data_dir, is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Batches per epoch: {len(train_loader)}")

    # Models
    generator = EnhancedGenerator().to(device)
    discriminator = EnhancedDiscriminator().to(device)
    criterion = EnhancedLoss().to(device)

    # Optimizers
    g_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=lr*0.5, betas=(0.5, 0.999))

    # Schedulers
    g_scheduler = optim.lr_scheduler.StepLR(g_optimizer, step_size=30, gamma=0.5)
    d_scheduler = optim.lr_scheduler.StepLR(d_optimizer, step_size=30, gamma=0.5)

    # Training
    generator.train()
    discriminator.train()

    g_losses = []
    d_losses = []

    print(f"\nStarting training for {num_epochs} epochs...")

    for epoch in range(num_epochs):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0

        for batch_idx, (real_frames, _) in enumerate(train_loader):
            real_frames = real_frames.to(device)
            noisy_frames = add_white_noise(real_frames, noise_factor=0.05)

            # Train Generator
            g_optimizer.zero_grad()
            fake_frames = generator(noisy_frames)
            disc_real = discriminator(real_frames)
            disc_fake = discriminator(fake_frames)
            g_loss, d_loss, recon_loss, adv_loss, perceptual_loss = criterion(
                real_frames, fake_frames, disc_real, disc_fake
            )
            g_loss.backward()
            g_optimizer.step()

            # Train Discriminator
            d_optimizer.zero_grad()
            fake_frames_d = generator(noisy_frames).detach()
            disc_real_d = discriminator(real_frames)
            disc_fake_d = discriminator(fake_frames_d)
            real_labels = torch.ones_like(disc_real_d) * 0.9
            fake_labels = torch.zeros_like(disc_fake_d) + 0.1
            d_loss_real = F.binary_cross_entropy(disc_real_d, real_labels)
            d_loss_fake = F.binary_cross_entropy(disc_fake_d, fake_labels)
            d_loss_total = (d_loss_real + d_loss_fake) * 0.5
            d_loss_total.backward()
            d_optimizer.step()

            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss_total.item()

            # Print progress every 100 batches
            if batch_idx % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}]')
                print(f'G_Loss: {g_loss.item():.4f}, D_Loss: {d_loss_total.item():.4f}, '
                      f'Recon: {recon_loss.item():.4f}, Adv: {adv_loss.item():.4f}, '
                      f'Perceptual: {perceptual_loss.item():.4f}')

        # Update learning rates
        g_scheduler.step()
        d_scheduler.step()

        # Average losses
        avg_g_loss = epoch_g_loss / len(train_loader)
        avg_d_loss = epoch_d_loss / len(train_loader)
        g_losses.append(avg_g_loss)
        d_losses.append(avg_d_loss)

        print(f'\nEpoch [{epoch+1}/{num_epochs}] Complete - Avg G_Loss: {avg_g_loss:.4f}, Avg D_Loss: {avg_d_loss:.4f}')

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'g_optimizer_state_dict': g_optimizer.state_dict(),
            'd_optimizer_state_dict': d_optimizer.state_dict(),
            'g_losses': g_losses,
            'd_losses': d_losses,
        }, f'enhanced_cvad_gan_epoch_{epoch+1}.pth')
        print(f'Checkpoint saved: enhanced_cvad_gan_epoch_{epoch+1}.pth')

    return generator, discriminator, g_losses, d_losses

def evaluate_model(generator, data_dir, threshold=0.02):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator.eval()

    test_dataset = UCSDPeds1Dataset(data_dir, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

    anomaly_scores = []

    print(f"Evaluating on {len(test_dataset)} test frames...")

    with torch.no_grad():
        for i, (frames, _) in enumerate(test_loader):
            frames = frames.to(device)
            reconstructed = generator(frames)
            anomaly_score = F.l1_loss(frames, reconstructed, reduction='mean').item()
            anomaly_scores.append(anomaly_score)

            if (i + 1) % 500 == 0:
                print(f"Processed {i + 1}/{len(test_dataset)} frames")

    anomaly_scores = np.array(anomaly_scores)

    # Statistics
    mean_score = np.mean(anomaly_scores)
    std_score = np.std(anomaly_scores)

    print(f"\nAnomaly Score Statistics:")
    print(f"Mean: {mean_score:.6f}")
    print(f"Std: {std_score:.6f}")
    print(f"Min: {np.min(anomaly_scores):.6f}")
    print(f"Max: {np.max(anomaly_scores):.6f}")

    # Predictions
    predictions = (anomaly_scores > threshold).astype(int)
    num_anomalies = np.sum(predictions)

    print(f"\nDetected {num_anomalies} anomalies out of {len(anomaly_scores)} frames")
    print(f"Anomaly rate: {100 * num_anomalies / len(anomaly_scores):.2f}%")

    return anomaly_scores, predictions

#───────────────
# Load ground-truth labels
#───────────────
def load_ucsd_ped1_gt(test_dir):
    labels = []
    for i in range(1, 37):
        vid = f"Test{i:03d}"
        vf = sorted(f for f in os.listdir(os.path.join(test_dir, vid)) if f.endswith('.tif'))
        gt = os.path.join(test_dir, f"{vid}_gt")
        if os.path.exists(gt):
            gfs = sorted(f for f in os.listdir(gt) if f.endswith(('.bmp','.tif')))
            assert len(vf)==len(gfs)
            for gf in gfs:
                m = cv2.imread(os.path.join(gt, gf), cv2.IMREAD_GRAYSCALE)
                labels.append(int((m>0).any()))
        else:
            labels += [0]*len(vf)
    return np.array(labels, dtype=np.uint8)

def evaluate_checkpoint(checkpoint_path, test_dir, bs=1, device='cuda'):
    # Load generator
    gen = EnhancedGenerator().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    gen.load_state_dict(ckpt['generator_state_dict'])
    gen.eval()

    # Load ground truth
    y_true = load_ucsd_ped1_gt(test_dir)

    # Generate anomaly scores
    scores = []
    idx = 0
    for i in range(1, 37):
        vid = f"Test{i:03d}"
        frames = sorted(f for f in os.listdir(os.path.join(test_dir, vid)) if f.endswith('.tif'))
        for f in frames:
            img = cv2.imread(os.path.join(test_dir, vid, f), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (238,158)).astype(np.float32)/255.0
            img = (img-0.5)/0.5
            x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                r = gen(x)
            # L1 reconstruction error
            score = F.l1_loss(r, x, reduction='mean').item()
            scores.append(score)
            idx += 1

    y_score = np.array(scores, dtype=np.float32)

    # Compute AUC
    auc_score = roc_auc_score(y_true, y_score)

    # Compute EER
    fpr, tpr, thr = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    eer_threshold = thr[np.nanargmin(np.absolute(fnr - fpr))]
    eer = fpr[np.nanargmin(np.absolute(fnr - fpr))]
    
    # Compute Precision-Recall AUC
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)

    return {
        'AUC': auc_score,
        'EER': eer,
        'Threshold': eer_threshold,
        'PR_AUC': pr_auc
    }

def main():
    # Configuration for actual training
    DATA_DIR = r"/data/anomoly_detection/UCSD_Anomaly_Dataset.v1p2/UCSDped1/"
    NUM_EPOCHS = 100      # 5 epochs for initial training
    BATCH_SIZE = 32      # Reasonable batch size
    LEARNING_RATE = 0.0002

    print("Enhanced CVAD-GAN for UCSD Peds1 Dataset - PRODUCTION MODE")
    print("=" * 70)

    if not os.path.exists(DATA_DIR):
        print(f"Dataset not found at {DATA_DIR}")
        return

    # Train
    print("Starting training...")
    generator, discriminator, g_losses, d_losses = train_enhanced_cvad_gan(
        DATA_DIR, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE
    )

    # Plot losses
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(g_losses, label='Generator Loss', color='blue')
    plt.title('Generator Loss During Training')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(d_losses, label='Discriminator Loss', color='red')
    plt.title('Discriminator Loss During Training')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_losses_production.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Evaluate
    print("\nEvaluating model...")
    anomaly_scores, predictions = evaluate_model(generator, DATA_DIR)

    # Plot anomaly scores
    plt.figure(figsize=(15, 5))
    plt.plot(anomaly_scores, alpha=0.7)
    plt.title('Anomaly Scores Over Test Frames')
    plt.xlabel('Frame Index')
    plt.ylabel('Anomaly Score')
    plt.axhline(y=0.02, color='r', linestyle='--', label='Threshold = 0.02')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('anomaly_scores_production.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n🎉 Training and evaluation completed successfully!")
    print("✅ Model checkpoints saved")
    print("✅ Training plots saved")
    print("✅ Anomaly detection results saved")

if __name__ == "__main__":
    main()
    import cv2
    from torch import nn

    test_dir = "/data/anomoly_detection/UCSD_Anomaly_Dataset.v1p2/UCSDped1/Test/"
    checkpoint = f"enhanced_cvad_gan_epoch_100.pth"

    metrics = evaluate_checkpoint(checkpoint, test_dir, bs=1, device='cuda')
    print("Evaluation Metrics:")
    print(f"  AUC   : {metrics['AUC']*100:.2f}%")
    print(f"  EER   : {metrics['EER']*100:.2f}%")
    print(f"  PR-AUC: {metrics['PR_AUC']*100:.2f}%")
    print(f"  EER Threshold: {metrics['Threshold']:.4f}")
    
    # Save results into a text file
    save_path = "evaluation_metrics.txt"
    with open(save_path, "w") as f:
        f.write("Evaluation Metrics\n")
        f.write("==================\n")
        f.write(f"AUC         : {metrics['AUC']*100:.2f}%\n")
        f.write(f"EER         : {metrics['EER']*100:.2f}%\n")
        f.write(f"PR-AUC      : {metrics['PR_AUC']*100:.2f}%\n")
        f.write(f"EER Threshold: {metrics['Threshold']:.4f}\n")

    print(f"\n✅ Metrics saved to {os.path.abspath(save_path)}")
