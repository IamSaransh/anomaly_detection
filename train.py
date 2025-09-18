import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from models import Generator, Discriminator
from dataset import create_data_loaders
from config import Config
from utils import save_checkpoint, load_checkpoint, calculate_anomaly_score

class CVADGANTrainer:
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE
        
        # Initialize models
        self.generator = Generator(
            input_channels=config.INPUT_DIM[0],
            latent_dim=config.LATENT_DIM,
            output_channels=config.INPUT_DIM[0]
        ).to(self.device)
        
        self.discriminator = Discriminator(
            input_channels=config.INPUT_DIM[0]
        ).to(self.device)
        
        # Initialize optimizers
        self.g_optimizer = optim.Adam(
            self.generator.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2)
        )
        
        self.d_optimizer = optim.Adam(
            self.discriminator.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2)
        )
        
        # Loss functions
        self.bce_loss = nn.BCELoss()
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        
        # Create directories
        os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        
        # Tensorboard writer
        self.writer = SummaryWriter(os.path.join(config.RESULTS_DIR, 'logs'))
        
        # Training state
        self.start_epoch = 0
        self.best_loss = float('inf')
        
    def kl_divergence_loss(self, mu, logvar):
        """Calculate KL divergence loss for latent space constraint"""
        # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return kl_loss / mu.size(0)  # Average over batch
    
    def discriminator_loss(self, real_output, fake_output):
        """Calculate discriminator loss"""
        real_labels = torch.ones_like(real_output).to(self.device)
        fake_labels = torch.zeros_like(fake_output).to(self.device)
        
        real_loss = self.bce_loss(real_output, real_labels)
        fake_loss = self.bce_loss(fake_output, fake_labels)
        
        total_loss = real_loss + fake_loss
        return total_loss
    
    def generator_loss(self, fake_output, real_images, reconstructed_images, mu, logvar):
        """Calculate generator loss (adversarial + reconstruction + KL divergence)"""
        # Adversarial loss
        fake_labels = torch.ones_like(fake_output).to(self.device)
        adversarial_loss = self.bce_loss(fake_output, fake_labels)
        
        # Reconstruction losses
        l1_recon_loss = self.l1_loss(reconstructed_images, real_images)
        l2_recon_loss = self.l2_loss(reconstructed_images, real_images)
        
        # Combined reconstruction loss
        reconstruction_loss = (self.config.LAMBDA_1 * l1_recon_loss + 
                             self.config.LAMBDA_2 * l2_recon_loss)
        
        # KL divergence loss for latent space constraint
        kl_loss = self.kl_divergence_loss(mu, logvar)
        
        # Total generator loss
        total_loss = adversarial_loss + reconstruction_loss + self.config.BETA * kl_loss
        
        return total_loss, adversarial_loss, reconstruction_loss, kl_loss
    
    def train_step(self, real_images):
        """Single training step"""
        batch_size = real_images.size(0)
        real_images = real_images.to(self.device)
        
        # Set noise std for training
        self.generator.encoder.noise_std = self.config.NOISE_STD
        
        # ============ Train Discriminator ============
        self.d_optimizer.zero_grad()
        
        # Generate fake images
        with torch.no_grad():
            fake_images, _, _ = self.generator(real_images, add_noise=True)
        
        # Discriminator outputs
        real_output = self.discriminator(real_images)
        fake_output = self.discriminator(fake_images.detach())
        
        # Discriminator loss
        d_loss = self.discriminator_loss(real_output, fake_output)
        d_loss.backward()
        self.d_optimizer.step()
        
        # ============ Train Generator ============
        self.g_optimizer.zero_grad()
        
        # Generate fake images (with gradients)
        fake_images, mu, logvar = self.generator(real_images, add_noise=True)
        
        # Discriminator output for fake images
        fake_output = self.discriminator(fake_images)
        
        # Generator loss
        g_loss, adv_loss, recon_loss, kl_loss = self.generator_loss(
            fake_output, real_images, fake_images, mu, logvar
        )
        
        g_loss.backward()
        self.g_optimizer.step()
        
        return {
            'g_loss': g_loss.item(),
            'd_loss': d_loss.item(),
            'adv_loss': adv_loss.item(),
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item()
        }
    
    def validate(self, val_loader):
        """Validation step"""
        self.generator.eval()
        self.discriminator.eval()
        
        total_g_loss = 0
        total_d_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                real_images = batch.to(self.device)
                
                # Generate fake images
                fake_images, mu, logvar = self.generator(real_images, add_noise=False)
                
                # Discriminator outputs
                real_output = self.discriminator(real_images)
                fake_output = self.discriminator(fake_images)
                
                # Calculate losses
                d_loss = self.discriminator_loss(real_output, fake_output)
                g_loss, _, _, _ = self.generator_loss(
                    fake_output, real_images, fake_images, mu, logvar
                )
                
                total_g_loss += g_loss.item()
                total_d_loss += d_loss.item()
                num_batches += 1
        
        self.generator.train()
        self.discriminator.train()
        
        return total_g_loss / num_batches, total_d_loss / num_batches
    
    def check_stopping_criteria(self, val_loader, epoch):
        """Check subjective stopping criteria"""
        if val_loader is None:
            return False
        
        self.generator.eval()
        self.discriminator.eval()
        
        normal_scores = []
        recon_errors = []
        
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= 100:  # Limit validation samples
                    break
                    
                real_images = batch.to(self.device)
                
                # Generate reconstructions
                fake_images, _, _ = self.generator(real_images, add_noise=False)
                
                # Calculate reconstruction error
                recon_error = self.l2_loss(fake_images, real_images)
                recon_errors.append(recon_error.item())
                
                # Get discriminator score
                disc_score = self.discriminator(fake_images)
                normal_scores.append(disc_score.mean().item())
        
        avg_recon_error = np.mean(recon_errors)
        avg_normal_score = np.mean(normal_scores)
        
        # Check stopping criteria
        criteria_1 = avg_recon_error < self.config.EPSILON_1
        criteria_2 = avg_recon_error < self.config.EPSILON_2
        
        self.generator.train()
        self.discriminator.train()
        
        print(f"Stopping criteria check - Recon error: {avg_recon_error:.6f}, "
              f"Normal score: {avg_normal_score:.6f}")
        
        return criteria_1 and criteria_2
    
    def train(self, train_loader, val_loader=None, resume_from_checkpoint=None):
        """Main training loop"""
        
        if resume_from_checkpoint:
            self.load_checkpoint(resume_from_checkpoint)
            
        print(f"Starting training from epoch {self.start_epoch}")
        print(f"Device: {self.device}")
        print(f"Generator parameters: {sum(p.numel() for p in self.generator.parameters()):,}")
        print(f"Discriminator parameters: {sum(p.numel() for p in self.discriminator.parameters()):,}")
        
        for epoch in range(self.start_epoch, self.config.EPOCHS):
            start_time = time.time()
            
            # Training
            epoch_losses = {'g_loss': [], 'd_loss': [], 'adv_loss': [], 
                           'recon_loss': [], 'kl_loss': []}
            
            self.generator.train()
            self.discriminator.train()
            
            progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS}')
            
            for batch_idx, batch in enumerate(progress_bar):
                losses = self.train_step(batch)
                
                # Accumulate losses
                for key, value in losses.items():
                    epoch_losses[key].append(value)
                
                # Update progress bar
                progress_bar.set_postfix({
                    'G_loss': f"{losses['g_loss']:.4f}",
                    'D_loss': f"{losses['d_loss']:.4f}",
                    'Recon': f"{losses['recon_loss']:.4f}"
                })
            
            # Calculate average losses
            avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}
            
            # Validation
            val_g_loss, val_d_loss = 0, 0
            if val_loader:
                val_g_loss, val_d_loss = self.validate(val_loader)
            
            # Log to tensorboard
            self.writer.add_scalar('Train/Generator_Loss', avg_losses['g_loss'], epoch)
            self.writer.add_scalar('Train/Discriminator_Loss', avg_losses['d_loss'], epoch)
            self.writer.add_scalar('Train/Reconstruction_Loss', avg_losses['recon_loss'], epoch)
            self.writer.add_scalar('Train/KL_Loss', avg_losses['kl_loss'], epoch)
            
            if val_loader:
                self.writer.add_scalar('Val/Generator_Loss', val_g_loss, epoch)
                self.writer.add_scalar('Val/Discriminator_Loss', val_d_loss, epoch)
            
            # Print epoch results
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1:3d} | "
                  f"G_loss: {avg_losses['g_loss']:.4f} | "
                  f"D_loss: {avg_losses['d_loss']:.4f} | "
                  f"Recon: {avg_losses['recon_loss']:.4f} | "
                  f"KL: {avg_losses['kl_loss']:.4f} | "
                  f"Time: {epoch_time:.2f}s")
            
            # Save checkpoint
            if (epoch + 1) % 10 == 0 or avg_losses['g_loss'] < self.best_loss:
                if avg_losses['g_loss'] < self.best_loss:
                    self.best_loss = avg_losses['g_loss']
                
                self.save_checkpoint(epoch, avg_losses['g_loss'])
            
            # Check stopping criteria
            if val_loader and self.check_stopping_criteria(val_loader, epoch):
                print(f"Stopping criteria met at epoch {epoch+1}")
                break
        
        print("Training completed!")
        self.writer.close()
    
    def save_checkpoint(self, epoch, loss):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch + 1,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'loss': loss,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if loss == self.best_loss:
            best_path = os.path.join(self.config.CHECKPOINT_DIR, 'best_model.pth')
            torch.save(checkpoint, best_path)
            
        # Save individual models
        torch.save(self.generator.state_dict(), 
                  os.path.join(self.config.MODEL_SAVE_DIR, f'generator_epoch_{epoch+1}.pth'))
        torch.save(self.discriminator.state_dict(), 
                  os.path.join(self.config.MODEL_SAVE_DIR, f'discriminator_epoch_{epoch+1}.pth'))
        
        print(f"Checkpoint saved at epoch {epoch+1}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            self.generator.load_state_dict(checkpoint['generator_state_dict'])
            self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
            self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
            self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
            
            self.start_epoch = checkpoint['epoch']
            self.best_loss = checkpoint['loss']
            
            print(f"Checkpoint loaded from epoch {self.start_epoch}")
        else:
            print(f"No checkpoint found at {checkpoint_path}")

def main():
    """Main training function"""
    config = Config()
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        train_path=config.TRAIN_DIR,
        test_path=None,  # Can add validation path here
        batch_size=config.BATCH_SIZE,
        stacked=False,
        augment=True
    )
    
    # Initialize trainer
    trainer = CVADGANTrainer(config)
    
    # Start training
    trainer.train(train_loader, val_loader)

if __name__ == "__main__":
    main()