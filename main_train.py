#!/usr/bin/env python3
"""
Example training script for CVAD-GAN
This script demonstrates how to train the CVAD-GAN model on your dataset
"""

import os
import sys
import argparse
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from train import CVADGANTrainer
from dataset import create_data_loaders
from utils import print_device_info, setup_logging

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train CVAD-GAN for Video Anomaly Detection')
    
    # Data arguments
    parser.add_argument('--train_dir', type=str, required=True,
                        help='Path to training data (e.g., /path/to/train/*/*)')
    parser.add_argument('--val_dir', type=str, default=None,
                        help='Path to validation data (optional)')
    
    # Model arguments
    parser.add_argument('--latent_dim', type=int, default=512,
                        help='Latent space dimension (default: 512)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size (default: 8)')
    parser.add_argument('--epochs', type=int, default=400,
                        help='Number of training epochs (default: 400)')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    
    # Training arguments
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save_dir', type=str, default='./experiments',
                        help='Directory to save models and results')
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Log interval for training progress')
    parser.add_argument('--save_interval', type=int, default=50,
                        help='Save interval for model checkpoints')
    
    # Hardware arguments
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device ID (default: 0)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    
    # Loss weights
    parser.add_argument('--lambda1', type=float, default=0.6,
                        help='L1 loss weight (default: 0.6)')
    parser.add_argument('--lambda2', type=float, default=0.4,
                        help='L2 loss weight (default: 0.4)')
    parser.add_argument('--beta', type=float, default=1.0,
                        help='KL divergence weight (default: 1.0)')
    
    # Data augmentation
    parser.add_argument('--no_augment', action='store_true',
                        help='Disable data augmentation')
    parser.add_argument('--noise_std', type=float, default=1.0,
                        help='Gaussian noise standard deviation (default: 1.0)')
    
    return parser.parse_args()

def main():
    """Main training function"""
    args = parse_args()
    
    # Setup device
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f'cuda:{args.gpu}')
        cudnn.benchmark = True
    else:
        device = torch.device('cpu')
    
    print("CVAD-GAN Training")
    print("=" * 50)
    print_device_info()
    
    # Create experiment directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(os.path.join(args.save_dir, 'logs'))
    logger.info(f"Starting CVAD-GAN training with arguments: {args}")
    
    # Update config with command line arguments
    config = Config()
    config.TRAIN_DIR = args.train_dir
    config.LATENT_DIM = args.latent_dim
    config.BATCH_SIZE = args.batch_size
    config.EPOCHS = args.epochs
    config.LEARNING_RATE = args.lr
    config.LAMBDA_1 = args.lambda1
    config.LAMBDA_2 = args.lambda2
    config.BETA = args.beta
    config.NOISE_STD = args.noise_std
    config.DEVICE = device
    config.MODEL_SAVE_DIR = os.path.join(args.save_dir, 'models')
    config.CHECKPOINT_DIR = os.path.join(args.save_dir, 'checkpoints')
    config.RESULTS_DIR = os.path.join(args.save_dir, 'results')
    
    # Create data loaders
    print("\nCreating data loaders...")
    try:
        train_loader, val_loader = create_data_loaders(
            train_path=config.TRAIN_DIR,
            test_path=args.val_dir,
            batch_size=config.BATCH_SIZE,
            num_workers=args.num_workers,
            stacked=False,
            augment=not args.no_augment
        )
        
        print(f"Training samples: {len(train_loader.dataset)}")
        if val_loader:
            print(f"Validation samples: {len(val_loader.dataset)}")
        
    except Exception as e:
        logger.error(f"Error creating data loaders: {e}")
        print(f"Error: Could not create data loaders. Check your data path: {config.TRAIN_DIR}")
        return
    
    # Initialize trainer
    print("\nInitializing CVAD-GAN trainer...")
    trainer = CVADGANTrainer(config)
    
    # Log model information
    logger.info(f"Generator parameters: {sum(p.numel() for p in trainer.generator.parameters()):,}")
    logger.info(f"Discriminator parameters: {sum(p.numel() for p in trainer.discriminator.parameters()):,}")
    
    # Start training
    print("\nStarting training...")
    try:
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            resume_from_checkpoint=args.resume
        )
        
        print("\n" + "=" * 50)
        print("Training completed successfully!")
        print(f"Models saved in: {config.MODEL_SAVE_DIR}")
        print(f"Checkpoints saved in: {config.CHECKPOINT_DIR}")
        print(f"Results saved in: {config.RESULTS_DIR}")
        
        logger.info("Training completed successfully!")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        logger.info("Training interrupted by user")
        
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        logger.error(f"Training failed with error: {e}")
        raise

if __name__ == '__main__':
    main()