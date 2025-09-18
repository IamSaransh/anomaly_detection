# ============================================================================
# TRAINING CONFIGURATION FOR ENHANCED CVAD-GAN
# ============================================================================

import torch

class Config:
    # Dataset Configuration
    DATASET_PATH = "./preprocessed_data"  # Path to preprocessed UCSD Peds1
    IMAGE_SIZE = (158, 238)  # Height, Width (UCSD Peds1 standard)
    INPUT_CHANNELS = 1  # Grayscale

    # Training Configuration
    BATCH_SIZE = 16
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.0002
    BETA1 = 0.5  # Adam optimizer beta1
    BETA2 = 0.999  # Adam optimizer beta2

    # Model Configuration
    BASE_CHANNELS = 64
    DILATION_RATES = [1, 2, 4, 8]  # For dilated convolutions

    # Loss Function Weights
    LAMBDA_RECON = 1.0  # Reconstruction loss weight
    LAMBDA_ADV = 0.1    # Adversarial loss weight
    LAMBDA_PERCEPTUAL = 0.1  # Perceptual loss weight

    # Training Strategy
    NOISE_FACTOR = 0.05  # White noise augmentation
    DISC_LR_FACTOR = 0.5  # Discriminator learning rate factor
    LR_DECAY_STEP = 30   # Learning rate decay step
    LR_DECAY_GAMMA = 0.5  # Learning rate decay factor

    # Evaluation Configuration
    ANOMALY_THRESHOLD = 0.02  # Threshold for anomaly detection
    SAVE_INTERVAL = 20  # Save model every N epochs

    # Hardware Configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 4  # DataLoader workers

    # Logging
    LOG_INTERVAL = 50  # Print log every N batches
    SAVE_SAMPLES = True  # Save sample reconstructions

    @classmethod
    def print_config(cls):
        print("Enhanced CVAD-GAN Configuration:")
        print("-" * 40)
        for attr in dir(cls):
            if not attr.startswith('_') and not callable(getattr(cls, attr)):
                if attr != 'print_config':
                    print(f"{attr}: {getattr(cls, attr)}")