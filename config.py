# Configuration file for CVAD-GAN PyTorch implementation
import torch

class Config:
    # Model parameters
    INPUT_DIM = (1, 160, 160)  # (channels, height, width)
    LATENT_DIM = 512
    BATCH_SIZE = 8
    EPOCHS = 400
    
    # Training parameters
    LEARNING_RATE = 1e-4
    BETA1 = 0.5
    BETA2 = 0.999
    
    # Loss weights
    LAMBDA_1 = 0.6  # L1 loss weight
    LAMBDA_2 = 0.4  # L2 loss weight
    BETA = 1.0      # KL divergence weight
    
    # Noise parameters
    NOISE_STD = 1.0
    NOISE_MEAN = 0.0
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data paths
    TRAIN_DIR = "/Train/*/*"
    TEST_DIR = "/Test/*/*"
    
    # Model saving
    MODEL_SAVE_DIR = "./models"
    CHECKPOINT_DIR = "./checkpoints"
    RESULTS_DIR = "./results"
    
    # Evaluation thresholds (dataset specific)
    THRESHOLDS = {
        'peds1': 0.84,
        'peds2': 0.53,
        'avenue': 0.77,
        'shanghaitech': 0.73,
        'subway_entry': 0.69,
        'subway_exit': 0.51
    }
    
    # Dilated convolution parameters
    DILATION_FACTOR = 2
    
    # Subjective stopping criteria
    EPSILON_1 = 1e-3  # Reconstruction error threshold
    EPSILON_2 = 1e-3  # L2 loss threshold  
    EPSILON_3 = 0.2   # Anomaly score gap threshold