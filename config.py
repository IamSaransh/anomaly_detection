# Configuration file for CVAD-GAN PyTorch implementation
import torch

class Config:
    # Model parameters (Paper exact)
    INPUT_DIM = (1, 160, 160)
    LATENT_DIM = 512
    EPOCHS = 100  # Dataset-specific
    
    # Training parameters  
    LEARNING_RATE = 1e-4
    BETA1 = 0.5      # Adam default
    BETA2 = 0.999    # Adam default
    BATCH_SIZE = 8   # Reasonable default
    
    # Loss weights (Paper Eq. 6)
    LAMBDA_1 = 0.6   # Paper exact
    LAMBDA_2 = 0.4   # Paper exact  
    BETA = 1.0       # Paper optimal
    
    # Noise parameters (Paper Table 7)
    NOISE_STD = 1.0  # Paper optimal
    NOISE_MEAN = 0.0 # Paper exact
    
    # Architecture (Paper Section 4.2)
    DILATION_FACTOR = 2  # Paper exact
    STRIDE = 1           # ⚠️ FIX: Paper uses stride=1, not 2
    KERNEL_SIZE = 5      # Paper exact
    
    # Batch normalization (Paper Section 5.4) 
    BN_EPSILON = 1e-6    # Paper exact: 10^-6
    BN_MOMENTUM = 0.9    # Paper exact: decay=0.9

    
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