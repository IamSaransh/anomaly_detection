import torch
import numpy as np
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def save_checkpoint(model_state_dict, optimizer_state_dict, epoch, loss, checkpoint_dir, filename=None):
    """
    Save training checkpoint
    
    Args:
        model_state_dict: Model state dictionary
        optimizer_state_dict: Optimizer state dictionary
        epoch: Current epoch
        loss: Current loss
        checkpoint_dir: Directory to save checkpoint
        filename: Custom filename (optional)
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    if filename is None:
        filename = f'checkpoint_epoch_{epoch}.pth'
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_state_dict,
        'optimizer_state_dict': optimizer_state_dict,
        'loss': loss,
        'timestamp': datetime.now().isoformat()
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    torch.save(checkpoint, checkpoint_path)
    
    return checkpoint_path

def load_checkpoint(checkpoint_path, model, optimizer=None, device='cpu'):
    """
    Load training checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into (optional)
        device: Device to load checkpoint on
        
    Returns:
        epoch: Loaded epoch number
        loss: Loaded loss value
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0)
    
    print(f"Checkpoint loaded from epoch {epoch} with loss {loss:.6f}")
    
    return epoch, loss

def calculate_anomaly_score(real_image, reconstructed_image, discriminator_score=None, 
                          lambda_1=0.6, lambda_2=0.4):
    """
    Calculate anomaly score based on reconstruction error and discriminator output
    
    Args:
        real_image: Original input image tensor
        reconstructed_image: Reconstructed image tensor
        discriminator_score: Discriminator output (optional)
        lambda_1: Weight for L1 loss
        lambda_2: Weight for L2 loss
        
    Returns:
        anomaly_score: Computed anomaly score
    """
    # Calculate reconstruction errors
    l1_error = torch.abs(reconstructed_image - real_image).mean()
    l2_error = torch.square(reconstructed_image - real_image).mean()
    
    # Combine reconstruction errors
    reconstruction_score = lambda_1 * l1_error + lambda_2 * l2_error
    
    # Add discriminator score if available
    if discriminator_score is not None:
        anomaly_score = reconstruction_score + discriminator_score.squeeze()
    else:
        anomaly_score = reconstruction_score
    
    return anomaly_score.item()

def plot_training_curves(train_losses, val_losses=None, save_path=None):
    """
    Plot training curves
    
    Args:
        train_losses: Dictionary of training losses
        val_losses: Dictionary of validation losses (optional)
        save_path: Path to save plot (optional)
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Curves', fontsize=16)
    
    # Generator Loss
    axes[0, 0].plot(train_losses['g_loss'], label='Generator Loss', color='blue')
    if val_losses and 'g_loss' in val_losses:
        axes[0, 0].plot(val_losses['g_loss'], label='Val Generator Loss', color='lightblue')
    axes[0, 0].set_title('Generator Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Discriminator Loss
    axes[0, 1].plot(train_losses['d_loss'], label='Discriminator Loss', color='red')
    if val_losses and 'd_loss' in val_losses:
        axes[0, 1].plot(val_losses['d_loss'], label='Val Discriminator Loss', color='lightcoral')
    axes[0, 1].set_title('Discriminator Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Reconstruction Loss
    if 'recon_loss' in train_losses:
        axes[1, 0].plot(train_losses['recon_loss'], label='Reconstruction Loss', color='green')
        axes[1, 0].set_title('Reconstruction Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # KL Divergence Loss
    if 'kl_loss' in train_losses:
        axes[1, 1].plot(train_losses['kl_loss'], label='KL Divergence Loss', color='orange')
        axes[1, 1].set_title('KL Divergence Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.show()

def plot_roc_curve(fpr, tpr, auc_score, save_path=None):
    """
    Plot ROC curve
    
    Args:
        fpr: False positive rate
        tpr: True positive rate
        auc_score: AUC score
        save_path: Path to save plot (optional)
    """
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    plt.show()

def plot_precision_recall_curve(precision, recall, pr_auc, save_path=None):
    """
    Plot Precision-Recall curve
    
    Args:
        precision: Precision values
        recall: Recall values
        pr_auc: PR-AUC score
        save_path: Path to save plot (optional)
    """
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PR curve saved to {save_path}")
    
    plt.show()

def plot_anomaly_score_distribution(normal_scores, anomaly_scores, save_path=None):
    """
    Plot distribution of anomaly scores for normal and anomalous samples
    
    Args:
        normal_scores: Anomaly scores for normal samples
        anomaly_scores: Anomaly scores for anomalous samples
        save_path: Path to save plot (optional)
    """
    plt.figure(figsize=(10, 6))
    
    # Plot histograms
    plt.hist(normal_scores, bins=50, alpha=0.7, label='Normal', color='blue', density=True)
    plt.hist(anomaly_scores, bins=50, alpha=0.7, label='Anomaly', color='red', density=True)
    
    plt.xlabel('Anomaly Score')
    plt.ylabel('Density')
    plt.title('Distribution of Anomaly Scores')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Score distribution plot saved to {save_path}")
    
    plt.show()

def visualize_reconstructions(original_images, reconstructed_images, anomaly_scores, 
                            save_path=None, num_samples=8):
    """
    Visualize original and reconstructed images
    
    Args:
        original_images: Original images tensor
        reconstructed_images: Reconstructed images tensor
        anomaly_scores: Anomaly scores for each image
        save_path: Path to save visualization (optional)
        num_samples: Number of samples to visualize
    """
    num_samples = min(num_samples, len(original_images))
    
    fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 2, 6))
    
    for i in range(num_samples):
        # Original image
        if original_images[i].dim() == 3:  # (C, H, W)
            orig_img = original_images[i].squeeze().cpu().numpy()
        else:  # (H, W)
            orig_img = original_images[i].cpu().numpy()
        
        # Reconstructed image
        if reconstructed_images[i].dim() == 3:  # (C, H, W)
            recon_img = reconstructed_images[i].squeeze().cpu().numpy()
        else:  # (H, W)
            recon_img = reconstructed_images[i].cpu().numpy()
        
        # Difference
        diff_img = np.abs(orig_img - recon_img)
        
        # Plot original
        axes[0, i].imshow(orig_img, cmap='gray')
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].axis('off')
        
        # Plot reconstructed
        axes[1, i].imshow(recon_img, cmap='gray')
        axes[1, i].set_title(f'Reconstructed {i+1}')
        axes[1, i].axis('off')
        
        # Plot difference
        axes[2, i].imshow(diff_img, cmap='viridis')
        axes[2, i].set_title(f'Diff (Score: {anomaly_scores[i]:.3f})')
        axes[2, i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Reconstruction visualization saved to {save_path}")
    
    plt.show()

def create_gif_from_images(image_paths, output_path, duration=0.5):
    """
    Create GIF from list of image paths
    
    Args:
        image_paths: List of image file paths
        output_path: Output GIF file path
        duration: Duration per frame in seconds
    """
    try:
        from PIL import Image
        
        images = []
        for path in image_paths:
            img = Image.open(path)
            images.append(img)
        
        # Save as GIF
        images[0].save(
            output_path,
            save_all=True,
            append_images=images[1:],
            duration=int(duration * 1000),  # Convert to milliseconds
            loop=0
        )
        
        print(f"GIF created: {output_path}")
        
    except ImportError:
        print("PIL not available for GIF creation")
    except Exception as e:
        print(f"Error creating GIF: {e}")

def log_model_info(model, model_name="Model"):
    """
    Log model information including parameter count and architecture
    
    Args:
        model: PyTorch model
        model_name: Name of the model
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{model_name} Information:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    
    # Print model architecture
    print(f"\n{model_name} Architecture:")
    print(model)

def format_time(seconds):
    """
    Format time in seconds to human readable format
    
    Args:
        seconds: Time in seconds
        
    Returns:
        formatted_time: Human readable time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    else:
        return f"{minutes:02d}:{secs:05.2f}"

def ensure_dir(directory):
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        directory: Directory path
    """
    os.makedirs(directory, exist_ok=True)

def get_device_info():
    """
    Get information about available computing devices
    
    Returns:
        device_info: Dictionary with device information
    """
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        'device_name': torch.cuda.get_device_name() if torch.cuda.is_available() else None
    }
    
    if device_info['cuda_available']:
        device_info['memory_allocated'] = torch.cuda.memory_allocated() / 1024**3  # GB
        device_info['memory_cached'] = torch.cuda.memory_reserved() / 1024**3  # GB
    
    return device_info

def print_device_info():
    """Print device information"""
    info = get_device_info()
    print("\nDevice Information:")
    print(f"CUDA Available: {info['cuda_available']}")
    
    if info['cuda_available']:
        print(f"CUDA Device Count: {info['cuda_device_count']}")
        print(f"Current Device: {info['current_device']}")
        print(f"Device Name: {info['device_name']}")
        print(f"Memory Allocated: {info['memory_allocated']:.2f} GB")
        print(f"Memory Cached: {info['memory_cached']:.2f} GB")
    else:
        print("Using CPU")

def setup_logging(log_dir="./logs"):
    """
    Setup logging configuration
    
    Args:
        log_dir: Directory to save log files
    """
    import logging
    from datetime import datetime
    
    ensure_dir(log_dir)
    
    # Create logger
    logger = logging.getLogger('CVAD-GAN')
    logger.setLevel(logging.INFO)
    
    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f'cvad_gan_{timestamp}.log')
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

# Test utility functions
if __name__ == "__main__":
    print("Testing utility functions...")
    
    # Test device info
    print_device_info()
    
    # Test time formatting
    print(f"Time format test: {format_time(3661.5)}")
    
    # Test directory creation
    test_dir = "./test_utils"
    ensure_dir(test_dir)
    print(f"Directory created: {test_dir}")
    
    # Clean up
    import shutil
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    
    print("Utility tests completed!")