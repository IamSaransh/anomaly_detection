import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import numpy as np
import glob
import os
from PIL import Image, ImageOps
import cv2

class VideoAnomalyDataset(data.Dataset):
    """Dataset for video anomaly detection"""
    
    def __init__(self, data_path, batch_size=8, shuffle=True, stacked=False, 
                 augment=True, is_training=True, transform=None):
        """
        Args:
            data_path: Path pattern for data files (e.g., "/Train/*/*")
            batch_size: Batch size for data loading
            shuffle: Whether to shuffle data
            stacked: Whether to use stacked frames (10 consecutive frames)
            augment: Whether to apply data augmentation
            is_training: Whether this is training data
            transform: Optional transform to be applied
        """
        self.data_path = data_path
        self.stacked = stacked
        self.augment = augment
        self.is_training = is_training
        self.transform = transform
        
        # Get list of all image files
        self.files = sorted(glob.glob(data_path))
        
        if not self.files:
            raise ValueError(f"No files found at path: {data_path}")
        
        print(f"Found {len(self.files)} files")
        
        # Prepare data based on stacked or single frame mode
        if stacked:
            self.data = self._create_stacked_data()
        else:
            self.data = self._create_single_frame_data()
        
        print(f"Dataset size: {len(self.data)}")
    
    def _create_single_frame_data(self):
        """Create dataset with single frames"""
        data = np.zeros((len(self.files), 1, 160, 160), dtype=np.float32)
        
        for idx, filename in enumerate(self.files):
            try:
                im = Image.open(filename)
                
                # Convert to grayscale if needed
                if im.mode != 'L':
                    im = ImageOps.grayscale(im)
                
                # Resize to 160x160
                im = im.resize((160, 160))
                
                # Convert to numpy array and normalize to [-1, 1]
                img_array = np.array(im, dtype=np.float32) / 255.0
                img_array = img_array * 2.0 - 1.0  # Scale to [-1, 1]
                
                data[idx, 0, :, :] = img_array
                
            except Exception as e:
                print(f"Error loading image {filename}: {e}")
                # Use zeros for failed images
                data[idx, 0, :, :] = np.zeros((160, 160), dtype=np.float32)
        
        return torch.FloatTensor(data)
    
    def _create_stacked_data(self):
        """Create dataset with stacked frames (10 consecutive frames)"""
        files = self.files.copy()
        
        # Data augmentation for stacked frames
        if self.augment and self.is_training:
            files = files + files[2:] + files[4:] + files[6:] + files[8:]
        
        num_sequences = len(files) // 10
        data = np.zeros((num_sequences, 10, 160, 160), dtype=np.float32)
        
        i, idx = 0, 0
        for filename in files:
            if idx >= num_sequences:
                break
                
            try:
                im = Image.open(filename)
                im = im.resize((160, 160))
                
                # Convert to grayscale if needed
                if im.mode != 'L':
                    im = ImageOps.grayscale(im)
                
                img_array = np.array(im, dtype=np.float32) / 255.0
                img_array = img_array * 2.0 - 1.0  # Scale to [-1, 1]
                
                data[idx, i, :, :] = img_array
                i += 1
                
                if i > 9:
                    i = 0
                    idx += 1
                    
            except Exception as e:
                print(f"Error loading image {filename}: {e}")
                # Skip this frame
                continue
        
        return torch.FloatTensor(data[:idx])  # Return only valid sequences
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample

class VideoAnomalyTestDataset(data.Dataset):
    """Test dataset for video anomaly detection with ground truth labels"""
    
    def __init__(self, data_path, label_path=None, transform=None):
        """
        Args:
            data_path: Path pattern for test data files
            label_path: Path to ground truth labels (optional)
            transform: Optional transform to be applied
        """
        self.data_path = data_path
        self.label_path = label_path
        self.transform = transform
        
        # Get list of all image files
        self.files = sorted(glob.glob(data_path))
        
        if not self.files:
            raise ValueError(f"No files found at path: {data_path}")
        
        print(f"Found {len(self.files)} test files")
        
        # Load ground truth labels if available
        self.labels = None
        if label_path and os.path.exists(label_path):
            self.labels = self._load_labels(label_path)
    
    def _load_labels(self, label_path):
        """Load ground truth labels"""
        # This can be adapted based on the label format
        # For now, assume labels are in a text file with one label per line
        try:
            with open(label_path, 'r') as f:
                labels = [int(line.strip()) for line in f.readlines()]
            return labels
        except Exception as e:
            print(f"Error loading labels: {e}")
            return None
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        filename = self.files[idx]
        
        try:
            im = Image.open(filename)
            
            # Convert to grayscale if needed
            if im.mode != 'L':
                im = ImageOps.grayscale(im)
            
            # Resize to 160x160
            im = im.resize((160, 160))
            
            # Convert to tensor and normalize to [-1, 1]
            img_array = np.array(im, dtype=np.float32) / 255.0
            img_array = img_array * 2.0 - 1.0
            
            sample = torch.FloatTensor(img_array).unsqueeze(0)  # Add channel dimension
            
            if self.transform:
                sample = self.transform(sample)
            
            # Return sample and label (if available)
            if self.labels and idx < len(self.labels):
                return sample, self.labels[idx], filename
            else:
                return sample, -1, filename  # -1 indicates no label
                
        except Exception as e:
            print(f"Error loading image {filename}: {e}")
            # Return zero tensor for failed images
            sample = torch.zeros(1, 160, 160)
            return sample, -1, filename

def create_data_loaders(train_path, test_path=None, batch_size=8, num_workers=4, 
                       stacked=False, augment=True):
    """
    Create data loaders for training and testing
    
    Args:
        train_path: Path pattern for training data
        test_path: Path pattern for test data (optional)
        batch_size: Batch size
        num_workers: Number of worker processes for data loading
        stacked: Whether to use stacked frames
        augment: Whether to apply data augmentation
    
    Returns:
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data (if test_path provided)
    """
    
    # Create training dataset
    train_dataset = VideoAnomalyDataset(
        train_path, 
        batch_size=batch_size,
        shuffle=True,
        stacked=stacked,
        augment=augment,
        is_training=True
    )
    
    train_loader = data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    test_loader = None
    if test_path:
        test_dataset = VideoAnomalyTestDataset(test_path)
        test_loader = data.DataLoader(
            test_dataset,
            batch_size=1,  # Process one image at a time for testing
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, test_loader

# Data augmentation transforms
def get_transforms(is_training=True):
    """Get data augmentation transforms"""
    if is_training:
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.0], std=[1.0])  # Already normalized to [-1,1]
        ])
    else:
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.0], std=[1.0])
        ])
    
    return transform

def test_dataset():
    """Test the dataset implementation"""
    
    # Test with dummy data path (replace with actual path)
    train_path = r"C:\workspace\Research\anomoly_detection\data\UCSD_Anomaly_Dataset.v1p2\UCSDped1\Train\*\*" 
    
    try:
        # Create dataset
        dataset = VideoAnomalyDataset(
            train_path,
            batch_size=8,
            stacked=False,
            augment=True,
            is_training=True
        )
        
        print(f"Dataset created successfully with {len(dataset)} samples")
        
        # Test data loader
        train_loader = data.DataLoader(dataset, batch_size=8, shuffle=True)
        
        # Get first batch
        for batch in train_loader:
            print(f"Batch shape: {batch.shape}")
            print(f"Batch min: {batch.min()}, max: {batch.max()}")
            break
            
    except Exception as e:
        print(f"Dataset test failed: {e}")
        print("This is expected if the data path doesn't exist")

if __name__ == "__main__":
    test_dataset()