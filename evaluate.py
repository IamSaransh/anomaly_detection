import torch
import torch.nn as nn
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from scipy import signal
from PIL import Image
import json
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc
from tqdm import tqdm

from models import Generator, Discriminator
from dataset import VideoAnomalyTestDataset
from config import Config

class CVADGANEvaluator:
    def __init__(self, config, generator_path, discriminator_path=None):
        """
        Initialize evaluator with trained models
        
        Args:
            config: Configuration object
            generator_path: Path to trained generator model
            discriminator_path: Path to trained discriminator model (optional)
        """
        self.config = config
        self.device = config.DEVICE
        
        # Load models
        self.generator = Generator(
            input_channels=config.INPUT_DIM[0],
            latent_dim=config.LATENT_DIM,
            output_channels=config.INPUT_DIM[0]
        ).to(self.device)
        
        if discriminator_path:
            self.discriminator = Discriminator(
                input_channels=config.INPUT_DIM[0]
            ).to(self.device)
            self.discriminator.load_state_dict(torch.load(discriminator_path, map_location=self.device))
            self.discriminator.eval()
        else:
            self.discriminator = None
        
        # Load generator weights
        self.generator.load_state_dict(torch.load(generator_path, map_location=self.device))
        self.generator.eval()
        
        print(f"Models loaded successfully on {self.device}")
    
    def calculate_anomaly_score(self, real_image, reconstructed_image, discriminator_score=None):
        """
        Calculate anomaly score based on reconstruction error and discriminator output
        
        Args:
            real_image: Original input image
            reconstructed_image: Reconstructed image from generator
            discriminator_score: Output from discriminator (optional)
            
        Returns:
            anomaly_score: Computed anomaly score
        """
        # Convert to numpy for calculation
        if isinstance(real_image, torch.Tensor):
            real_image = real_image.cpu().numpy()
        if isinstance(reconstructed_image, torch.Tensor):
            reconstructed_image = reconstructed_image.cpu().numpy()
        
        # Calculate pixel-wise differences
        l1_diff = np.abs(reconstructed_image - real_image)
        l2_diff = np.square(reconstructed_image - real_image)
        
        # Mean pixel difference
        mean_l1_diff = np.mean(l1_diff)
        mean_l2_diff = np.mean(l2_diff)
        
        # Combine reconstruction errors
        reconstruction_score = self.config.LAMBDA_1 * mean_l1_diff + self.config.LAMBDA_2 * mean_l2_diff
        
        # Add discriminator score if available
        if discriminator_score is not None:
            if isinstance(discriminator_score, torch.Tensor):
                discriminator_score = discriminator_score.cpu().item()
            anomaly_score = reconstruction_score + discriminator_score
        else:
            anomaly_score = reconstruction_score
        
        return anomaly_score
    
    def localize_anomalies(self, real_image, reconstructed_image, threshold=4):
        """
        Localize anomalous regions in the image
        
        Args:
            real_image: Original input image (numpy array)
            reconstructed_image: Reconstructed image (numpy array)
            threshold: Threshold for anomaly detection
            
        Returns:
            anomaly_mask: Binary mask indicating anomalous regions
            anomaly_coords: Coordinates of anomalous pixels
        """
        # Calculate pixel-wise difference
        diff = np.abs(reconstructed_image - real_image)
        
        if len(diff.shape) == 4:  # (batch, channel, height, width)
            diff = diff[0, 0, :, :]
        elif len(diff.shape) == 3:  # (channel, height, width)
            diff = diff[0, :, :]
        
        # Apply convolution for spatial consistency
        kernel = np.ones((4, 4))
        convolved_diff = signal.convolve2d(diff, kernel, mode='same')
        
        # Find anomalous pixels
        anomaly_mask = convolved_diff > threshold
        y_coords, x_coords = np.where(anomaly_mask)
        
        return anomaly_mask, (x_coords, y_coords)
    
    def evaluate_single_image(self, image_path, save_visualization=False, output_dir=None):
        """
        Evaluate a single image for anomalies
        
        Args:
            image_path: Path to input image
            save_visualization: Whether to save visualization
            output_dir: Directory to save visualization
            
        Returns:
            anomaly_score: Computed anomaly score
            results: Dictionary containing evaluation results
        """
        # Load and preprocess image
        image = Image.open(image_path)
        if image.mode != 'L':
            image = image.convert('L')
        image = image.resize((160, 160))
        
        # Convert to tensor
        image_array = np.array(image, dtype=np.float32) / 255.0
        image_array = image_array * 2.0 - 1.0  # Scale to [-1, 1]
        input_tensor = torch.FloatTensor(image_array).unsqueeze(0).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Generate reconstruction
            reconstructed, _, _ = self.generator(input_tensor, add_noise=False)
            
            # Get discriminator score if available
            discriminator_score = None
            if self.discriminator:
                discriminator_score = self.discriminator(reconstructed)
            
            # Calculate anomaly score
            anomaly_score = self.calculate_anomaly_score(
                input_tensor, reconstructed, discriminator_score
            )
            
            # Localize anomalies
            anomaly_mask, anomaly_coords = self.localize_anomalies(
                input_tensor.cpu().numpy(),
                reconstructed.cpu().numpy()
            )
        
        results = {
            'anomaly_score': anomaly_score,
            'discriminator_score': discriminator_score.item() if discriminator_score is not None else None,
            'anomaly_mask': anomaly_mask,
            'anomaly_coords': anomaly_coords
        }
        
        # Save visualization if requested
        if save_visualization and output_dir:
            self._save_visualization(
                input_tensor.cpu().numpy()[0, 0],
                reconstructed.cpu().numpy()[0, 0],
                anomaly_mask,
                anomaly_coords,
                anomaly_score,
                image_path,
                output_dir
            )
        
        return anomaly_score, results
    
    def _save_visualization(self, original, reconstructed, anomaly_mask, anomaly_coords, 
                          anomaly_score, image_path, output_dir):
        """Save visualization of anomaly detection results"""
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # Original image
        axes[0].imshow(original, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Reconstructed image
        axes[1].imshow(reconstructed, cmap='gray')
        axes[1].set_title('Reconstructed Image')
        axes[1].axis('off')
        
        # Difference
        diff = np.abs(reconstructed - original)
        axes[2].imshow(diff, cmap='viridis', vmin=0, vmax=1)
        axes[2].set_title(f'Difference (Score: {anomaly_score:.4f})')
        axes[2].axis('off')
        
        # Anomaly localization
        axes[3].imshow(original, cmap='gray')
        if len(anomaly_coords[0]) > 0:
            axes[3].scatter(anomaly_coords[0], anomaly_coords[1], color='red', s=0.5)
        axes[3].set_title('Detected Anomalies')
        axes[3].axis('off')
        
        # Save figure
        filename = os.path.basename(image_path).split('.')[0] + '_anomaly_detection.png'
        plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', dpi=150)
        plt.close()
    
    def evaluate_dataset(self, test_data_path, ground_truth_path=None, 
                        save_visualizations=False, output_dir=None, dataset_name='test'):
        """
        Evaluate entire dataset
        
        Args:
            test_data_path: Path pattern for test data
            ground_truth_path: Path to ground truth labels
            save_visualizations: Whether to save visualizations
            output_dir: Directory to save results
            dataset_name: Name of dataset being evaluated
            
        Returns:
            evaluation_results: Dictionary containing evaluation metrics
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Create test dataset
        test_dataset = VideoAnomalyTestDataset(test_data_path, ground_truth_path)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)
        
        anomaly_scores = []
        ground_truth_labels = []
        discriminator_scores = []
        
        print(f"Evaluating {len(test_dataset)} images...")
        
        for i, (image, label, filename) in enumerate(tqdm(test_loader)):
            image = image.to(self.device)
            
            with torch.no_grad():
                # Generate reconstruction
                reconstructed, _, _ = self.generator(image, add_noise=False)
                
                # Get discriminator score if available
                discriminator_score = None
                if self.discriminator:
                    discriminator_score = self.discriminator(reconstructed)
                    discriminator_scores.append(discriminator_score.item())
                
                # Calculate anomaly score
                anomaly_score = self.calculate_anomaly_score(
                    image, reconstructed, discriminator_score
                )
                
                anomaly_scores.append(anomaly_score)
                if label != -1:  # Valid label
                    ground_truth_labels.append(label)
                
                # Save visualization for first few samples or random samples
                if save_visualizations and output_dir and (i < 10 or i % 100 == 0):
                    anomaly_mask, anomaly_coords = self.localize_anomalies(
                        image.cpu().numpy(), reconstructed.cpu().numpy()
                    )
                    self._save_visualization(
                        image.cpu().numpy()[0, 0],
                        reconstructed.cpu().numpy()[0, 0],
                        anomaly_mask,
                        anomaly_coords,
                        anomaly_score,
                        filename[0],
                        output_dir
                    )
        
        # Calculate metrics if ground truth is available
        metrics = {}
        if len(ground_truth_labels) > 0 and len(ground_truth_labels) == len(anomaly_scores):\
            metrics = self._calculate_metrics(anomaly_scores, ground_truth_labels, dataset_name)\
            \
            # Find optimal threshold\
            threshold = self._find_optimal_threshold(anomaly_scores, ground_truth_labels)\
            metrics['optimal_threshold'] = threshold\
        \
        # Save results\
        results = {\
            'dataset_name': dataset_name,\
            'num_samples': len(anomaly_scores),\
            'anomaly_scores': anomaly_scores,\
            'ground_truth_labels': ground_truth_labels,\
            'discriminator_scores': discriminator_scores,\
            'metrics': metrics\
        }\
        \
        if output_dir:\
            results_file = os.path.join(output_dir, f'{dataset_name}_evaluation_results.json')\
            # Convert numpy types to Python types for JSON serialization\
            json_results = self._convert_for_json(results)\
            with open(results_file, 'w') as f:\
                json.dump(json_results, f, indent=2)\
            print(f\"Results saved to {results_file}\")\
        \
        return results\
    \
    def _calculate_metrics(self, anomaly_scores, ground_truth_labels, dataset_name):\
        \"\"\"Calculate evaluation metrics\"\"\"\
        # Convert to numpy arrays\
        scores = np.array(anomaly_scores)\
        labels = np.array(ground_truth_labels)\
        \
        # Calculate AUC\
        auc_score = roc_auc_score(labels, scores)\
        \
        # Calculate ROC curve\
        fpr, tpr, roc_thresholds = roc_curve(labels, scores)\
        \
        # Calculate EER (Equal Error Rate)\
        fnr = 1 - tpr\
        eer_idx = np.nanargmin(np.absolute(fnr - fpr))\
        eer = fpr[eer_idx]\
        \
        # Calculate Precision-Recall curve\
        precision, recall, pr_thresholds = precision_recall_curve(labels, scores)\
        pr_auc = auc(recall, precision)\
        \
        metrics = {\
            'auc': float(auc_score),\
            'eer': float(eer),\
            'pr_auc': float(pr_auc),\
            'fpr': fpr.tolist(),\
            'tpr': tpr.tolist(),\
            'roc_thresholds': roc_thresholds.tolist(),\
            'precision': precision.tolist(),\
            'recall': recall.tolist(),\
            'pr_thresholds': pr_thresholds.tolist()\
        }\
        \
        print(f\"{dataset_name} Dataset Results:\")\
        print(f\"AUC: {auc_score:.4f}\")\
        print(f\"EER: {eer:.4f}\")\
        print(f\"PR-AUC: {pr_auc:.4f}\")\
        \
        return metrics\
    \
    def _find_optimal_threshold(self, anomaly_scores, ground_truth_labels):\
        \"\"\"Find optimal threshold based on F1-score\"\"\"\
        scores = np.array(anomaly_scores)\
        labels = np.array(ground_truth_labels)\
        \
        # Try different thresholds\
        min_score, max_score = scores.min(), scores.max()\
        thresholds = np.linspace(min_score, max_score, 1000)\
        \
        best_f1 = 0\
        best_threshold = 0\
        \
        for threshold in thresholds:\
            predictions = (scores > threshold).astype(int)\
            \
            tp = np.sum((predictions == 1) & (labels == 1))\
            fp = np.sum((predictions == 1) & (labels == 0))\
            fn = np.sum((predictions == 0) & (labels == 1))\
            \
            if tp + fp > 0 and tp + fn > 0:\
                precision = tp / (tp + fp)\
                recall = tp / (tp + fn)\
                \
                if precision + recall > 0:\
                    f1 = 2 * (precision * recall) / (precision + recall)\
                    \
                    if f1 > best_f1:\
                        best_f1 = f1\
                        best_threshold = threshold\
        \
        return float(best_threshold)\
    \
    def _convert_for_json(self, obj):\
        \"\"\"Convert numpy types to Python types for JSON serialization\"\"\"\
        if isinstance(obj, dict):\
            return {key: self._convert_for_json(value) for key, value in obj.items()}\
        elif isinstance(obj, list):\
            return [self._convert_for_json(item) for item in obj]\
        elif isinstance(obj, np.ndarray):\
            return obj.tolist()\
        elif isinstance(obj, np.integer):\
            return int(obj)\
        elif isinstance(obj, np.floating):\
            return float(obj)\
        else:\
            return obj\

def main():\
    \"\"\"Main evaluation function\"\"\"\
    config = Config()\
    \
    # Paths to trained models (update these paths)\
    generator_path = \"./models/generator_best.pth\"\
    discriminator_path = \"./models/discriminator_best.pth\"\
    \
    # Test data path\
    test_data_path = config.TEST_DIR\
    \
    # Initialize evaluator\
    evaluator = CVADGANEvaluator(config, generator_path, discriminator_path)\
    \
    # Evaluate dataset\
    results = evaluator.evaluate_dataset(\
        test_data_path=test_data_path,\
        save_visualizations=True,\
        output_dir=\"./evaluation_results\",\
        dataset_name=\"test_dataset\"\
    )\
    \
    print(\"Evaluation completed!\")\

if __name__ == \"__main__\":\
    main()