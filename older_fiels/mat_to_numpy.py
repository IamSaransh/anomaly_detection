import os
import numpy as np
import cv2

def load_ucsd_ped1_gt_from_masks(test_dir):
    """
    Build frame-level ground truth labels from UCSD Ped1 dataset.
    If a video has no *_gt folder → all frames are labeled normal.
    """
    all_labels = []

    for i in range(1, 37):  # Ped1 has 36 test videos
        video_folder = os.path.join(test_dir, f"Test{i:03d}")
        gt_folder = os.path.join(test_dir, f"Test{i:03d}_gt")

        frame_files = sorted([f for f in os.listdir(video_folder) if f.endswith('.tif')])

        # Case 1: anomaly ground-truth exists
        if os.path.exists(gt_folder):
            gt_files = sorted([f for f in os.listdir(gt_folder) if f.endswith('.bmp') or f.endswith('.tif')])
            assert len(frame_files) == len(gt_files), f"Mismatch in {video_folder}"

            for gf in gt_files:
                mask = cv2.imread(os.path.join(gt_folder, gf), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"Could not read {os.path.join(gt_folder, gf)}")
                # Any non-zero pixel = anomaly
                label = 1 if np.any(mask > 0) else 0
                all_labels.append(label)

        # Case 2: no anomalies in this video → all 0
        else:
            all_labels.extend([0] * len(frame_files))

    return np.array(all_labels, dtype=np.uint8)

# Example usage
test_dir = r"C:\workspace\Research\anomoly_detection\data\UCSD_Anomaly_Dataset.v1p2\UCSDped1\Test"
labels = load_ucsd_ped1_gt_from_masks(test_dir)
np.save("ucsd_ped1_labels.npy", labels)
print("Saved frame-level labels:", labels.shape, "Anomalous frames:", labels.sum())
