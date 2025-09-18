# ============================================================================
# UCSD PEDS1 DATASET PREPARATION SCRIPT (LOCAL VERSION)
# ============================================================================

import os
import cv2

def verify_dataset_structure(dataset_path):
    """Verify the dataset structure is correct"""

    peds1_path = os.path.join(dataset_path, "UCSDped1")

    if not os.path.exists(peds1_path):
        print(f"❌ UCSDped1 directory not found at {peds1_path}")
        return False

    # Check for Train and Test directories
    train_path = os.path.join(peds1_path, "Train")
    test_path = os.path.join(peds1_path, "Test")

    if not os.path.exists(train_path):
        print(f"❌ Train directory not found at {train_path}")
        return False

    if not os.path.exists(test_path):
        print(f"❌ Test directory not found at {test_path}")
        return False

    # Count training/testing videos
    train_videos = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))]
    test_videos = [d for d in os.listdir(test_path) if os.path.isdir(os.path.join(test_path, d))]

    print("✅ Dataset structure verification:")
    print(f"   Training videos: {len(train_videos)}")
    print(f"   Testing videos: {len(test_videos)}")

    # Check a sample video for frames
    if train_videos:
        sample_video = os.path.join(train_path, train_videos[0])
        frames = [f for f in os.listdir(sample_video) if f.endswith(('.tif', '.png', '.jpg'))]
        print(f"   Sample video frames: {len(frames)}")

        # Check frame dimensions
        if frames:
            sample_frame_path = os.path.join(sample_video, frames[0])
            sample_frame = cv2.imread(sample_frame_path, cv2.IMREAD_GRAYSCALE)
            if sample_frame is not None:
                print(f"   Frame dimensions: {sample_frame.shape}")
            else:
                print("   ⚠️  Could not read sample frame")

    return True

def preprocess_dataset(dataset_path, output_path="./preprocessed_data"):
    """Preprocess the dataset for training"""

    peds1_path = os.path.join(dataset_path, "UCSDped1")

    # Create output directories
    os.makedirs(os.path.join(output_path, "Train"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "Test"), exist_ok=True)

    for split in ["Train", "Test"]:
        split_path = os.path.join(peds1_path, split)
        output_split_path = os.path.join(output_path, split)

        if not os.path.exists(split_path):
            continue

        print(f"Processing {split} data...")

        video_dirs = [d for d in os.listdir(split_path) 
                     if os.path.isdir(os.path.join(split_path, d))]

        for video_dir in video_dirs:
            video_path = os.path.join(split_path, video_dir)
            output_video_path = os.path.join(output_split_path, video_dir)
            os.makedirs(output_video_path, exist_ok=True)

            # Get all frame files
            frame_files = sorted([f for f in os.listdir(video_path) 
                                if f.endswith(('.tif', '.png', '.jpg'))])

            for frame_file in frame_files:
                frame_path = os.path.join(video_path, frame_file)

                # Read and preprocess frame
                frame = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
                if frame is None:
                    continue

                # Resize to standard size (238x158)
                frame = cv2.resize(frame, (238, 158))

                # Save preprocessed frame (convert tif → png if needed)
                output_frame_path = os.path.join(output_video_path, frame_file.replace('.tif', '.png'))
                cv2.imwrite(output_frame_path, frame)

        print(f"✅ {split} data preprocessing completed")

if __name__ == "__main__":
    # Local dataset path (adjust if needed)
    dataset_path = "./data/UCSD_Anomaly_Dataset.v1p2"

    print("UCSD Peds1 Dataset Preparation (Local Version)")
    print("=" * 40)

    # Verify structure
    if verify_dataset_structure(dataset_path):
        print("✅ Dataset structure is correct")

        # Preprocess dataset
        preprocess_dataset(dataset_path, "./preprocessed_data")
        print("✅ Dataset preprocessing completed")
        print("Ready for training!")
    else:
        print("❌ Dataset structure verification failed")
