# Human Activity Recognition: Project Progress Overview

This document summarizes the current state of the project and the purpose of each Python script we have developed so far.

## 1. `download_kth.py`
* **Purpose:** A utility script designed to download and manage video datasets (like KTH or UCF) required for training the model.

## 2. `phase1_pose_detection.py`
* **Purpose:** The initial proof-of-concept script. It simply opens the webcam and overlays the MediaPipe pose skeletons on the live feed. It ensures the environment and libraries (OpenCV, MediaPipe) are correctly configured before moving on to data collection.

## 3. `phase2_data_collection.py`
* **Purpose:** The core data generation script. It processes raw video files (from a directory like `dataset/`) frame-by-frame. 
* **Mechanism:** It extracts the 33 3D skeletal keypoints using MediaPipe, centers them relative to the hip joints, and groups them into 30-frame temporal windows.
* **Output:** It flattens the data and exports it into machine-readable NumPy arrays: `X.npy` (features), `y.npy` (labels), and `actions.npy` (class names).

## 4. `phase2b_data_augmentation.py`
* **Purpose:** A data augmentation pipeline to synthetically increase the dataset size and make the model more robust.
* **Mechanism:** It reads `X.npy` and `y.npy` and generates 20 new variations per sequence by applying Spatial Jitter (noise), Body Scaling (changing proportions), and Temporal Shifting.
* **Output:** It saves the expanded dataset as `X_aug.npy` and `y_aug.npy`.

## 5. `phase3_model_training.py`
* **Purpose:** The deep learning training script. 
* **Mechanism:** It uses PyTorch to build a 2-layer sequential LSTM neural network (hidden size 32). It performs an 80/20 train/test split on the dataset, trains the network over 600 epochs to classify the 30-frame sequences, and evaluates accuracy.
* **Output:** It saves the finalized, trained model weights into a file named `action_model.pth`.

## 6. `phase4_realtime_inference.py`
* **Purpose:** The final integration script for live testing.
* **Mechanism:** It loads `action_model.pth` and `actions.npy`. It opens the live webcam feed, tracks the user's skeleton with MediaPipe, maintains a rolling buffer (deque) of the last 30 frames, and continuously feeds this buffer to the PyTorch LSTM model. 
* **Output:** It draws the skeleton and overlays the predicted activity (along with a smoothed confidence percentage) onto the live video feed.