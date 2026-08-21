# Human Activity Recognition: Proposed Improvements

To improve both the accuracy of the model and the stability of the real-time detection, the following optimizations can be made across the data, model, and inference stages.

## 1. Fix Scale Invariance (Highest Impact)
**Problem:** Currently, in `phase2_data_collection.py` and `phase4_realtime_inference.py`, we subtract the hip coordinates to center the skeleton, but we don't normalize the size. This means a person standing 2 feet from the camera looks completely different to the neural network than a person standing 10 feet away.
**Solution:** After centering the skeleton, calculate the distance between the shoulders (or the length of the torso) and divide all coordinates by that distance. This ensures the skeleton is always the exact same size regardless of how close they are to the webcam.

## 2. Include Velocity (Motion) Features
**Problem:** LSTMs are great at sequences, but they learn much faster if we explicitly give them motion data.
**Solution:** Instead of just feeding the raw X, Y, Z positions to the model, we can also calculate the difference between the current frame and the previous frame (i.e., the velocity of the joints). If a wrist moves rapidly upwards, velocity makes that instantly obvious to the network.

## 3. Handle Occlusion (Hidden Body Parts)
**Problem:** If someone is sitting behind a desk, the webcam can't see their legs. MediaPipe will try to "guess" where the legs are, which injects terrible noise into our dataset.
**Solution:** We already extract the `visibility` score for each landmark. We should add logic in `extract_keypoints` that says: *If visibility < 0.5, set the X, Y, Z coordinates for that specific joint to 0.0*. This tells the network "this part is hidden, ignore it."

## 4. Upgrade the Model Architecture (LSTM + Attention Mechanism)
**Problem:** In a 30-frame window of an action (like a "jump"), the first and last frames might just be idle standing, while the middle frames contain the actual movement. A standard LSTM gives equal weight to the entire sequence, which can dilute the prediction. Furthermore, the current `ActionLSTM` hidden size of `32` is very lightweight.
**Solution:** 
1. **Increase Capacity:** Increase the `HIDDEN_SIZE` to `64` or `128`.
2. **Add Self-Attention:** Add a Self-Attention layer *after* the LSTM. This allows the network to learn "importance weights" and literally pay attention to the peak of the action (e.g., the highest point of the jump) while ignoring the idle standing frames at the beginning and end of the rolling window buffer.

## 5. Smooth the Confidence Percentage
**Problem:** In the real-time inference script, we are already smoothing the predicted label using a majority vote over the last 10 frames. However, the displayed confidence percentage is only from the current frame, causing the number to flicker wildly on screen.
**Solution:** Calculate the rolling average of the confidence probabilities alongside the rolling average of the predicted label.
