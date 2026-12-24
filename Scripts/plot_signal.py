"""Load saved keypoints and plot the shoulder height over time."""

import numpy as np

keypoint = np.load("Resources/pullup_keypoints.npy")

print(keypoint.shape)