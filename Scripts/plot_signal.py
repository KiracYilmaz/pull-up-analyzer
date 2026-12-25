"""Load saved keypoints and plot the shoulder height over time."""

import matplotlib.pyplot as plt
import numpy as np

keypoints = np.load("Resources/pullup_keypoints.npy")

print(keypoints.shape)

left_shoulder_y = keypoints[:, 5, 1]
right_shoulder_y = keypoints[:, 6, 1]
shoulder_y = (left_shoulder_y + right_shoulder_y)/2

plt.plot(shoulder_y)
plt.gca().invert_yaxis()             
plt.xlabel("frame")
plt.ylabel("average shoulder y")
plt.title("Shoulder movement")
plt.show()