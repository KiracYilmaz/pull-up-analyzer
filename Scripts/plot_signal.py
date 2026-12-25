"""Load saved keypoints and plot the shoulder height over time."""

import matplotlib.pyplot as plt
import numpy as np

UP_THRESHOLD = 2100
DOWN_THRESHOLD = 2300

pull_count = 0
is_up = False

keypoints = np.load("Resources/pullup_keypoints.npy")

print(keypoints.shape)

left_shoulder_y = keypoints[:, 5, 1]
right_shoulder_y = keypoints[:, 6, 1]
shoulder_y = (left_shoulder_y + right_shoulder_y)/2

for y in shoulder_y:
    if not is_up and y < UP_THRESHOLD:  # crossed the upper line
        is_up = True
    if is_up and y > DOWN_THRESHOLD:    # back below the lower line
        is_up = False
        pull_count += 1
        
print(f"Pulls counted: {pull_count}")

plt.plot(shoulder_y)
plt.axhline(UP_THRESHOLD, color="green", linestyle="--", label="up threshold")
plt.axhline(DOWN_THRESHOLD, color="red", linestyle="--", label="down threshold")
plt.legend()
plt.gca().invert_yaxis()             
plt.xlabel("frame")
plt.ylabel("average shoulder y")
plt.title("Shoulder movement")
plt.show()