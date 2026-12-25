"""Load saved keypoints and plot the shoulder height over time."""

import matplotlib.pyplot as plt
import numpy as np

UP_THRESHOLD = 2100
DOWN_THRESHOLD = 2300

pull_count = 0
is_up = False
pulls = []
start_frame = 0

keypoints = np.load("Resources/pullup_keypoints.npy")

print(keypoints.shape)

left_shoulder_y = keypoints[:, 5, 1]
right_shoulder_y = keypoints[:, 6, 1]
shoulder_y = (left_shoulder_y + right_shoulder_y)/2

ear_y = (keypoints[:, 3, 1] + keypoints[:, 4, 1])/2
wrist_y = (keypoints[:, 9, 1] + keypoints[:, 10, 1])/2

# Count a pull each time the shoulders go above the upper line and back below the lower line
for frame, y in enumerate(shoulder_y):
    if not is_up and y < UP_THRESHOLD:  # crossed the upper line
        is_up = True
        start_frame = frame
    if is_up and y > DOWN_THRESHOLD:    # back below the lower line
        is_up = False
        pull_count += 1
        pulls.append((start_frame, frame))

print(pulls)
print(f"Pulls counted: {pull_count}")



plt.plot(shoulder_y, label="shoulders")
plt.plot(ear_y, label="ears")
plt.plot(wrist_y, label="wrists")
plt.axhline(UP_THRESHOLD, color="green", linestyle="--", label="up threshold")
plt.axhline(DOWN_THRESHOLD, color="red", linestyle="--", label="down threshold")
plt.legend()
plt.gca().invert_yaxis()
plt.xlabel("frame")
plt.ylabel("y")
plt.title("Shoulders, ears and wrists")
plt.show()