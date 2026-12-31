"""Load saved keypoints and plot the shoulders, ears, wrists height over time."""

import matplotlib.pyplot as plt
import numpy as np

UP_THRESHOLD = 2100
DOWN_THRESHOLD = 2300

HEAD_ABOVE_BAR_MIN = 0.28  # torso lengths, from one video (full reps 0.31-0.33, half rep 0.25)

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

hip_y = (keypoints[:, 11, 1] + keypoints[:, 12, 1])/2
torso_length = hip_y - shoulder_y

shoulder_below_bar = (shoulder_y - wrist_y) / torso_length   # in torso lengths

# Count a pull each time the shoulders go above the upper threshold and back below the lower threshold
for frame, y in enumerate(shoulder_y):
    if not is_up and y < UP_THRESHOLD:  # crossed the upper threshold
        is_up = True
        start_frame = frame
    elif is_up and y > DOWN_THRESHOLD:    # back below the lower threshold
        is_up = False
        pull_count += 1
        pulls.append((start_frame, frame))

print(pulls)
print(f"Pulls counted: {pull_count}")

# For each pull, check if it was a full rep or not
for pull in pulls:
    start = pull[0]
    end = pull[1]

    ears_in_pull = ear_y[start:end]     # ear values from the beginning frame of the pull up until the end frame
    highest_ear = min(ears_in_pull)

    wrist_in_pull = wrist_y[start:end]
    bar_height = np.mean(wrist_in_pull)     # average height of the pull up bar
    
    torso_in_pull = np.mean(torso_length[start:end])

    head_above_bar = bar_height - highest_ear              # in pixels
    head_above_bar_torso = head_above_bar / torso_in_pull  # in torso lengths

    if head_above_bar_torso >= HEAD_ABOVE_BAR_MIN:
        result = "full rep"
        reason = "ears clearly above the bar"
    else:
        result = "too low"
        reason = "ears not high enough above the bar"

    print(f"Pull {start}-{end}: {result} | head above bar {head_above_bar_torso:.2f} torso lengths")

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

plt.plot(shoulder_below_bar)
plt.xlabel("frame")
plt.ylabel("shoulders below bar (torso lengths)")
plt.title("Shoulders relative to the bar")
plt.show()