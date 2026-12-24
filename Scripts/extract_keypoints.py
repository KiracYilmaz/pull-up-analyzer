"""Run pose estimation on a video and save all keypoints to a .npy file.

Output shape: (frames, 17, 3) with x, y and confidence per keypoint.
"""

import cv2 as cv
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo26n-pose.pt")  # pretrained pose model

src = cv.VideoCapture("Resources/pullup.MOV")

all_keypoints = []

while True:
    success, img = src.read()  # get next frame
    if not success:
        break

    result = model(img, verbose=False)  # use model for the frame
    data = result[0].keypoints.data     # shape: (people, 17 (keypoints), 3 (values: x, y, confidence))
    if len(data) > 0:
        all_keypoints.append(data[0].numpy())   # first detected person only
    else:
        all_keypoints.append(np.full((17, 3), np.nan))  # no person: fill with NaN to keep frame order 

src.release()

keypoint_array = np.array(all_keypoints)
np.save("Resources/pullup_keypoints.npy", keypoint_array)

print(f"Saved {keypoint_array.shape} to Resources/pullup_keypoints.npy")
