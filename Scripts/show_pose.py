"""Show a video with the detected pose drawn on each frame."""

import cv2 as cv
from matplotlib import pyplot as plt
from ultralytics import YOLO

model = YOLO("yolo26n-pose.pt")     # using a pretrained pose model

src = cv.VideoCapture("Resources/pullup.MOV")

cv.namedWindow("Video", cv.WINDOW_NORMAL)

shoulder_values = []

while True:                         
    success, img = src.read()       # get next frame
    if not success:
        break

    result = model(img, verbose=False)                                               # use model for the frame
    pose_img = result[0].plot(boxes=False, labels=False, conf=False)                 # draw skeleton onto a copy of the frame
    cv.imshow("Video", pose_img)

    keypoint = result[0].keypoints.xy                                                # (x, y) of all keypoints per detected person 
    if len(keypoint) > 0:
        left_shoulder_y = keypoint[0][5][1]
        right_shoulder_y = keypoint[0][6][1]
        shoulder_y = (left_shoulder_y + right_shoulder_y)/2
        shoulder_values.append(float(shoulder_y))

    if cv.waitKey(1) & 0xFF == ord('q'):                                             # quit video manually
        break

src.release()
cv.destroyAllWindows()

plt.plot(shoulder_values)
plt.gca().invert_yaxis()
plt.xlabel("frame")
plt.ylabel("shoulder y")
plt.title("Shoulder movement")
plt.show()