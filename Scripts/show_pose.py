import cv2 as cv
from ultralytics import YOLO

model = YOLO("yolo26n-pose.pt")     # using a pretrained pose model

src = cv.VideoCapture("Resources/pullup.MOV")

cv.namedWindow("Video", cv.WINDOW_NORMAL)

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
        print(f"shoulder height: {left_shoulder_y:.0f}")

    if cv.waitKey(1) & 0xFF == ord('q'):                                             # quit video manually
        break

src.release()
cv.destroyAllWindows()