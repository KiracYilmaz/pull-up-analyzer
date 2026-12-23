import cv2 as cv
from ultralytics import YOLO

# using a pretrained pose model
model = YOLO("yolo26n-pose.pt")

vid = cv.VideoCapture("Resources/pullup.MOV")

cv.namedWindow("Video", cv.WINDOW_NORMAL)

while True:                         
    success, img = vid.read()       # get next frame
    if not success:
        break

    result = model(img, verbose = False)                                               # use model for the frame
    pose_img = result[0].plot(boxes = False, labels = False, conf = False)             # draw skeleton onto a copy of the frame
    cv.imshow("Video", pose_img)

    if cv.waitKey(1) & 0xFF == ord('q'):                                               # quit video manually
        break