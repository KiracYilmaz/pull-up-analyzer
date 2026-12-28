# Pull-up Analyzer

Counts pull-ups in a video and checks whether each rep was a full rep, using pose estimation (YOLO-Pose).

**Status:** work in progress

## How to run

```
pip install -r requirements.txt

python Scripts/extract_keypoints.py   # video -> keypoints (.npy)
python Scripts/plot_signal.py         # count and grade pulls, show plot
```

Videos are not included. Put your own clip into `Resources/`.