"""List camera indices OpenCV can open, so you can find the 'OBS Virtual Camera' index.

Run with ComfyUI's Python, with OBS 'Start Virtual Camera' already active:
    python_embeded\\python.exe list_cameras.py
It saves a small snapshot per camera (camera_<index>.jpg) - the OBS one shows your OBS canvas.
"""
import sys

import cv2

backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
found = False
for i in range(10):
    cap = cv2.VideoCapture(i, backend)
    if not cap.isOpened():
        cap.release()
        continue
    ok, frame = cap.read()
    if ok:
        h, w = frame.shape[:2]
        cv2.imwrite("camera_%d.jpg" % i, frame)
        print("index %d: %dx%d  (snapshot saved to camera_%d.jpg)" % (i, w, h, i))
        found = True
    else:
        print("index %d: opens but returned no frame" % i)
    cap.release()
if not found:
    print("No cameras found.")
