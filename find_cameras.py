"""
find_cameras.py
-----------------
Run this FIRST. It opens every camera your laptop can see and shows each one
in its own window, labelled with its index number.

Cover ONE lens with your hand: the window that goes dark is that camera.
Write down which index is the LEFT camera and which is the RIGHT camera, then
put them into LEFT_INDEX and RIGHT_INDEX in dual_cam_common.py.

Install once:  pip install opencv-python numpy
"""

import os
import cv2

BACKEND = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
MAX_INDEX = 6

caps = {}
for i in range(MAX_INDEX):
    cap = cv2.VideoCapture(i, BACKEND)
    if cap.isOpened():
        ok, frame = cap.read()
        if ok:
            caps[i] = cap
            print(f"Camera index {i}: working ({frame.shape[1]}x{frame.shape[0]})")
            continue
    cap.release()

if not caps:
    print("No working cameras found. Check the USB cables and try another USB port.")
else:
    print("\nCover ONE lens with your hand and see which window goes dark.")
    print("Remember: a laptop's built-in camera usually takes index 0.")
    print("Press q in any window to quit.\n")
    while True:
        for i, cap in caps.items():
            ok, frame = cap.read()
            if ok:
                cv2.putText(frame, f"INDEX {i}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, f"INDEX {i}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow(f"camera {i}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    for cap in caps.values():
        cap.release()
    cv2.destroyAllWindows()