# from ultralytics import RTDETR
#
# import os
# import cv2
# import math
# import numpy as np
# from ultralytics import RTDETR
#
# # Load RT-DETR model
# model = RTDETR("rtdetr_50.pt")
#
# image_folder = "kfs"
# CONF_THRESH = 0.25
# DISPLAY_SIZE = (480, 360)
#
# processed_images = []
#
# for img_name in sorted(os.listdir(image_folder)):
#
#     if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
#
#         img_path = os.path.join(image_folder, img_name)
#         print(f"\n📸 Image: {img_name}")
#
#         results = model.predict(
#             source=img_path,
#             conf=CONF_THRESH,
#             verbose=False
#         )
#
#         img = cv2.imread(img_path)
#
#         for r in results:
#
#             if r.boxes is not None:
#
#                 for box in r.boxes:
#
#                     x1, y1, x2, y2 = map(int, box.xyxy[0])
#                     cls_id = int(box.cls[0])
#                     conf = float(box.conf[0])
#
#                     class_name = model.names[cls_id]
#
#                     print(f"   ➤ {class_name} | confidence = {conf:.3f}")
#
#                     label = f"{class_name} {conf:.2f}"
#
#                     # Draw bounding box
#                     cv2.rectangle(img,
#                                   (x1, y1),
#                                   (x2, y2),
#                                   (0, 255, 0), 2)
#
#                     text_y = y1 - 10 if y1 - 10 > 20 else y1 + 25
#
#                     (tw, th), _ = cv2.getTextSize(
#                         label,
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.6,
#                         2
#                     )
#
#                     cv2.rectangle(
#                         img,
#                         (x1, text_y - th - 6),
#                         (x1 + tw + 6, text_y),
#                         (0, 255, 0),
#                         -1
#                     )
#
#                     cv2.putText(
#                         img,
#                         label,
#                         (x1 + 3, text_y - 3),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.6,
#                         (0, 0, 0),
#                         2
#                     )
#
#         img = cv2.resize(img, DISPLAY_SIZE)
#
#         cv2.putText(
#             img,
#             img_name,
#             (10, 30),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.8,
#             (255, 255, 255),
#             2
#         )
#
#         processed_images.append(img)
#
# # -------- GRID DISPLAY -------- #
#
# cols = 3
# rows = math.ceil(len(processed_images) / cols)
#
# while len(processed_images) < rows * cols:
#     processed_images.append(
#         np.zeros((DISPLAY_SIZE[1], DISPLAY_SIZE[0], 3), dtype="uint8")
#     )
#
# grid_rows = []
#
# for r in range(rows):
#     row_imgs = processed_images[r * cols:(r + 1) * cols]
#     grid_rows.append(cv2.hconcat(row_imgs))
#
# final_grid = cv2.vconcat(grid_rows)
#
# cv2.namedWindow("RT-DETR Predictions", cv2.WINDOW_NORMAL)
# cv2.resizeWindow("RT-DETR Predictions", 1600, 900)
#
# cv2.imshow("RT-DETR Predictions", final_grid)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


#webcam detection from here above one is for testing on particular folder q
# import cv2
# from ultralytics import RTDETR
#
# model = RTDETR("rtdetr_50.pt")
#
# CONF_THRESH = 0.5
#
# cap = cv2.VideoCapture(0)
#
# if not cap.isOpened():
#     print("Cannot open webcam")
#     exit()
#
# print("Webcam started. Press 'q' to quit.")
#
# while True:
#
#     ret, frame = cap.read()
#
#     if not ret:
#         print("Failed to grab frame")
#         break
#
#     results = model.predict(
#         source=frame,
#         conf=CONF_THRESH,
#         verbose=False
#     )
#
#     for r in results:
#
#         if r.boxes is not None:
#
#             for box in r.boxes:
#
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 cls_id = int(box.cls[0])
#                 conf = float(box.conf[0])
#
#                 class_name = model.names[cls_id]
#
#                 label = f"{class_name} {conf:.2f}"
#
#
#                 cv2.rectangle(
#                     frame,
#                     (x1, y1),
#                     (x2, y2),
#                     (0, 255, 0),
#                     2
#                 )
#
#
#                 text_y = y1 - 10 if y1 - 10 > 20 else y1 + 25
#
#                 (tw, th), _ = cv2.getTextSize(
#                     label,
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6,
#                     2
#                 )
#
#
#                 cv2.rectangle(
#                     frame,
#                     (x1, text_y - th - 6),
#                     (x1 + tw + 6, text_y),
#                     (0, 255, 0),
#                     -1
#                 )
#
#
#                 cv2.putText(
#                     frame,
#                     label,
#                     (x1 + 3, text_y - 3),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6,
#                     (0, 0, 0),
#                     2
#                 )
#
#
#     cv2.imshow("RT-DETR Webcam Detection", frame)
#
#
#     if cv2.waitKey(1) & 0xFF == ord("q"):
#         break
#
# # Release webcam
# cap.release()
# cv2.destroyAllWindows()

import cv2 as cv
import threading
import time
from ultralytics import RTDETR

# ---------------- CAMERA THREAD ---------------- #
class CameraThread:
    def __init__(self, src=0):
        self.cap = cv.VideoCapture(src, cv.CAP_DSHOW)
        self.ret = False
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.ret = ret
                self.frame = frame

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()


# ---------------- LOAD MODEL ---------------- #
model = RTDETR("rtdetr_50.pt")
CONF_THRESH = 0.5

# ---------------- START CAMERA ---------------- #
cam = CameraThread(0)

print("Webcam started. Press 'q' to quit.")

while True:

    start = time.time()

    ret, frame = cam.read()

    if not ret:
        continue

    # ---------------- RT-DETR INFERENCE ---------------- #
    results = model.predict(
        source=frame,
        conf=CONF_THRESH,
        verbose=False
    )

    for r in results:

        if r.boxes is None:
            continue

        for box in r.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            class_name = model.names[cls_id]
            label = f"{class_name} {conf:.2f}"

            # Draw bounding box
            cv.rectangle(frame, (x1, y1), (x2, y2),
                         (0, 255, 0), 2)

            text_y = y1 - 10 if y1 - 10 > 20 else y1 + 25

            (tw, th), _ = cv.getTextSize(
                label,
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )

            # Label background
            cv.rectangle(
                frame,
                (x1, text_y - th - 6),
                (x1 + tw + 6, text_y),
                (0, 255, 0),
                -1
            )

            # Label text
            cv.putText(
                frame,
                label,
                (x1 + 3, text_y - 3),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
    # ---------------- FPS ---------------- #
    fps = 1 / (time.time() - start)

    cv.putText(frame,
               f"FPS: {fps:.2f}",
               (10, 30),
               cv.FONT_HERSHEY_SIMPLEX,
               0.8,
               (0, 255, 255),
               2)

    # ---------------- DISPLAY ---------------- #
    cv.imshow("RT-DETR Webcam Detection", frame)

    if cv.waitKey(1) & 0xff == ord('q'):
        break

# ---------------- CLEANUP ---------------- #
cam.stop()
cv.destroyAllWindows()