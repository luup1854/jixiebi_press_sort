#!/usr/bin/env python3
"""Day 2 - 实操 02：USB 摄像头实时预览 + AprilTag (36h11) 标签检测体检。

用法（需要 VNC / 桌面环境）：
  DISPLAY=:0 python3 02_camera_preview.py
操作：
  画面中按 s 保存截图到 camera_check.jpg，按 q 退出。
"""
import pathlib

import cv2
import numpy as np

CAM_CANDIDATES = [
    '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0',
    0,
]


def open_camera():
    for src in CAM_CANDIDATES:
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = cap.read()
            if ok and frame is not None:
                print('已打开摄像头：{}（分辨率 {}x{}）'.format(src, frame.shape[1], frame.shape[0]))
                return cap
            cap.release()
    raise RuntimeError('无法打开 USB 摄像头，请检查 USB 接口和 ls /dev/video*')


def detect_apriltags(frame):
    aruco = cv2.aruco
    dictionary = (
        aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
        if hasattr(aruco, 'getPredefinedDictionary')
        else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11)
    )
    if hasattr(aruco, 'ArucoDetector'):
        corners, ids, _ = aruco.ArucoDetector(dictionary, aruco.DetectorParameters()).detectMarkers(frame)
    else:
        corners, ids, _ = aruco.detectMarkers(frame, dictionary, parameters=aruco.DetectorParameters_create())

    tags = []
    if ids is not None:
        for c, tid in zip(corners, ids.flatten().tolist()):
            pts = np.asarray(c[0], dtype=np.int32)
            cx, cy = pts.mean(axis=0)
            tags.append((tid, pts, (float(cx), float(cy))))
    return tags


def main():
    cap = open_camera()
    win = 'Day2 Camera & AprilTag Preview (s=save, q=quit)'
    save_path = pathlib.Path(__file__).resolve().parent / 'camera_check.jpg'
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            view = frame.copy()
            h, w = view.shape[:2]

            # 绘制画面中心十字线，方便观察相机视角是否居中
            cv2.line(view, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 220, 220), 1)
            cv2.line(view, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 220, 220), 1)

            tags = detect_apriltags(frame)
            for tid, pts, (cx, cy) in tags:
                cv2.polylines(view, [pts], True, (255, 100, 0), 2)
                cv2.circle(view, (int(round(cx)), int(round(cy))), 4, (0, 255, 0), -1)
                cv2.putText(
                    view, 'ID {} ({:.0f},{:.0f})'.format(tid, cx, cy),
                    (int(cx) - 45, int(cy) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2,
                )

            cv2.putText(
                view, 'Tags found: {} | Press s=save, q=quit'.format([t[0] for t in tags]),
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2,
            )
            cv2.imshow(win, view)
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q') or key == 27:
                break
            if key == ord('s'):
                cv2.imwrite(str(save_path), frame)
                print('已保存截图：{}'.format(save_path))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
