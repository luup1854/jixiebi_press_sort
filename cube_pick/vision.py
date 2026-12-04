"""红色色块和 ArUco 检测，改编自按钮项目的 Vision。仅检测，不控制机械臂。"""
import cv2
import numpy as np

# 初始示例值，需使用项目根目录 hsv_picker.py 根据现场重新取色。
RED_RANGES = (((0, 150, 100), (10, 255, 255)),
              ((164, 150, 100), (179, 255, 255)))
MIN_AREA = 150


def detect_red(frame, min_area=MIN_AREA, red_ranges=None, single=False, accept_pixel=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for lo, hi in (RED_RANGES if red_ranges is None else red_ranges):
        mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= min_area]
    if accept_pixel is not None:
        eligible = []
        for contour in candidates:
            moments = cv2.moments(contour)
            if moments['m00'] and accept_pixel((moments['m10']/moments['m00'], moments['m01']/moments['m00'])):
                eligible.append(contour)
        candidates = eligible
    if single and len(candidates) != 1:
        return None, mask
    if not candidates:
        return None, mask
    contour = max(candidates, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if not moments['m00']:
        return None, mask
    selected = np.zeros_like(mask)
    cv2.drawContours(selected, [contour], -1, 255, -1)
    selected = cv2.bitwise_and(selected, mask)
    return {'pixel': (moments['m10'] / moments['m00'], moments['m01'] / moments['m00']),
            'area': float(cv2.contourArea(contour)), 'contour': contour, 'mask': selected}, mask


def detect_markers(frame):
    aruco = cv2.aruco
    dictionary = (aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
                  if hasattr(aruco, 'getPredefinedDictionary') else aruco.Dictionary_get(aruco.DICT_4X4_50))
    if hasattr(aruco, 'ArucoDetector'):
        corners, ids, _ = aruco.ArucoDetector(dictionary, aruco.DetectorParameters()).detectMarkers(frame)
    else:
        corners, ids, _ = aruco.detectMarkers(frame, dictionary, parameters=aruco.DetectorParameters_create())
    return [] if ids is None else [int(x) for x in ids.flatten()]
