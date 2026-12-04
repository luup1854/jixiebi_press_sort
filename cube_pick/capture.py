"""沿用 HSV/ArUco；采集完整且稳定的观察画面。"""
import time
import cv2
import numpy as np
from . import vision
from .stability import StableWindow


def marker_points(frame):
    a = cv2.aruco
    dictionary = a.getPredefinedDictionary(a.DICT_4X4_50) if hasattr(a, 'getPredefinedDictionary') else a.Dictionary_get(a.DICT_4X4_50)
    if hasattr(a, 'ArucoDetector'):
        corners, ids, _ = a.ArucoDetector(dictionary, a.DetectorParameters()).detectMarkers(frame)
    else:
        corners, ids, _ = a.detectMarkers(frame, dictionary, parameters=a.DetectorParameters_create())
    ids = [] if ids is None else ids.flatten().tolist()
    if ids.count(0) != 1 or ids.count(1) != 1:
        return None
    return np.concatenate([corners[ids.index(i)][0] for i in (0, 1)]).astype(float)


def compare_scene(expected, actual, pixel_tolerance=3.0):
    if expected['frame_shape'] != actual['frame_shape']:
        raise ValueError('分辨率变化，请重标定')
    a, b = np.array(expected['markers']), np.array(actual['markers'])
    if a.shape != (8, 2) or b.shape != (8, 2) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('标签参考无效')
    if np.linalg.norm(a-b, axis=1).max() > pixel_tolerance:
        raise ValueError('标签画面变化超过 {:g} 像素，请检查相机、标签和观察位；不能沿用标定'.format(pixel_tolerance))


def stable_capture(cfg, teaching=False):
    v = cfg['vision']
    cap = cv2.VideoCapture(v['camera'])
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('相机打不开，请先关闭预览或取色窗口')
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, v['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, v['height'])
        for _ in range(5):
            cap.read()
        deadline = time.monotonic()+15
        window = StableWindow(teaching)
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('相机读帧失败')
            red, _ = vision.detect_red(frame, v['min_area'], v['red_ranges'], single=True)
            markers = marker_points(frame)
            if red is None or markers is None:
                window.reset()
                continue
            points = np.vstack([red['pixel'], markers])
            now = time.monotonic()
            med = window.add(points, now)
            if med is not None:
                return {'pixel': med[0].tolist(), 'markers': med[1:].tolist(),
                        'frame_shape': list(frame.shape[:2]), 'frames': len(window.samples)}
        raise RuntimeError('15 秒内未稳定识别到唯一红块和标签 0、1，请检查画面')
    finally:
        cap.release()
