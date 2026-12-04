"""新场地 USB 画面、四色顶面识别和无标签视角检查。"""
import base64
import math
import os
import time
from contextlib import contextmanager

import cv2
import numpy as np

from .settings import vector
from .stability import StableWindow

COLORS = {'红': 'red', '绿': 'green', '蓝': 'blue', '黄': 'yellow'}
NAMES = {value: key for key, value in COLORS.items()}
INK = {'red': (60, 60, 255), 'green': (60, 255, 60),
       'blue': (255, 130, 30), 'yellow': (0, 230, 255)}


def rectangle(value, shape):
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(type(x) is not int for x in value):
        raise ValueError('请先用真实相机画面框选 ROI')
    x, y, w, h = value
    if min(x, y) < 0 or min(w, h) < 12 or x+w > shape[1] or y+h > shape[0]:
        raise ValueError('框选区域超出实际画面或尺寸过小')
    return x, y, w, h


def hue_ranges(lo, hi):
    if not all(vector(x, 3) for x in (lo, hi)) or not (
            0 <= lo[0] <= 179 and 0 <= hi[0] <= 179 and
            all(0 <= a <= b <= 255 for a, b in zip(lo[1:], hi[1:]))):
        raise ValueError('无效的 HSV 上下限')
    if lo[0] <= hi[0]:
        return [[lo, hi]]
    return [[[0]+lo[1:], hi], [lo, [179]+hi[1:]]]


def mask_for(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
    return mask


def contours(frame, vision):
    """含越界形状的轮廓也可供预览调参。吸取只接受完整、独立的近方形顶面。"""
    x, y, w, h = rectangle(vision['roi'], frame.shape)
    hsv = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
    close = vision['close_px']
    kernel = np.ones((close, close), np.uint8)
    result = []
    for color, ranges in vision['hsv'].items():
        mask = mask_for(hsv, ranges)
        if close > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in found:
            area = float(cv2.contourArea(contour))
            if area < 20:
                continue
            (cx, cy), (a, b), rotation = cv2.minAreaRect(contour)
            if min(a, b) < 1:
                continue
            # 黑白贴码形成内部空洞时，外轮廓仍可给出顶面中心。
            contour_mask = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, cv2.FILLED)
            coverage = cv2.countNonZero(cv2.bitwise_and(contour_mask, mask))/max(1, cv2.countNonZero(contour_mask))
            min_x, min_y, rw, rh = cv2.boundingRect(contour)
            bounds = vision['area_px'].get(color)
            usable = (bounds is not None and bounds[0] <= area <= bounds[1] and
                      max(a, b)/min(a, b) <= vision['max_aspect'] and
                      area/(a*b) >= vision['min_fill'] and coverage >= .20 and
                      min_x > 0 and min_y > 0 and min_x+rw < w and min_y+rh < h)
            result.append({'color': color, 'pixel': [cx+x, cy+y], 'area': area,
                           'aspect': max(a, b)/min(a, b), 'fill': area/(a*b),
                           'coverage': coverage, 'size': min(a, b), 'usable': usable,
                           'box': ((cx+x, cy+y), (a, b), rotation)})
    for i, item in enumerate(result):
        for other in result[:i]:
            if item['color'] == other['color']:
                continue
            _, overlap = cv2.rotatedRectangleIntersection(item['box'], other['box'])
            if overlap is not None and abs(cv2.contourArea(overlap)) > .25*min(item['area'], other['area']):
                item['usable'] = other['usable'] = False
    return result


def draw(frame, vision, items):
    view = frame.copy()
    if vision['roi'] is not None:
        x, y, w, h = rectangle(vision['roi'], frame.shape)
        cv2.rectangle(view, (x, y), (x+w-1, y+h-1), (255, 255, 255), 1)
    for item in items:
        color = INK[item['color']] if item['usable'] else (170, 170, 170)
        point = tuple(round(p) for p in item['pixel'])
        cv2.polylines(view, [cv2.boxPoints(item['box']).astype(np.int32)], True, color, 2)
        cv2.circle(view, point, 3, color, -1)
        label = '{} {:.0f}px {:.2f}'.format(item['color'], item['area'], item['aspect'])
        cv2.putText(view, label, point, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    return view


def require_display():
    if not os.environ.get('DISPLAY'):
        raise ValueError('此操作需要桌面显示，请在树莓派桌面终端运行')


@contextmanager
def camera(vision):
    cap = cv2.VideoCapture(vision['camera'], cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError('USB 相机打开失败，请检查设备路径和占用')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, vision['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, vision['height'])
        for _ in range(5):
            frame_from(cap, vision)
        yield cap
    finally:
        cap.release()


def frame_from(cap, vision):
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError('USB 相机读帧失败')
    shape = (vision['height'], vision['width'], 3)
    if frame.shape != shape:
        raise ValueError('相机实际尺寸 {} 与配置 {} 不一致'.format(frame.shape, shape))
    return frame


def select_rect(frame, title):
    require_display()
    try:
        rect = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyWindow(title)
    return list(rectangle(tuple(map(int, rect)), frame.shape))


def save_reference(frame, rect):
    x, y, w, h = rectangle(rect, frame.shape)
    if not (16 <= w <= 100 and 16 <= h <= 100):
        raise ValueError('每块视角基准应为 16～100 像素宽高')
    gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
    if gray.std() < 10:
        raise ValueError('视角基准纹理不足，请选清晰印字或固定台面细节')
    ok, png = cv2.imencode('.png', gray)
    if not ok:
        raise RuntimeError('视角基准编码失败')
    return {'rect': rect, 'png': base64.b64encode(png).decode('ascii')}


class ViewCheck:
    def __init__(self, references, vision):
        if len(references) != 2:
            raise ValueError('请记录两块固定台面视角基准')
        self.limit = vision['view_shift_px']
        shape = (vision['height'], vision['width'])
        self.patches = []
        for record in references:
            x, y, w, h = rectangle(record['rect'], shape)
            data = np.frombuffer(base64.b64decode(record['png'], validate=True), dtype=np.uint8)
            patch = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if patch is None or patch.shape != (h, w) or patch.std() < 10:
                raise ValueError('视角基准图样无效，请重新记录')
            self.patches.append((x, y, w, h, patch))

    def __call__(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        for x, y, w, h, patch in self.patches:
            left, top = max(0, x-12), max(0, y-12)
            crop = gray[top:min(height, y+h+12), left:min(width, x+w+12)]
            correlations = cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (px, py) = cv2.minMaxLoc(correlations)
            shift = math.hypot(left+px-x, top+py-y)
            if score < .78 or shift > self.limit:
                raise ValueError('观察画面基准变化，位置 ({}, {})，相似度 {:.2f}，偏移 {:.1f}px。'
                                 '请核对遮挡、相机和观察位'.format(x, y, score, shift))


def stable_target(cap, vision, choose, view_check, timeout=12, gui=False):
    window = StableWindow(point_count=1)
    identity = None
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        frame = frame_from(cap, vision)
        if view_check is not None:
            view_check(frame)
        items = contours(frame, vision)
        if gui:
            cv2.imshow('Small cube sort (q to stop)', draw(frame, vision, items))
            if cv2.waitKey(1) & 255 in (ord('q'), 27):
                raise KeyboardInterrupt
        target = choose([obj for obj in items if obj['usable']])
        key = None if target is None else (target['color'], target.get('slot'))
        if key != identity or key is None:
            identity = key
            window.reset()
        if target is not None:
            med = window.add([target['pixel']], time.monotonic())
            if med is not None:
                return dict(target, pixel=med[0].tolist(), frame_shape=list(frame.shape[:2]))
    return None
