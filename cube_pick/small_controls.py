"""新场地相机操作窗口。"""
import cv2
import numpy as np

from .small_vision import (camera, contours, draw, frame_from, hue_ranges, mask_for,
                           require_display, rectangle)


def color_picker(vision, color):
    require_display()
    title = 'HSV: click sample, a auto, s save, q quit'
    limits = (179, 255, 255)
    defaults = {'red': ([170, 95, 65], [10, 255, 255]),
                'green': ([38, 65, 55], [90, 255, 255]),
                'blue': ([94, 80, 55], [135, 255, 255]),
                'yellow': ([16, 95, 75], [36, 255, 255])}
    low, high = defaults[color]
    old = vision['hsv'].get(color)
    if old:
        low, high = old[0] if len(old) == 1 else (old[1][0], old[0][1])
    names = ['H min', 'S min', 'V min', 'H max', 'S max', 'V max']
    samples = []
    hsv = None

    def click(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and hsv is not None:
            point = hsv[y, x].astype(int)
            samples.append(point)
            print('采样 ({}, {}) HSV={}，已采 {} 点'.format(x, y, point.tolist(), len(samples)), flush=True)

    with camera(vision) as cap:
        cv2.namedWindow(title)
        cv2.setMouseCallback(title, click)
        for name, value, limit in zip(names, low+high, limits*2):
            cv2.createTrackbar(name, title, value, limit, lambda _: None)
        while True:
            frame = frame_from(cap, vision)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            values = [cv2.getTrackbarPos(name, title) for name in names]
            try:
                ranges = hue_ranges(values[:3], values[3:])
            except ValueError:
                ranges = []
            mask = mask_for(hsv, ranges)
            if vision['roi'] is not None:
                x, y, w, h = rectangle(vision['roi'], frame.shape)
                cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), (255, 255, 255), 1)
            cv2.imshow(title, frame)
            cv2.imshow('HSV mask', mask)
            key = cv2.waitKey(1) & 255
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord('a') and samples:
                points = np.array(samples)
                # 在色相环上从第一个样本展开，跨零的红色不会吞掉整个色环。
                start = points[0, 0]
                hue = (points[:, 0]-start+90) % 180-90+start
                if hue.max()-hue.min() > 55:
                    print('样本色相跨度过大，按 c 清空并在同色顶面重采', flush=True)
                    continue
                lo = ((int(hue.min())-5) % 180, max(0, int(points[:, 1].min())-25),
                      max(0, int(points[:, 2].min())-30))
                hi = ((int(hue.max())+5) % 180, min(255, int(points[:, 1].max())+25),
                      min(255, int(points[:, 2].max())+30))
                for name, value in zip(names, lo+hi):
                    cv2.setTrackbarPos(name, title, value)
            if key == ord('c'):
                samples.clear()
            if key == ord('s') and ranges:
                return ranges


def preview(vision, frames=None):
    if frames is None:
        require_display()
    with camera(vision) as cap:
        n = 0
        while frames is None or n < frames:
            frame = frame_from(cap, vision)
            items = contours(frame, vision) if vision['roi'] is not None else []
            n += 1
            if frames is not None or n % 30 == 1:
                print('帧 {} {}×{}  ROI {}'.format(n, frame.shape[1], frame.shape[0], vision['roi']))
                for obj in items:
                    print('  {} 中心 {} 面积 {:.0f}px² 长宽比 {:.2f} 填充 {:.2f} 合格={}'.format(
                        obj['color'], [round(p, 1) for p in obj['pixel']], obj['area'],
                        obj['aspect'], obj['fill'], obj['usable']))
            if frames is None:
                title = 'Small cube preview (q to quit)'
                cv2.imshow(title, draw(frame, vision, items))
                if cv2.waitKey(1) & 255 in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break


def marker_audit(vision, dictionary):
    """只读抽查。请在镜头下单独放一个有编号的实际物块。"""
    a = getattr(cv2, 'aruco', None)
    code = getattr(a, dictionary, None)
    if code is None or not dictionary.startswith('DICT_'):
        raise ValueError('当前 OpenCV 不支持指定码字典')
    library = (getattr(a, 'getPredefinedDictionary', None) or a.Dictionary_get)(code)
    seen = {}
    with camera(vision) as cap:
        for _ in range(30):
            frame = frame_from(cap, vision)
            if vision['roi'] is not None:
                x, y, w, h = rectangle(vision['roi'], frame.shape)
                frame = frame[y:y+h, x:x+w]
            if hasattr(a, 'ArucoDetector'):
                _, ids, _ = a.ArucoDetector(library).detectMarkers(frame)
            else:
                _, ids, _ = a.detectMarkers(frame, library)
            for ident in set(ids.flatten().tolist()) if ids is not None else ():
                seen[ident] = seen.get(ident, 0)+1
    print('字典 {}，30 帧命中次数 {}。请逐块记录，未检出也可能是码型、朝向或画质所致。'.format(dictionary, seen))
