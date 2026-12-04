"""按钮式自动流程的持续相机预览；动作期间只显示，不重新触发抓取。"""
import time
import cv2
import numpy as np
from .capture import marker_points
from .vision import detect_red
from .stability import StableWindow


class LivePreview:
    def __init__(self, cfg):
        self.vision = cfg['vision']
        self.require_tags = self.vision.get('require_tags', True)
        self.title = 'Cube pick live - q cancel / exit'
        self.status = ('Waiting for red cube and ArUco 0, 1' if self.require_tags
                       else 'Waiting for a red calibration block')
        self.cap = cv2.VideoCapture(self.vision['camera'])
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError('相机打不开，请关闭其他预览程序')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.vision['width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.vision['height'])
        self.window = StableWindow(point_count=9 if self.require_tags else 1)
        self.window.radius = 6.0
        self.window.seconds = 2.0
        self.window.min_frames = 1  # 按持续时间判断，不再额外要求8帧。
        self.tracking = False
        self.target_filter = None
        self.tracked_color = None

    def close(self):
        self.cap.release()
        try:
            cv2.destroyWindow(self.title)
        except cv2.error:
            pass

    def tick(self, status=None):
        if status is not None:
            self.status = status
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError('相机读帧失败，停止后续动作')
        markers = marker_points(frame) if self.require_tags else None
        scene_markers = markers.tolist() if markers is not None else []
        geometry_ready = markers is not None or not self.require_tags
        def detect(color, ranges):
            def eligible(pixel):
                return geometry_ready and self.target_filter({
                    'pixel': list(pixel), 'markers': scene_markers,
                    'frame_shape': list(frame.shape[:2]), 'frames': 1, 'color': color})
            if self.tracking and self.target_filter is not None:
                return detect_red(frame, self.vision['min_area'], ranges, single=False, accept_pixel=eligible)[0]
            return detect_red(frame, self.vision['min_area'], ranges, single=True)[0]
        red = detect('red', self.vision['red_ranges'])
        green = detect('green', self.vision['green_ranges']) if self.vision.get('green_ranges') else None
        color = 'red' if red is not None else ('green' if green is not None else None)
        target = red if color == 'red' else green
        scene = None
        if target is not None:
            cv2.drawContours(frame, [target['contour']], -1, (0,255,0), 2)
        if markers is not None:
            cv2.polylines(frame, markers.astype(np.int32).reshape(2,4,2), True, (255,255,0), 2)
        if self.tracking:
            if target is None or not geometry_ready:
                self.window.reset()
                self.tracked_color = None
                self.status = ('Waiting for eligible red cube + ArUco 0, 1' if self.target_filter is not None
                               else 'Need ONE red cube and BOTH ArUco 0, 1')
                if not self.require_tags:
                    self.status = 'Need ONE eligible red block'
            else:
                if self.tracked_color != color:
                    self.window.reset()
                    self.tracked_color = color
                points = np.vstack([target['pixel'], markers]) if self.require_tags else [target['pixel']]
                med = self.window.add(points, time.monotonic())
                self.status = '{}: stable {:.1f}/{:.1f}s'.format(color, self.window.elapsed, self.window.seconds)
                if med is not None:
                    scene = {'pixel':med[0].tolist(), 'markers':med[1:].tolist(),
                             'frame_shape':list(frame.shape[:2]), 'frames':len(self.window.samples), 'color':color}
        cv2.putText(frame, self.status, (10,25), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 2)
        cv2.imshow(self.title, frame)
        key = cv2.waitKey(1) & 0xff
        if key in (ord('q'),27) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt('用户退出实时预览')
        return scene

    def acquire(self, validate):
        print('持续预览：{}{}稳定约{:g}秒后生成目标，允许{:g}px波动。'.format(
            '红绿方块' if self.vision.get('green_ranges') else '红块',
            '和标签' if self.require_tags else '', self.window.seconds, self.window.radius), flush=True)
        self.window.reset()
        self.tracked_color = None
        self.tracking = True
        warning = None
        try:
            while True:
                scene = self.tick()
                if scene is not None:
                    try:
                        validate(scene)
                    except ValueError as error:
                        if str(error) != warning:
                            print('暂停：{}'.format(error), flush=True)
                        warning = str(error)
                        self.window.reset()
                    else:
                        self.status = 'Target ready - preparing path'
                        return scene
                time.sleep(.02)
        finally:
            self.tracking = False

    def wait(self, seconds):
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            self.tick()
            time.sleep(.02)

    def idle(self):
        self.tracking = False
        self.status = 'Cycle complete - preview only - q to exit'
        print('本次动作结束，保持实时预览，不会再次抓取。画面按q退出。', flush=True)
        try:
            while True:
                self.tick()
                time.sleep(.02)
        except KeyboardInterrupt:
            return
