"""单进程预览：终端或画面按 Enter；自动模式在稳定识别后返回。"""
import select
import sys
import time
import cv2
import numpy as np
from .capture import marker_points
from .vision import detect_red
from .stability import StableWindow


def preview(cfg, automatic=False, validate=None, timeout=None, teaching=False, on_record=None,
            single_frame=False):
    v = cfg['vision']
    cap = cv2.VideoCapture(v['camera'])
    title = 'Cube detection - q exit' if automatic else 'Cube teaching - Enter record / q exit'
    try:
        if not cap.isOpened():
            raise RuntimeError('相机打不开；请关闭其他预览或取色程序')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, v['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, v['height'])
        for _ in range(5):
            cap.read()
        instant = single_frame or (teaching and not automatic)
        window = None if instant else StableWindow()
        warning = None
        start = time.monotonic()
        if instant:
            print('单帧识别：检测到唯一红块和 ArUco 0、1，' +
                  ('自动计算目标。' if automatic else '即可按 Enter 记录。') +
                  '无需持续稳定或累计多帧。', flush=True)
        else:
            print('等待稳定红块和 ArUco 0、1。' + ('识别稳定后自动进入下一步。' if automatic else '在终端或画面按 Enter 记录。'), flush=True)
            print('画面稳定条件：波动半径 {:g}px，持续 {:g}s，至少 {} 帧。'.format(window.radius, window.seconds, window.min_frames), flush=True)
        while True:
            now = time.monotonic()
            if timeout is not None and now-start > timeout:
                raise RuntimeError('等待有效画面超时，未执行后续动作')
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('相机读帧失败')
            red, _ = detect_red(frame, v['min_area'], v['red_ranges'], single=True)
            markers = marker_points(frame)
            scene = None
            status = 'Need exactly ONE red target' if red is None else 'Need both ArUco 0 and 1'
            if red is not None and markers is not None:
                points = np.vstack([red['pixel'], markers])
                med = points if instant else window.add(points, now)
                if not instant:
                    status = 'Stabilizing {:.1f}/{:g}s | {}/{} frames | {:g}px'.format(
                        min(window.elapsed, window.seconds), window.seconds,
                        min(len(window.samples), window.min_frames), window.min_frames, window.radius)
                if med is not None:
                    scene = {'pixel': med[0].tolist(), 'markers': med[1:].tolist(),
                             'frame_shape': list(frame.shape[:2]), 'frames': 1 if instant else len(window.samples)}
                cv2.drawContours(frame, [red['contour']], -1, (0, 255, 0), 2)
                cv2.polylines(frame, markers.astype(np.int32).reshape(2, 4, 2), True, (255, 255, 0), 2)
            else:
                if window is not None:
                    window.reset()
            if scene is not None and validate is not None:
                try:
                    validate(scene)
                    warning = None
                except ValueError as error:
                    if str(error) != warning:
                        print('暂停：{}'.format(error), flush=True)
                    warning = str(error)
                    scene = None
                    status = 'Reference/target check failed - see terminal'
            cv2.putText(frame, 'READY - Enter to record' if scene else status,
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0) if scene else (0, 0, 255), 2)
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xff
            enter = key in (10, 13)
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise KeyboardInterrupt('终端关闭')
                if line.strip().lower() == 'q':
                    raise KeyboardInterrupt('用户退出')
                enter = enter or not line.strip()
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt('用户退出预览')
            if scene is not None and (automatic or enter):
                if on_record is None:
                    return scene
                try:
                    return on_record(scene)
                except (ValueError, RuntimeError) as error:
                    print('未记录：{}；调整后再按 Enter。'.format(error), flush=True)
                    continue
            if enter:
                print('尚未记录：{}。'.format(warning or status), flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
