#!/usr/bin/env python3
"""Day 2 - 实操 03：无视觉定点吸泵搬运 —— 三点示教命令。

依次示教：
  1/3 观察位（自动打开 USB 摄像头预览，拖动到视野合适的位置按 Enter）
  2/3 吸取位（吸嘴中心轻贴小方块上表面，不压迫，按 Enter）
  3/3 放置位（吸嘴停在仓库正上方，留出带 30mm 方块越过盒沿的高度，按 Enter）

用法：
  DISPLAY=:0 python3 03_fixed_pick_teach.py
"""
import json
import pathlib
import select
import sys
import termios
import time

import cv2
from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000
CAM_CANDIDATES = [
    '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0',
    0,
]
DATA_FILE = pathlib.Path(__file__).resolve().parent / 'day2_fixed_pick.json'


def flush_stdin():
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError):
        pass


def read_stable_pose(mc):
    for _ in range(15):
        angles = mc.get_angles()
        coords = mc.get_coords()
        if (isinstance(angles, list) and len(angles) == 6 and
                isinstance(coords, list) and len(coords) == 6):
            return {'angles': angles, 'coords': coords}
        time.sleep(0.15)
    raise RuntimeError('无法读到有效关节角/坐标，请保持手稳后重试')


def open_camera():
    for src in CAM_CANDIDATES:
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
            cap.release()
    return None


def record_observe_with_preview(mc):
    """打开相机预览窗口，拖动到观察位后在画面或终端按 Enter 记录。"""
    cap = open_camera()
    win = '1/3 Observe Pose Preview (Enter=record, q=quit)'
    print('1/3 观察位：已打开相机预览。拖动到合适观察位并扶稳后，在画面或终端按 Enter 记录（q 退出）。', flush=True)
    flush_stdin()
    try:
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if ok and frame is not None:
                    view = frame.copy()
                    cv2.putText(view, 'Drag to Observe Pose -> Press Enter (q=quit)',
                                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2)
                    cv2.imshow(win, view)
                key = cv2.waitKey(30) & 0xFF
                if key in (13, 10):
                    return read_stable_pose(mc)
                if key in (ord('q'), 27):
                    raise KeyboardInterrupt('用户退出')
            else:
                time.sleep(0.05)

            # 同时支持在终端按 Enter
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().strip().lower()
                if line == 'q':
                    raise KeyboardInterrupt('用户退出')
                return read_stable_pose(mc)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def record_step(mc, prompt):
    while True:
        flush_stdin()
        ans = input(prompt + '（Enter 记录，q 退出）\n').strip().lower()
        if ans == 'q':
            raise KeyboardInterrupt('用户退出')
        if ans:
            print('请直接按 Enter。')
            continue
        try:
            pose = read_stable_pose(mc)
            print('  已记录 coords = {}'.format(pose['coords']))
            print('  已记录 angles = {}'.format(pose['angles']))
            return pose
        except RuntimeError as err:
            print('  未记录：{}，请扶稳再按 Enter。'.format(err))


def main():
    mc = MyCobot280(PORT, BAUD)
    try:
        print('请先扶稳机械臂前臂和末端，3 秒倒计时后松电。')
        for sec in (3, 2, 1):
            print('{}...'.format(sec), flush=True)
            time.sleep(1)
        mc.release_all_servos(1)
        mc.set_color(255, 180, 0)
        print('已松电！请全程保持支撑。\n')

        observe = record_observe_with_preview(mc)
        print('已记录 1/3 观察位：\n  coords = {}\n  angles = {}\n'.format(
            observe['coords'], observe['angles']))

        pick = record_step(mc, '2/3 吸取位置：拖动吸嘴中心轻贴小方块上表面，不压迫')
        place = record_step(mc, '3/3 放置位置：拖动吸嘴到仓库正上方（留出带着方块越过盒沿的高度）')

        payload = {
            'observe': observe,
            'pick': pick,
            'place': place,
            'needs_lock': True,
            'recorded_at': time.time(),
        }
        DATA_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('\n三点示教已保存到：{}'.format(DATA_FILE))
        print('下一步保持扶稳机械臂，运行执行命令：')
        print('  python3 04_fixed_pick_run.py')
    except KeyboardInterrupt:
        print('\n用户退出示教，请继续扶稳机械臂。')
        sys.exit(130)
    finally:
        mc.close()
        print('串口已关闭（舵机仍处于松电状态，请继续扶稳直到运行 04_fixed_pick_run.py 完成锁定）。')


if __name__ == '__main__':
    main()
