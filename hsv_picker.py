# -*- coding: utf-8 -*-
"""
HSV 取色调参工具 —— 配合本目录 button_standalone_auto.py 吸附版使用
功能：
  1. 鼠标左键点击画面任意位置，显示该区域的 HSV / BGR 值
  2. 按 'a' 把当前点击的颜色自动加入采样，自动生成建议阈值
  3. 六个滑块实时调整 HSV 上下限，右侧窗口实时预览掩膜效果
  4. 按 'p' 打印可直接粘贴进 button_standalone_auto.py 的阈值配置
  5. 默认先3秒松电预览，Enter锁定当前位置后再取色；不发送位置或吸泵指令
  6. 按 's' 备份后保存并退出，等待下一条示教命令；q 不保存退出
"""

import argparse
import os
import select
import sys
import cv2
import numpy as np
import time
from cube_pick.source_config import load_source, save_source, hsv_changes

_SAVED = load_source()

CAM_ID = _SAVED['CAM_ID']       # 支持/dev/v4l/by-id/固定路径、相机编号，None自动扫描
SAMPLE_RADIUS = 5   # 点击时取周围 5px 半径的平均色

def open_camera(cam_id=None, max_scan=16):
    """cam_id 为 None 时自动扫描 video0~video15，返回第一个能出图的设备"""
    candidates = [cam_id] if cam_id is not None else range(max_scan)
    for i in candidates:
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            cap.release()
            continue
        ok = False
        for _ in range(10):
            ret, _ = cap.read()
            if ret:
                ok = True
                break
            time.sleep(0.05)
        if ok:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print("相机已打开:", i if isinstance(i, str) else f"/dev/video{i}")
            return cap
        cap.release()
    return None

# 滑块初始值（先给一组偏宽的红色范围，方便演示）
_lo, _hi = _SAVED['RED_LO_1'], _SAVED['RED_HI_1']
if _lo[0] == 0 and _SAVED['RED_HI_2'][0] == 179:
    _lo = _SAVED['RED_LO_2']
INIT = dict(zip(('H_lo','S_lo','V_lo','H_hi','S_hi','V_hi'), _lo + _hi))

samples = []        # 采集到的 HSV 样本点
clicked_hsv = None  # 最近一次点击的 HSV 值

def nothing(x):
    pass

def get_trackbars():
    vals = {k: cv2.getTrackbarPos(k, "controls") for k in INIT}
    lo = np.array([vals["H_lo"], vals["S_lo"], vals["V_lo"]])
    hi = np.array([vals["H_hi"], vals["S_hi"], vals["V_hi"]])
    return lo, hi

def on_mouse(event, x, y, flags, param):
    global clicked_hsv
    if event == cv2.EVENT_LBUTTONDOWN and param is not None:
        hsv_frame, _ = param
        r = SAMPLE_RADIUS
        patch = hsv_frame[max(0, y-r):y+r, max(0, x-r):x+r]
        clicked_hsv = patch.reshape(-1, 3).mean(axis=0).astype(int)
        print(f"点击 ({x},{y}) -> HSV={tuple(clicked_hsv)}  "
              f"(按 'a' 加入采样)")

def suggest_range(samples):
    """根据采样点自动生成建议上下限（带一点余量）"""
    arr = np.array(samples)
    lo = arr.min(axis=0) - [8, 40, 40]
    hi = arr.max(axis=0) + [8, 40, 40]
    lo = np.clip(lo, [0, 0, 0], [180, 255, 255])
    hi = np.clip(hi, [0, 0, 0], [180, 255, 255])
    return lo.astype(int), hi.astype(int)

def print_config(lo, hi):
    print("\n========== 粘贴到 button_standalone_auto.py ==========")
    if samples:
        slo, shi = suggest_range(samples)
        print("# 根据采样点自动生成的建议值：")
        print(f"np.array({list(slo)}), np.array({list(shi)})")
    print("# 当前滑块的值：")
    print(f"np.array({list(lo)}), np.array({list(hi)})")
    print("=============================================\n")

def position_camera(robot, cap):
    """仅手扶预览；Enter调用已验证的锁定工具，不发送目标位置。"""
    from teach_lock import lock_for_teaching
    print('手扶调整相机视角，找到红块和标签；在画面或终端按Enter锁定当前位置，再取色。', flush=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('调角度时相机读帧失败')
        cv2.putText(frame, 'Support arm | Enter: lock here | q: exit', (10,25),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,255), 2)
        cv2.imshow('camera', frame)
        key = cv2.waitKey(1) & 0xff
        enter = key in (10,13)
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line or line.strip().lower() == 'q':
                raise KeyboardInterrupt('终端退出')
            enter = enter or not line.strip()
        if key in (ord('q'),27) or cv2.getWindowProperty('camera',cv2.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt('退出调角度预览')
        if enter:
            lock_for_teaching(robot)
            print('当前位置已锁定；确认能自行保持后移开支撑，现在开始取色。', flush=True)
            return


def color_key():
    """图形窗口按键，或SSH终端单字母+Enter；终端命令不交给shell执行。"""
    key = cv2.waitKey(1) & 0xff
    if key in (ord('q'),27):
        return key
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line:
            return ord('q')
        command = line.strip().lower()
        if command in ('a','p','s','c','q'):
            return ord(command)
        if command:
            print('请输入单个字母a/p/s/c/q后按Enter；取色程序运行时不用输入shell命令。', flush=True)
    return key


def pick_colors(cap, color='red'):
    global samples, clicked_hsv
    samples, clicked_hsv = [], None
    cv2.namedWindow("camera")
    cv2.namedWindow("mask")
    cv2.namedWindow("controls", cv2.WINDOW_NORMAL)
    for k, v in INIT.items():
        cv2.createTrackbar(k, "controls", v, 255, nothing)
    cv2.setTrackbarMax("H_lo", "controls", 180)
    cv2.setTrackbarMax("H_hi", "controls", 180)

    frame_holder = [None]

    def mouse_cb(event, x, y, flags, param):
        if frame_holder[0] is not None:
            on_mouse(event, x, y, flags, frame_holder[0])

    cv2.setMouseCallback("camera", mouse_cb)

    print("操作说明：左键取色 | a=加入采样 | p=打印配置 | s=保存{}阈值并退出 | c=清空采样 | q=退出".format(color), flush=True)
    print("远程电脑：在运行本程序的终端输入p/s等字母，再按Enter；无需树莓派接键盘。", flush=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError('取色时相机读帧失败')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        frame_holder[0] = (hsv, frame)

        lo, hi = get_trackbars()
        # 红色跨 0 度时 H_lo > H_hi，自动拆两段
        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, lo, hi)
        else:
            mask = cv2.inRange(hsv, np.array([0, lo[1], lo[2]]), hi) | \
                   cv2.inRange(hsv, lo, np.array([180, hi[1], hi[2]]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        # 在原图上叠加掩膜覆盖效果
        overlay = frame.copy()
        overlay[mask > 0] = (0, 255, 255)
        view = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

        if clicked_hsv is not None:
            cv2.putText(view, f"HSV: {tuple(clicked_hsv)}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(view, f"samples: {len(samples)}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("camera", view)
        cv2.imshow("mask", mask)

        key = color_key()
        if key in (ord('q'),27) or cv2.getWindowProperty('camera',cv2.WND_PROP_VISIBLE) < 1:
            break
        elif key == ord('a') and clicked_hsv is not None:
            samples.append(list(clicked_hsv))
            print(f"已加入采样点 {len(samples)}: {list(clicked_hsv)}")
        elif key == ord('c'):
            samples = []
            print("已清空采样")
        elif key == ord('p'):
            print_config(lo, hi)
        elif key == ord('s'):
            try:
                if color == 'green':
                    if lo[0] > hi[0] or any(int(a) > int(b) for a, b in zip(lo, hi)):
                        raise ValueError('绿色HSV下限不得大于上限')
                    changes = {'GREEN_LO': lo.tolist(), 'GREEN_HI': hi.tolist()}
                else:
                    changes = hsv_changes(lo, hi)
                backup = save_source(changes)
                print('{}阈值已保存到本目录 button_standalone_auto.py；原文件备份：'.format(color), backup)
                print('取色已结束；参数已保存，机械臂状态按启动模式保持。')
                return
            except (ValueError, OSError) as error:
                print('保存失败：', error)


def main():
    parser = argparse.ArgumentParser(description='先手扶调相机、Enter锁定，再取色；s保存退出')
    parser.add_argument('--camera-only', action='store_true', help='仅取色，不连接串口或松电/锁定')
    parser.add_argument('--color', choices=['red', 'green'], default='red', help='选择保存红色或绿色阈值')
    args = parser.parse_args()
    if args.color == 'green':
        lo = _SAVED.get('GREEN_LO') or [40, 80, 60]
        hi = _SAVED.get('GREEN_HI') or [85, 255, 255]
        INIT.update(dict(zip(('H_lo','S_lo','V_lo','H_hi','S_hi','V_hi'), lo + hi)))
    if not os.environ.get('DISPLAY'):
        raise RuntimeError('请在桌面终端使用 DISPLAY=:0 运行')
    cap, robot = None, None
    release_attempted, locked = False, False
    try:
        # 相机失败时不释放舵机，避免松电后才发现无法预览。
        cap = open_camera(CAM_ID)
        if cap is None:
            raise RuntimeError('打不开相机，请先关闭其他相机窗口')
        cv2.namedWindow('camera')
        if not args.camera_only:
            from cube_pick.hardware import Robot
            from cube_pick.settings import load_config
            from teach_release import release_for_teaching
            cfg = load_config()
            cfg['robot'].update(port=_SAVED['PORT'], baud=_SAVED['BAUD'])
            robot = Robot(cfg)
            print('取色前先扶稳前臂和末端；即将3秒倒计时松电，手动调视角后按Enter锁定。', flush=True)
            release_attempted = True
            release_for_teaching(robot.mc)
            position_camera(robot,cap)
            locked = True
        if args.color == 'red':
            pick_colors(cap)
        else:
            pick_colors(cap, 'green')
    finally:
        try:
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
        finally:
            if robot is not None:
                robot.close()
            if release_attempted and not locked:
                print('锁定流程未完成，请继续支撑机械臂；程序不会擅自重新上电或移动。', flush=True)
            elif locked:
                print('已退出取色，机械臂保持锁定；等待你运行三点记录命令。', flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print('用户退出取色。')
        sys.exit(130)
    except Exception as error:
        print('取色停止：{}'.format(error), flush=True)
        sys.exit(1)
