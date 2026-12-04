#!/usr/bin/env python3
# Day 2 - 实操 06：视觉识别颜色按压按钮（2 点快捷标定 + 任意移动自动跟随按压）。
#
# 复用 05_hsv_4color_picker.py 保存的 day2_hsv_colors.json 颜色阈值。
#
# 用法（需要 VNC / 桌面环境）：
#   DISPLAY=:0 python3 06_vision_button_press.py --teach --color red   # 2点快捷标定（约2分钟）
#   DISPLAY=:0 python3 06_vision_button_press.py --hover --color red   # 上方(+30mm)试走验收对准
#   DISPLAY=:0 python3 06_vision_button_press.py --color red           # 正式识别颜色并自动按压
#   DISPLAY=:0 python3 06_vision_button_press.py --color green --once  # 按绿按钮 1 次后退出
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块
import math  # 导入数学模块，用于计算欧氏距离与旋转角
import pathlib  # 导入路径模块
import select  # 导入 select 模块，支持非阻塞终端回车
import sys  # 导入系统模块
import termios  # 导入终端控制模块
import time  # 导入时间模块

import cv2  # 导入 OpenCV 库
import numpy as np  # 导入 NumPy 库
from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
CAM_CANDIDATES = [
    '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0',
    0,
]
DIR = pathlib.Path(__file__).resolve().parent  # 当前脚本所在目录
HSV_FILE = DIR / 'day2_hsv_colors.json'  # 复用 05 脚本生成的 HSV 配置文件
CALIB_FILE = DIR / 'day2_vision_button.json'  # 保存 2 点相似变换标定结果


def flush_stdin():
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError):
        pass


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
    raise RuntimeError('无法打开 USB 摄像头')


def read_stable_pose(mc):
    for _ in range(15):
        angles = mc.get_angles()
        coords = mc.get_coords()
        if (isinstance(angles, list) and len(angles) == 6 and
                isinstance(coords, list) and len(coords) == 6):
            return {'angles': angles, 'coords': coords}
        time.sleep(0.15)
    raise RuntimeError('无法读到有效机械臂姿态，请保持手稳重试')


def wait_until_stopped(mc, timeout=20.0):
    time.sleep(0.4)
    deadline = time.monotonic() + timeout
    settled = 0
    while time.monotonic() < deadline:
        moving = mc.is_moving()
        if isinstance(moving, int) and moving == 0:
            settled += 1
            if settled >= 3:
                return
        else:
            settled = 0
        time.sleep(0.2)
    raise RuntimeError('等待机械臂停止超时')


def countdown(seconds, message):
    print(message + '（Ctrl+C 取消）', flush=True)
    for sec in range(seconds, 0, -1):
        print('{}...'.format(sec), flush=True)
        time.sleep(1)


def detect_color_target(frame, roi, ranges, min_area=350):
    rx, ry, rw, rh = roi
    crop = frame[ry:ry + rh, rx:rx + rw]  # 裁剪 ROI，屏蔽框外干扰
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        (cx, cy), (w, h), _ = cv2.minAreaRect(cnt)
        if min(w, h) < 8:
            continue
        if best is None or area > best['area']:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            best = {
                'pixel': [float(rx + cx), float(ry + cy)],  # 还原为整图坐标
                'area': area,
                'rect': (rx + bx, ry + by, bw, bh),
            }
    return best


def capture_target_pixel(cap, roi, ranges, title):
    win = title + ' (Enter=record, q=quit)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # 允许窗口缩放
    cv2.resizeWindow(win, 960, 720)  # 放大标定采点窗口至 960x720
    print(title + '：确认画面绿框稳定套住按钮、手移出画面后按 Enter 记录（q 退出）。', flush=True)
    flush_stdin()
    rx, ry, rw, rh = roi
    history = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            target = detect_color_target(frame, roi, ranges)
            view = frame.copy()
            cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2)
            if target:
                x, y, w, h = target['rect']
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
                u, v = target['pixel']
                cv2.circle(view, (int(u), int(v)), 4, (0, 0, 255), -1)
                history.append(target['pixel'])
                if len(history) > 8:
                    history.pop(0)
                status = 'Locked ({:.1f}, {:.1f}) A={:.0f} -> Press Enter'.format(u, v, target['area'])
            else:
                history.clear()
                status = 'Target not found inside ROI'
            cv2.putText(view, status, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 160), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(30) & 0xFF
            triggered = key in (13, 10)
            if key in (ord('q'), 27):
                raise KeyboardInterrupt('用户退出')
            if not triggered and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().strip().lower()
                if line == 'q':
                    raise KeyboardInterrupt('用户退出')
                triggered = True
            if triggered:
                if len(history) < 3:
                    print('  未稳定识别到按钮，请调整位置后再按 Enter。')
                    continue
                arr = np.array(history[-5:], dtype=float)
                return [float(arr[:, 0].mean()), float(arr[:, 1].mean())]
    finally:
        cv2.destroyWindow(win)


def fit_similarity_2pts(p1_px, p1_xy, p2_px, p2_xy):
    du, dv = p2_px[0] - p1_px[0], p2_px[1] - p1_px[1]
    dx, dy = p2_xy[0] - p1_xy[0], p2_xy[1] - p1_xy[1]
    d_px = math.hypot(du, dv)
    d_mm = math.hypot(dx, dy)
    if d_px < 25.0 or d_mm < 25.0:
        raise ValueError('两点距离太近（像素 {:.1f}px，机械臂 {:.1f}mm），请把两点拉开 8~12 cm 重测'.format(d_px, d_mm))
    scale = d_mm / d_px  # 毫米/像素比例尺
    theta = math.atan2(dy, dx) - math.atan2(dv, du)  # 相机坐标系相对底座坐标系的旋转角
    return {
        'p1_px': p1_px,
        'p1_xy': p1_xy,
        'scale_mm_per_px': round(scale, 5),
        'theta_rad': round(theta, 6),
        'theta_deg': round(math.degrees(theta), 2),
    }


def pixel_to_xy(model, px):
    du = px[0] - model['p1_px'][0]
    dv = px[1] - model['p1_px'][1]
    s = model['scale_mm_per_px']
    c = math.cos(model['theta_rad'])
    sn = math.sin(model['theta_rad'])
    x = model['p1_xy'][0] + s * (c * du - sn * dv)
    y = model['p1_xy'][1] + s * (sn * du + c * dv)
    return [round(x, 2), round(y, 2)]


def do_teach(mc, cap, hsv_data, color_name):
    roi = hsv_data['roi']
    ranges = hsv_data['colors'][color_name]

    print('\n=== 步骤 1/3：确认观察位 ===')
    win = 'Observe Preview (Enter=keep current, m=release & drag, q=quit)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # 允许窗口缩放
    cv2.resizeWindow(win, 960, 720)  # 放大观察位预览窗口至 960x720
    print('已打开实时预览：按 Enter 直接沿用当前姿态为观察位；按 m 松电手动重摆；按 q 退出。')
    flush_stdin()
    mode = None
    try:
        while mode is None:
            ok, frame = cap.read()
            if ok and frame is not None:
                view = frame.copy()
                rx, ry, rw, rh = roi
                cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2)
                cv2.putText(view, 'Enter=keep pose | m=drag new pose | q=quit',
                            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 160), 2)
                cv2.imshow(win, view)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10):
                mode = 'keep'
            elif key == ord('m'):
                mode = 'drag'
            elif key in (ord('q'), 27):
                raise KeyboardInterrupt('用户退出')
            elif select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().strip().lower()
                mode = 'drag' if line == 'm' else ('quit' if line == 'q' else 'keep')
                if mode == 'quit':
                    raise KeyboardInterrupt('用户退出')
    finally:
        cv2.destroyWindow(win)

    if mode == 'drag':
        countdown(3, '请双手扶稳机械臂，即将松电重摆观察位')
        mc.release_all_servos(1)
        mc.set_color(255, 180, 0)
        flush_stdin()
        input('拖到合适观察位并扶稳后按 Enter 锁定记录...\n')
        observe = read_stable_pose(mc)
        countdown(3, '请继续扶稳，即将锁定观察位')
        mc.focus_all_servos()
        time.sleep(0.6)
    else:
        observe = read_stable_pose(mc)
    print('观察位已记录：coords = {}'.format(observe['coords']))

    pts = []
    for idx, label in ((1, '位置 A（工作区一侧）'), (2, '位置 B（与位置 A 拉开 8~12 cm）')):
        print('\n=== 步骤 {}/3：采集标定点 {} ==='.format(idx + 1, label))
        px = capture_target_pixel(cap, roi, ranges, 'Point {} Pixel'.format(idx))
        print('  点 {} 像素已记录：{}'.format(idx, [round(v, 1) for v in px]))

        flush_stdin()
        input('请保持按钮绝对不动，双手扶稳机械臂后按 Enter 开始 3 秒松电...\n')
        countdown(3, '即将松电，请持续扶稳前臂与末端')
        mc.release_all_servos(1)
        mc.set_color(255, 180, 0)

        flush_stdin()
        input('轻扶末端垂直压住按钮中心（刚好触发即可），按 Enter 记录机械臂坐标...\n')
        pose = read_stable_pose(mc)
        print('  点 {} 坐标已记录：{}'.format(idx, pose['coords']))
        pts.append((px, pose))

        countdown(3, '请继续扶稳，即将锁定舵机')
        mc.focus_all_servos()
        time.sleep(0.6)
        countdown(3, '舵机已锁定！确认稳住后移开双手，即将回观察位')
        mc.set_color(0, 160, 255)
        mc.send_angles(observe['angles'], 18)
        wait_until_stopped(mc)

    (px1, pose1), (px2, pose2) = pts
    sim = fit_similarity_2pts(px1, pose1['coords'][:2], px2, pose2['coords'][:2])
    press_z = round((pose1['coords'][2] + pose2['coords'][2]) / 2.0, 2)  # 取两点按压高度均值
    ref_rpy = [round(v, 2) for v in pose1['coords'][3:]]  # 保留垂直按压姿态角

    payload = {
        'observe': observe,
        'similarity': sim,
        'press_z': press_z,
        'ref_rpy': ref_rpy,
        'calibrated_at': time.time(),
    }
    CALIB_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n2 点视觉标定完成！比例尺 = {:.4f} mm/px，相机旋转角 = {:.2f}°，按压 Z = {:.2f} mm'.format(
        sim['scale_mm_per_px'], sim['theta_deg'], press_z))
    print('下一步可先上方试走验证对准：')
    print('  DISPLAY=:0 python3 06_vision_button_press.py --hover --color {}'.format(color_name))


def do_run(mc, cap, hsv_data, calib, color_name, hover_only=False, once=False, lift_mm=30.0):
    roi = hsv_data['roi']
    ranges = hsv_data['colors'][color_name]
    observe = calib['observe']
    sim = calib['similarity']
    press_z = calib['press_z']
    ref_rpy = calib['ref_rpy']

    countdown(2, '请确认周围无障碍并移开双手，即将先回观察位')
    mc.set_color(0, 160, 255)
    mc.send_angles(observe['angles'], 18)
    wait_until_stopped(mc)

    win = 'Vision Button Press [{}] (q=quit)'.format(color_name.upper())
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # 允许窗口缩放
    cv2.resizeWindow(win, 960, 720)  # 放大视觉按压监控窗口至 960x720
    rx, ry, rw, rh = roi
    stable_pts = []  # 连续稳定帧缓存
    last_pressed_px = None  # 上一次按压位置，用于防止原地重复狂按
    count = 0

    print('\n开始视觉{}（目标颜色：{}；按 q 退出）...'.format(
        '上方试走验证' if hover_only else '识别颜色自动按压', color_name))
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            target = detect_color_target(frame, roi, ranges)
            view = frame.copy()
            cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2)

            if target:
                u, v = target['pixel']
                x, y, w, h = target['rect']
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(view, (int(u), int(v)), 4, (0, 0, 255), -1)

                # 必须把按钮挪开超过 15px 才触发下一次按压
                if last_pressed_px is not None and math.hypot(u - last_pressed_px[0], v - last_pressed_px[1]) < 15.0:
                    cv2.putText(view, 'Move button >15px for next press (q=quit)',
                                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 2)
                    stable_pts.clear()
                else:
                    stable_pts.append([u, v])
                    if len(stable_pts) > 6:
                        stable_pts.pop(0)
                    cv2.putText(view, 'Stabilizing {}/6 ...'.format(len(stable_pts)),
                                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
            else:
                stable_pts.clear()
                last_pressed_px = None
                cv2.putText(view, 'Waiting for {} button inside ROI...'.format(color_name),
                            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 200, 255), 2)

            cv2.imshow(win, view)
            if (cv2.waitKey(30) & 0xFF) in (ord('q'), 27):
                break

            # 连续 6 帧抖动 < 4px 确认手已撤离且目标静止
            if len(stable_pts) == 6:
                arr = np.array(stable_pts, dtype=float)
                if np.linalg.norm(arr.max(axis=0) - arr.min(axis=0)) < 4.0:
                    px = arr.mean(axis=0).tolist()
                    tx, ty = pixel_to_xy(sim, px)
                    above = [tx, ty, round(press_z + lift_mm, 2)] + ref_rpy
                    press = [tx, ty, press_z] + ref_rpy
                    count += 1
                    print('\n[第 {} 次] 识别到 {} 按钮：像素=({:.1f}, {:.1f}) -> 目标 XY=({:.1f}, {:.1f})'.format(
                        count, color_name, px[0], px[1], tx, ty))

                    print('  1. 移动到按钮正上方 (+{:.0f}mm)...'.format(lift_mm))
                    mc.set_color(0, 160, 255)
                    mc.send_coords(above, 15, 1)
                    wait_until_stopped(mc)

                    if hover_only:
                        print('  2. [上方验证模式] 停留 2 秒供肉眼检查对准...')
                        mc.set_color(255, 200, 0)
                        time.sleep(2.0)
                    else:
                        print('  2. 低速竖直下压按钮...')
                        mc.send_coords(press, 10, 1)
                        wait_until_stopped(mc)
                        mc.set_color(0, 255, 0)
                        print('  3. 已按下！绿灯保持 0.5 秒')
                        time.sleep(0.5)
                        print('  4. 竖直抬起离开按钮...')
                        mc.set_color(0, 160, 255)
                        mc.send_coords(above, 15, 1)
                        wait_until_stopped(mc)

                    print('  5. 返回观察位...')
                    mc.send_angles(observe['angles'], 18)
                    wait_until_stopped(mc)
                    mc.set_color(0, 255, 0)

                    last_pressed_px = px
                    stable_pts.clear()
                    if once:
                        print('单次按压完成（--once）。')
                        break
                    print('你可以挪动按钮到新位置继续测试，或按 q 退出。')
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teach', action='store_true', help='执行 2 点视觉快捷标定')
    parser.add_argument('--hover', action='store_true', help='仅移动到按钮正上方 +30mm 停留 2 秒验收对准')
    parser.add_argument('--color', default='red', choices=['red', 'green', 'blue', 'yellow'],
                        help='要识别按压的按钮颜色（默认 red）')
    parser.add_argument('--once', action='store_true', help='只按压 1 次后退出')
    args = parser.parse_args()

    if not HSV_FILE.exists():
        raise ValueError('未找到 {}，请先运行 DISPLAY=:0 python3 05_hsv_4color_picker.py 取色'.format(HSV_FILE.name))
    hsv_data = json.loads(HSV_FILE.read_text(encoding='utf-8'))
    if args.color not in hsv_data.get('colors', {}):
        raise ValueError('HSV 配置中缺少 {} 颜色，请先运行 05_hsv_4color_picker.py --color {}'.format(
            args.color, args.color))

    cap = open_camera()
    mc = MyCobot280(PORT, BAUD)
    try:
        if args.teach:
            do_teach(mc, cap, hsv_data, args.color)
        else:
            if not CALIB_FILE.exists():
                raise ValueError('尚未标定，请先运行 DISPLAY=:0 python3 06_vision_button_press.py --teach --color {}'.format(args.color))
            calib = json.loads(CALIB_FILE.read_text(encoding='utf-8'))
            do_run(mc, cap, hsv_data, calib, args.color, hover_only=args.hover, once=args.once)
    except KeyboardInterrupt:
        mc.stop()
        print('\n用户中断，已停止机械臂。')
        sys.exit(130)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        mc.close()


if __name__ == '__main__':
    main()
