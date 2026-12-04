#!/usr/bin/env python3
# Day 2 - 实操 07：AprilTag 视角配准 + 四色仓库示教 + 5 点平面标定（红块 → 四色四仓统一配置）。
#
# 特点：
#   1. 直接复用 05_hsv_4color_picker.py 保存的 ROI 与红/绿/蓝/黄 HSV 阈值；
#   2. 可先用 --colors red 跑通阶段二（红块自由移动入红仓）；
#   3. 扩展四色四仓时，只需加 --add-bins green blue yellow 补录 3 个仓库放置位，
#      无需重新采 5 点标定（四色小方块等高 30mm，共用同一份单应性矩阵！）。
#
# 用法：
#   DISPLAY=:0 python3 07_sort_4colors_setup.py --colors red                  # 先只配红块 + 5点标定
#   DISPLAY=:0 python3 07_sort_4colors_setup.py --add-bins green blue yellow  # 补录绿/蓝/黄仓库位（复用5点模型）
#   DISPLAY=:0 python3 07_sort_4colors_setup.py                               # 一次配齐四色 + 5点标定
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块
import pathlib  # 导入路径模块
import select  # 导入 select 模块
import sys  # 导入系统模块
import termios  # 导入终端控制模块
import time  # 导入时间模块

import cv2  # 导入 OpenCV 库
import numpy as np  # 导入 NumPy 库
from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

DIR = pathlib.Path(__file__).resolve().parent  # 当前脚本目录
ROOT = DIR.parent  # 项目根目录
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 将根目录加入模块搜索路径，复用 stage2_red_common

from stage2_red_common import (  # noqa: E402
    DEFAULT_TAG_DICT,   # 默认 AprilTag 字典名 (DICT_APRILTAG_36h11)
    detect_red_cubes,   # ROI 内色块轮廓检测函数
    detect_tags,        # AprilTag 检测函数
    fit_planar_model,   # 5 点平面单应性矩阵拟合函数
    register_pixel,     # 双标签 8 角点视角配准函数
)

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
CAM_CANDIDATES = [
    '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0',
    0,
]
HSV_FILE = DIR / 'day2_hsv_colors.json'    # 05 脚本生成的 HSV 配置文件
SETUP_FILE = DIR / 'day2_sort_setup.json'  # 分拣配置与仓库示教文件
MODEL_FILE = DIR / 'day2_sort_model.json'  # 5 点单应性标定模型文件

COLOR_ORDER = ['red', 'green', 'blue', 'yellow']
COLOR_CN = {'red': '红色', 'green': '绿色', 'blue': '蓝色', 'yellow': '黄色'}
# “骰子 5 点”标定位置说明（1 中心 + 4 角）
CALIB_POINTS = [
    ('P1', '中心（取料区正中间）'),
    ('P2', '左上角（红盒下方，不要挡住 AprilTag）'),
    ('P3', '右上角（标签内侧，不要挡码）'),
    ('P4', '右下角（底座左侧，机械臂好够到）'),
    ('P5', '左下角（标签右侧，不要挡码）'),
]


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
    raise RuntimeError('无法读到有效机械臂姿态')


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


def capture_reference_tags(cap, n_frames=12):
    print('正在观察位采集 2 个基准 AprilTag（{}）...'.format(DEFAULT_TAG_DICT), flush=True)
    ref_ids = None
    stacks = []
    for _ in range(60):
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        found = detect_tags(frame)
        if len(found) == 2:
            ids = sorted(found.keys())
            if ref_ids is None:
                ref_ids = ids
            if ids == ref_ids:
                stacks.append(np.vstack([found[tid] for tid in ref_ids]))
                if len(stacks) >= n_frames:
                    return ref_ids, np.mean(stacks, axis=0).tolist()
        time.sleep(0.05)
    raise RuntimeError('未能稳定检测到恰好 2 个基准 AprilTag（ID 3、4），请确认标签无遮挡且在画面内')


def step_observe_and_tags(mc, cap, setup):
    win = 'Observe & AprilTags Preview (Enter=keep, m=re-drag, q=quit)'
    print('\n=== 1/4 确认观察位与 2 个基准 AprilTag ===')
    print('已打开预览：确认 2 个蓝框 AprilTag 和中央取料区都在视野内。')
    print('  按 Enter = 直接沿用当前位置；按 m = 松电手动重摆；按 q = 退出。')
    flush_stdin()
    mode = None
    try:
        while mode is None:
            ok, frame = cap.read()
            if ok and frame is not None:
                view = frame.copy()
                found = detect_tags(frame)
                for tid, corners in found.items():
                    pts = corners.astype(np.int32)
                    cv2.polylines(view, [pts], True, (255, 90, 0), 2)
                    c = pts.mean(axis=0).astype(int)
                    cv2.putText(view, 'ID {}'.format(tid), (int(c[0]) - 18, int(c[1]) + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 90, 0), 2)
                cv2.putText(view, 'Tags={} | Enter=keep m=drag q=quit'.format(sorted(found.keys())),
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
        input('摆好观察位并扶稳后按 Enter 锁定...\n')
        observe = read_stable_pose(mc)
        countdown(3, '请继续扶稳，即将锁定观察位')
        mc.focus_all_servos()
        time.sleep(0.6)
    else:
        observe = read_stable_pose(mc)

    ref_ids, ref_corners = capture_reference_tags(cap)
    setup['observe'] = observe
    setup['tag_ids'] = ref_ids
    setup['tag_ref_corners'] = ref_corners
    print('观察位与基准标签已记录！基准 ID = {}'.format(ref_ids))


def step_teach_bins(mc, setup, colors):
    print('\n=== 示教仓库放置位（{}） ==='.format(' / '.join(COLOR_CN[c] for c in colors)))
    places = setup.setdefault('places', {})
    observe = setup['observe']

    flush_stdin()
    input('请扶稳机械臂，按 Enter 开始 3 秒松电倒计时...\n')
    countdown(3, '即将松电，请持续扶稳前臂与末端')
    mc.release_all_servos(1)
    mc.set_color(255, 180, 0)

    for cname in colors:
        flush_stdin()
        input('请拖动吸嘴到【{}仓库】正上方（留出带 30mm 方块越过盒沿的高度），扶稳后按 Enter 记录...\n'.format(
            COLOR_CN[cname]))
        pose = read_stable_pose(mc)
        places[cname] = pose
        print('  {}仓库放置位已记录：coords = {}'.format(COLOR_CN[cname], pose['coords']))

    countdown(3, '请继续扶稳机械臂，即将锁定当前位置')
    mc.focus_all_servos()
    time.sleep(0.6)
    countdown(3, '舵机已锁定！确认能自行稳住后移开双手，即将回观察位')
    mc.set_color(0, 160, 255)
    mc.send_angles(observe['angles'], 15)
    wait_until_stopped(mc)
    print('已回到观察位。')


def step_5point_calib(mc, cap, setup, calib_color):
    print('\n=== 5 点平面单应性标定（用 {} 小方块采 P1~P5） ==='.format(COLOR_CN[calib_color]))
    observe = setup['observe']
    roi = setup['roi']
    ranges = setup['colors'][calib_color]
    tag_ids = setup['tag_ids']
    ref_corners = setup['tag_ref_corners']
    points = setup.setdefault('points', {})

    for pname, desc in CALIB_POINTS:
        print('\n--- 采集 {}/5：{} ---'.format(pname, desc))
        win = 'Calib {} ({}) - Enter=capture, q=quit'.format(pname, calib_color)
        print('把{}小方块摆到 {}，手移出画面，看到绿框稳定框住方块且 2 个蓝框标签都在后按 Enter。'.format(
            COLOR_CN[calib_color], desc))
        flush_stdin()
        px_reg = None
        try:
            while px_reg is None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                cur_corners, found = detect_tags(frame, required_ids=tag_ids)
                cubes = detect_red_cubes(frame, roi, ranges, area_bounds=(300, 12000))
                usable = [c for c in cubes if c['usable']]

                view = frame.copy()
                rx, ry, rw, rh = roi
                cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2)
                for _tid, c_pts in found.items():
                    cv2.polylines(view, [c_pts.astype(np.int32)], True, (255, 90, 0), 2)
                if usable:
                    box = cv2.boxPoints(usable[0]['box']).astype(np.int32)
                    cv2.polylines(view, [box], True, (0, 220, 0), 2)

                ready = (cur_corners is not None and len(usable) >= 1)
                msg = '{} READY -> Press Enter'.format(pname) if ready else '{} Waiting tags & cube...'.format(pname)
                cv2.putText(view, msg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 120) if ready else (0, 180, 255), 2)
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
                    if not ready:
                        print('  当前未同时检测到 2 个标签和方块，请调整后再按 Enter。')
                        continue
                    # 用双标签 8 角点把当前像素配准回标准参考视角
                    px_reg, reproj_err, shift = register_pixel(cur_corners, ref_corners, usable[0]['pixel'])
                    print('  {} 像素已记录：配准后=({:.2f}, {:.2f})，残差={:.2f}px，视角补偿={:.1f}px'.format(
                        pname, px_reg[0], px_reg[1], reproj_err, shift))
        finally:
            cv2.destroyWindow(win)

        flush_stdin()
        input('{} 像素已记好。请保持方块绝对不动，扶稳机械臂后按 Enter 开始松电...\n'.format(pname))
        countdown(3, '即将松电，请持续扶稳前臂与末端')
        mc.release_all_servos(1)
        mc.set_color(255, 180, 0)

        flush_stdin()
        input('{}：轻扶机械臂让吸嘴中心竖直轻贴方块顶面中心，扶稳后按 Enter 记录...\n'.format(pname))
        pose = read_stable_pose(mc)
        points[pname] = {'px_reg': px_reg, 'pose': pose}
        print('  {} 吸附坐标已保存：coords = {}'.format(pname, pose['coords']))

        # 每采完一点立刻写盘保存，防止意外断电丢失进度
        SETUP_FILE.write_text(json.dumps(setup, indent=2, ensure_ascii=False), encoding='utf-8')

        countdown(3, '请继续扶稳，即将锁定当前位置')
        mc.focus_all_servos()
        time.sleep(0.6)
        countdown(3, '舵机已锁定！移开双手，即将回观察位')
        mc.set_color(0, 160, 255)
        mc.send_angles(observe['angles'], 15)
        wait_until_stopped(mc)
        print('已回到观察位。')

    existing_offset = None
    if MODEL_FILE.exists():
        existing_offset = json.loads(MODEL_FILE.read_text(encoding='utf-8')).get('offset_mm')
    model = fit_planar_model(setup, existing_offset=existing_offset)  # 拟合 3x3 单应性矩阵
    MODEL_FILE.write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\n=== 5 点平面单应性标定完成！ ===')
    for item in model['errors']:
        print('  {}：实测={}  预测={}  误差={:.2f} mm'.format(
            item['name'], item['actual_xy'], item['pred_xy'], item['error_mm']))
    print('平均误差 = {:.2f} mm，最大误差 = {:.2f} mm，吸附高度 Z = {:.2f} mm（极差 {:.2f} mm）'.format(
        model['mean_error_mm'], model['max_error_mm'], model['grasp_z_mm'], model['z_range_mm']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--colors', nargs='+', choices=COLOR_ORDER, default=COLOR_ORDER,
                        help='要配置的颜色列表（例：--colors red 或默认四色）')
    parser.add_argument('--add-bins', nargs='+', choices=COLOR_ORDER,
                        help='只补录指定颜色的仓库放置位，复用已有观察位和 5 点标定模型')
    args = parser.parse_args()

    if not HSV_FILE.exists():
        raise ValueError('未找到 {}，请先运行 DISPLAY=:0 python3 05_hsv_4color_picker.py 完成取色'.format(HSV_FILE.name))
    hsv_data = json.loads(HSV_FILE.read_text(encoding='utf-8'))

    setup = json.loads(SETUP_FILE.read_text(encoding='utf-8')) if SETUP_FILE.exists() else {}
    # 始终同步最新的 ROI 和 HSV 四色配置
    setup['roi'] = hsv_data['roi']
    setup['colors'] = hsv_data['colors']

    needed = args.add_bins if args.add_bins else args.colors
    missing = [c for c in needed if c not in setup['colors']]
    if missing:
        raise ValueError('day2_hsv_colors.json 缺少以下颜色阈值：{}，请先用 05_hsv_4color_picker.py 取色'.format(missing))

    mc = MyCobot280(PORT, BAUD)
    cap = None
    try:
        if args.add_bins:
            if 'observe' not in setup or not MODEL_FILE.exists():
                raise ValueError('请先完成观察位与 5 点标定（例如 --colors red），再使用 --add-bins 补录仓库位')
            step_teach_bins(mc, setup, args.add_bins)
            SETUP_FILE.write_text(json.dumps(setup, indent=2, ensure_ascii=False), encoding='utf-8')
            print('\n已补录仓库位：{}！直接复用原有 5 点标定模型，可立即运行：'.format(args.add_bins))
            print('  DISPLAY=:0 python3 08_sort_4colors_run.py')
            return

        cap = open_camera()
        step_observe_and_tags(mc, cap, setup)
        SETUP_FILE.write_text(json.dumps(setup, indent=2, ensure_ascii=False), encoding='utf-8')

        step_teach_bins(mc, setup, args.colors)
        SETUP_FILE.write_text(json.dumps(setup, indent=2, ensure_ascii=False), encoding='utf-8')

        calib_color = 'red' if 'red' in args.colors else args.colors[0]
        step_5point_calib(mc, cap, setup, calib_color)
        SETUP_FILE.write_text(json.dumps(setup, indent=2, ensure_ascii=False), encoding='utf-8')

        print('\n全部配置完成！下一步先跑上方试走验证对准：')
        print('  DISPLAY=:0 python3 08_sort_4colors_run.py --hover --colors {}'.format(' '.join(args.colors)))
    except KeyboardInterrupt:
        mc.stop()
        print('\n用户中断。')
        sys.exit(130)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        mc.close()


if __name__ == '__main__':
    main()
