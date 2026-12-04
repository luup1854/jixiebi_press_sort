#!/usr/bin/env python3
# Day 2 - 实操 08：自由移动视觉吸泵分拣入库（支持单红块 -> 四色四仓库全自动分拣）。
#
# 流程：
#   观察位拍照 -> 2 个 AprilTag 视角配准 -> ROI 内识别红/绿/蓝/黄方块 -> 5 点单应性矩阵换算 XY
#   -> 正上方(+30mm) -> 下降吸附(BCM20) -> 竖直抬起 -> 回观察位 -> 放入对应颜色仓库(BCM21泄气) -> 回观察位继续分拣。
#
# 用法：
#   DISPLAY=:0 python3 08_sort_4colors_run.py --preview                 # 仅预览识别与预测坐标，不动机械臂
#   DISPLAY=:0 python3 08_sort_4colors_run.py --hover --colors red      # 红块上方(+30mm)试走验收对准
#   DISPLAY=:0 python3 08_sort_4colors_run.py --colors red              # 阶段二：红块自由移动入红仓
#   DISPLAY=:0 python3 08_sort_4colors_run.py                           # 阶段三：红/绿/蓝/黄四色四仓全自动连续分拣
#   python3 08_sort_4colors_run.py --set-offset 4 0 0                   # 设置全局 XY/Z 偏置微调(mm)
#   python3 08_sort_4colors_run.py --stop-pump                          # 紧急停泵泄气
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块
import math  # 导入数学模块
import pathlib  # 导入路径模块
import sys  # 导入系统模块
import time  # 导入时间模块

import cv2  # 导入 OpenCV 库
import numpy as np  # 导入 NumPy 库
import RPi.GPIO as GPIO  # 导入树莓派 GPIO 控制库
from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

DIR = pathlib.Path(__file__).resolve().parent  # 当前脚本目录
ROOT = DIR.parent  # 项目根目录
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 将根目录加入搜索路径，复用 stage2_red_common

from stage2_red_common import (  # noqa: E402
    detect_red_cubes,  # ROI 内颜色轮廓检测
    detect_tags,       # AprilTag 标签检测
    predict_contact,   # 5 点单应性矩阵预测吸附坐标
    register_pixel,    # 双标签 8 角点视角配准
    safe_hover_z,      # 浮点安全的 +30mm 抬高计算
)

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
PUMP_PIN = 20   # BCM20：真空吸泵（低电平开启）
VALVE_PIN = 21  # BCM21：泄气阀（低电平泄气）
CAM_CANDIDATES = [
    '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0',
    0,
]
SETUP_FILE = DIR / 'day2_sort_setup.json'  # 观察位、标签与仓库位置配置
MODEL_FILE = DIR / 'day2_sort_model.json'  # 5 点单应性标定模型

COLOR_ORDER = ['red', 'green', 'blue', 'yellow']
COLOR_CN = {'red': '红色', 'green': '绿色', 'blue': '蓝色', 'yellow': '黄色'}
COLOR_BGR = {
    'red': (0, 0, 255),
    'green': (0, 200, 0),
    'blue': (255, 100, 0),
    'yellow': (0, 210, 255),
}


def gpio_init():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(PUMP_PIN, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(VALVE_PIN, GPIO.OUT, initial=GPIO.HIGH)


def pump_on():
    GPIO.output(VALVE_PIN, GPIO.HIGH)
    GPIO.output(PUMP_PIN, GPIO.LOW)
    time.sleep(0.5)


def pump_off(vent_sec=0.6):
    GPIO.output(PUMP_PIN, GPIO.HIGH)
    GPIO.output(VALVE_PIN, GPIO.LOW)
    time.sleep(vent_sec)
    GPIO.output(VALVE_PIN, GPIO.HIGH)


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


def wait_until_stopped(mc, timeout=22.0):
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


def detect_all_colors(frame, setup, active_colors):
    roi = setup['roi']
    results = []
    for cname in active_colors:
        ranges = setup['colors'].get(cname)
        if not ranges:
            continue
        items = detect_red_cubes(frame, roi, ranges, area_bounds=(300, 12000))
        for item in items:
            if item['usable']:  # 仅保留面积、长宽比、填充率均合格的方块
                item['color'] = cname
                results.append(item)
    results.sort(key=lambda x: x['area'], reverse=True)
    return results


def draw_frame(frame, setup, model, found_tags, candidates, status=''):
    view = frame.copy()
    rx, ry, rw, rh = setup['roi']
    cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2)
    if model.get('pixel_hull'):
        hull = np.asarray(model['pixel_hull'], dtype=np.int32)
        cv2.polylines(view, [hull], True, (0, 200, 80), 2, cv2.LINE_AA)
    for tid, pts in (found_tags or {}).items():
        p = pts.astype(np.int32)
        cv2.polylines(view, [p], True, (255, 90, 0), 2)
        c = p.mean(axis=0).astype(int)
        cv2.putText(view, 'ID {}'.format(tid), (int(c[0]) - 18, int(c[1]) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 90, 0), 2)
    for item in candidates:
        cname = item['color']
        bgr = COLOR_BGR.get(cname, (255, 255, 255))
        box = cv2.boxPoints(item['box']).astype(np.int32)
        cv2.polylines(view, [box], True, bgr, 2)
        u, v = item['pixel']
        cv2.circle(view, (int(u), int(v)), 4, bgr, -1)
        cv2.putText(view, '{} A={:.0f}'.format(cname.upper(), item['area']),
                    (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bgr, 2)
    if status:
        cv2.putText(view, status, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(view, status, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1, cv2.LINE_AA)
    return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--colors', nargs='+', choices=COLOR_ORDER,
                        help='只分拣指定颜色（默认启用所有已示教仓库的颜色）')
    parser.add_argument('--preview', action='store_true', help='仅实时预览识别与坐标预测，不移动机械臂')
    parser.add_argument('--hover', action='store_true', help='上方(+30mm)试走验收模式，不启泵')
    parser.add_argument('--once', action='store_true', help='只分拣 1 块后退出')
    parser.add_argument('--lift', type=float, default=30.0, help='上方过渡高度 mm（默认 30）')
    parser.add_argument('--set-offset', nargs=3, type=float, metavar=('DX', 'DY', 'DZ'),
                        help='设置全局偏置微调(mm)后退出，例如 --set-offset 4 0 0')
    parser.add_argument('--stop-pump', action='store_true', help='紧急停泵并泄气')
    args = parser.parse_args()

    gpio_init()
    if args.stop_pump:
        pump_off()
        print('已停泵并泄气。')
        return

    if not SETUP_FILE.exists() or not MODEL_FILE.exists():
        raise ValueError('未找到标定文件，请先运行 DISPLAY=:0 python3 07_sort_4colors_setup.py')

    setup = json.loads(SETUP_FILE.read_text(encoding='utf-8'))
    model = json.loads(MODEL_FILE.read_text(encoding='utf-8'))

    if args.set_offset is not None:
        model['offset_mm'] = [round(v, 2) for v in args.set_offset]  # 保存全局偏置微调
        MODEL_FILE.write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding='utf-8')
        print('已更新全局偏置 offset_mm = {} mm'.format(model['offset_mm']))
        return

    places = setup.get('places', {})
    active_colors = args.colors if args.colors else [c for c in COLOR_ORDER if c in places]
    missing_bins = [c for c in active_colors if c not in places]
    if missing_bins and not args.preview and not args.hover:
        raise ValueError('以下颜色尚未示教仓库放置位：{}，请先运行 07_sort_4colors_setup.py --add-bins {}'.format(
            missing_bins, ' '.join(missing_bins)))

    cap = open_camera()
    mc = None if args.preview else MyCobot280(PORT, BAUD)
    holding = False
    win = 'Day2 4-Color Vision Sort (q=quit)'
    try:
        if mc is not None:
            countdown(2, '请确认周围无障碍并移开双手，即将先回观察位')
            mc.set_color(0, 160, 255)
            mc.send_angles(setup['observe']['angles'], 15)
            wait_until_stopped(mc)

        tag_ids = setup['tag_ids']
        ref_corners = setup['tag_ref_corners']
        stable_buf = []
        last_hover_px = None
        count = 0

        print('启用颜色：{} | 当前 offset_mm = {} | 按 q 退出'.format(
            [COLOR_CN[c] for c in active_colors], model.get('offset_mm', [0, 0, 0])))

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            cur_corners, found_tags = detect_tags(frame, required_ids=tag_ids)
            candidates = detect_all_colors(frame, setup, active_colors)

            status = 'Waiting cube...'
            picked = None
            if cur_corners is None:
                status = 'Missing AprilTags {} (found {})'.format(tag_ids, sorted(found_tags.keys()))
                stable_buf.clear()
            elif candidates:
                top = candidates[0]
                try:
                    # 1) 双标签 8 角点视角配准；2) 5 点单应性矩阵换算坐标 + 凸包边界校验
                    px_reg, _err, shift = register_pixel(cur_corners, ref_corners, top['pixel'])
                    contact, _dist, inside = predict_contact(model, px_reg)
                    if not inside:
                        status = '{} outside 5-pt hull! Move inward'.format(top['color'].upper())
                        stable_buf.clear()
                    elif args.preview:
                        status = '{} XY=({:.1f},{:.1f}) shift={:.1f}px'.format(
                            top['color'].upper(), contact[0], contact[1], shift)
                    elif args.hover and last_hover_px is not None and math.hypot(
                            px_reg[0] - last_hover_px[0], px_reg[1] - last_hover_px[1]) < 15.0:
                        status = 'Move cube >15px for next hover check'
                        stable_buf.clear()
                    else:
                        stable_buf.append((top['color'], px_reg, contact, shift))
                        if len(stable_buf) > 6:
                            stable_buf.pop(0)
                        status = 'Locking {} {}/6...'.format(top['color'].upper(), len(stable_buf))
                        # 连续 6 帧颜色一致且位置抖动 < 4.5px 才执行抓取
                        if len(stable_buf) == 6 and len({x[0] for x in stable_buf}) == 1:
                            pts = np.array([x[1] for x in stable_buf], dtype=float)
                            if np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)) < 4.5:
                                picked = stable_buf[-1]
                                stable_buf.clear()
                except ValueError as err:
                    status = str(err)
                    stable_buf.clear()
            else:
                stable_buf.clear()
                last_hover_px = None

            view = draw_frame(frame, setup, model, found_tags, candidates, status=status)
            cv2.imshow(win, view)
            if (cv2.waitKey(30) & 0xFF) in (ord('q'), 27):
                break

            if picked is not None and mc is not None:
                cname, px_reg, contact, shift = picked
                above = list(contact)
                above[2] = safe_hover_z(contact[2], args.lift)
                count += 1
                print('\n[第 {} 次] 识别到【{}】方块：配准像素=({:.1f}, {:.1f}) 视角补偿={:.1f}px 目标={}'.format(
                    count, COLOR_CN[cname], px_reg[0], px_reg[1], shift, contact))

                print('  1. 到方块正上方 (+{:.0f}mm)...'.format(args.lift))
                mc.set_color(0, 160, 255)
                mc.send_coords(above, 12, 1)
                wait_until_stopped(mc)

                if args.hover:
                    print('  2. [上方验证] 停留 2 秒供肉眼检查对准...')
                    mc.set_color(255, 200, 0)
                    time.sleep(2.0)
                    print('  3. 返回观察位...')
                    mc.send_angles(setup['observe']['angles'], 15)
                    wait_until_stopped(mc)
                    last_hover_px = px_reg
                else:
                    print('  2. 竖直下降贴合方块顶面...')
                    mc.send_coords(contact, 10, 1)
                    wait_until_stopped(mc)

                    print('  3. 开启吸泵吸附...')
                    mc.set_color(255, 160, 0)
                    pump_on()
                    holding = True

                    print('  4. 竖直抬起到正上方...')
                    mc.send_coords(above, 12, 1)
                    wait_until_stopped(mc)

                    print('  5. 带方块经观察位安全中转...')
                    mc.send_angles(setup['observe']['angles'], 15)
                    wait_until_stopped(mc)

                    print('  6. 移动到【{}仓库】正上方并放料...'.format(COLOR_CN[cname]))
                    mc.send_angles(places[cname]['angles'], 15)
                    wait_until_stopped(mc)
                    pump_off(0.6)
                    holding = False
                    mc.set_color(0, 255, 0)

                    print('  7. 放料完成，返回观察位继续扫描...')
                    mc.send_angles(setup['observe']['angles'], 15)
                    wait_until_stopped(mc)

                if args.once:
                    print('单次任务完成（--once）。')
                    break
    except KeyboardInterrupt:
        if mc is not None:
            mc.stop()
        if holding:
            pump_off(0.4)
        print('\n用户中断，已安全停止并停泵泄气。')
        sys.exit(130)
    finally:
        if holding:
            pump_off(0.4)
        cap.release()
        cv2.destroyAllWindows()
        if mc is not None:
            mc.close()


if __name__ == '__main__':
    main()
