#!/usr/bin/env python3
# Day 2 - 实操 05：OpenCV 取料区 ROI 框选 + 滑块调参 HSV 四色（红/绿/蓝/黄）与实时检测。
#
# 特点：完全通过拖动 6 根滑块调色，画面底部带可鼠标点击的【保存】/【跳过】按钮（无需外接键盘也能全程鼠标操作），
#       同时兼容窗口按键与终端输入 s/q + Enter。
#
# 用法（需要 VNC / 桌面环境，建议先让机械臂停在观察位）：
#   DISPLAY=:0 python3 05_hsv_4color_picker.py              # 完整向导：框选 ROI -> 依次滑动调红/绿/蓝/黄 4 色
#   DISPLAY=:0 python3 05_hsv_4color_picker.py --color red  # 只重新调某个颜色（red/green/blue/yellow）
#   DISPLAY=:0 python3 05_hsv_4color_picker.py --test       # 实时同时检测画面中 4 种颜色的小方块
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块，用于保存/读取 ROI 与四色 HSV 阈值
import pathlib  # 导入路径模块
import select  # 导入 select 模块，支持在远程终端输入 s/q + Enter
import sys  # 导入系统模块

import cv2  # 导入 OpenCV 计算机视觉库
import numpy as np  # 导入 NumPy 数值计算库

# 优先使用按硬件 ID 固定的摄像头设备路径，防止多设备编号漂移
CAM_CANDIDATES = [
    '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0',
    0,
]
DATA_FILE = pathlib.Path(__file__).resolve().parent / 'day2_hsv_colors.json'  # 颜色阈值配置文件
COLOR_ORDER = ['red', 'green', 'blue', 'yellow']  # 四色取色顺序
COLOR_CN = {'red': '红色', 'green': '绿色', 'blue': '蓝色', 'yellow': '黄色'}  # 中文名称映射
COLOR_BGR = {  # 画框标注用的 BGR 颜色
    'red': (0, 0, 255),
    'green': (0, 200, 0),
    'blue': (255, 100, 0),
    'yellow': (0, 210, 255),
}
# 初始默认滑块位置：[H_min, S_min, V_min, H_max, S_max, V_max]；红色支持 H_min > H_max 跨 0/179
DEFAULT_SLIDERS = {
    'red': [168, 120, 80, 12, 255, 255],
    'green': [38, 70, 60, 90, 255, 255],
    'blue': [95, 90, 60, 132, 255, 255],
    'yellow': [15, 100, 90, 36, 255, 255],
}


def open_camera():
    # 打开 USB 摄像头并锁定 640x480 分辨率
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


def sliders_to_ranges(h_min, s_min, v_min, h_max, s_max, v_max):
    # 把滑块值转为 OpenCV HSV 区间列表；若 h_min > h_max（红色跨 0/179）自动拆成两段合并
    if h_min <= h_max:
        return [[[h_min, s_min, v_min], [h_max, s_max, v_max]]]
    return [
        [[0, s_min, v_min], [h_max, s_max, v_max]],
        [[h_min, s_min, v_min], [179, s_max, v_max]],
    ]


def ranges_to_sliders(ranges):
    # 将已保存的 HSV 区间列表还原为 6 个滑块的初始值
    if len(ranges) == 1:
        lo, hi = ranges[0]
        return [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
    lo0, hi0 = ranges[0]
    lo1, _hi1 = ranges[1]
    return [lo1[0], lo0[1], lo0[2], hi0[0], hi0[1], hi0[2]]


def build_mask(hsv_img, ranges):
    # 根据 HSV 区间生成二值掩膜，并用形态学开闭运算去噪、填洞
    mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        part = cv2.inRange(hsv_img, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        mask = cv2.bitwise_or(mask, part)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # 开运算：消除零星小白噪点
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 闭运算：填补方块内部反光黑洞
    return mask


def read_terminal_cmd():
    # 非阻塞读取远程终端输入的单字母命令（如 s/q/回车），方便无本地键盘时操作
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line:
            return 'q'
        return line.strip().lower()
    return None


def draw_button_bar(img, buttons):
    # 在画面底部拼接一条可点击的按钮栏，buttons 为 [(label, (x1,x2), bgr_color), ...]
    bar_h = 52
    h, w = img.shape[:2]
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:h, :] = img
    canvas[h:, :] = (38, 38, 38)  # 深灰底栏
    rects = {}
    for label, (x1, x2), color in buttons:
        y1, y2 = h + 8, h + bar_h - 8
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (230, 230, 230), 1)
        cv2.putText(canvas, label, (x1 + 16, y2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        rects[label] = (x1, y1, x2, y2)
    return canvas, rects


def hit_button(rects, mx, my):
    # 判断鼠标点击 (mx, my) 是否落入某个按钮区域
    for label, (x1, y1, x2, y2) in rects.items():
        if x1 <= mx <= x2 and y1 <= my <= y2:
            return label
    return None


def select_roi(cap):
    # 实时画面鼠标拖拽框选 ROI，底部带可点击的【Confirm ROI】和【Cancel】按钮（免键盘）
    scale = 1.35  # 640x480 -> 864x648
    win = 'Select Pickup ROI (Drag box -> Click Confirm ROI)'
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {'dragging': False, 'p0': None, 'p1': None, 'action': None, 'rects': {}}

    def on_mouse(event, mx, my, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked = hit_button(state['rects'], mx, my)
            if clicked:
                state['action'] = clicked
                return
            state['dragging'] = True
            state['p0'] = (mx, my)
            state['p1'] = (mx, my)
        elif event == cv2.EVENT_MOUSEMOVE and state['dragging']:
            state['p1'] = (mx, my)
        elif event == cv2.EVENT_LBUTTONUP and state['dragging']:
            state['dragging'] = False
            state['p1'] = (mx, my)

    cv2.setMouseCallback(win, on_mouse)
    print('\n=== 框选取料区 ROI（全程鼠标即可操作） ===')
    print('请用鼠标左键拖出中央白色取料区（避开四周仓库盒），然后点击底部绿色 [Confirm ROI] 按钮（或按 Enter）。')
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h_img, w_img = frame.shape[:2]
            dw, dh = int(w_img * scale), int(h_img * scale)
            disp = cv2.resize(frame, (dw, dh))
            cv2.putText(disp, 'Drag Pickup ROI (exclude bins), then click [Confirm ROI]',
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 120), 2)
            if state['p0'] and state['p1']:
                # 限制框选在视频画面内，避免画到底部按钮栏
                p0 = (min(dw - 1, max(0, state['p0'][0])), min(dh - 1, max(0, state['p0'][1])))
                p1 = (min(dw - 1, max(0, state['p1'][0])), min(dh - 1, max(0, state['p1'][1])))
                cv2.rectangle(disp, p0, p1, (0, 255, 0), 2)

            canvas, rects = draw_button_bar(disp, [
                ('Confirm ROI', (20, 210), (40, 155, 40)),
                ('Cancel', (230, 350), (60, 60, 160)),
            ])
            state['rects'] = rects
            cv2.imshow(win, canvas)

            key = cv2.waitKey(30) & 0xFF
            tcmd = read_terminal_cmd()
            confirm = (state['action'] == 'Confirm ROI') or (key in (13, 10, 32)) or (tcmd == '')
            cancel = (state['action'] == 'Cancel') or (key in (ord('q'), 27)) or (tcmd == 'q')
            state['action'] = None

            if cancel:
                raise RuntimeError('已取消 ROI 框选')
            if confirm:
                if not (state['p0'] and state['p1']):
                    print('  请先用鼠标左键拖拽一个矩形区域，再点击 [Confirm ROI]！')
                    continue
                x1, y1 = min(dw - 1, max(0, state['p0'][0])), min(dh - 1, max(0, state['p0'][1]))
                x2, y2 = min(dw - 1, max(0, state['p1'][0])), min(dh - 1, max(0, state['p1'][1]))
                x = max(0, min(w_img - 1, int(round(min(x1, x2) / scale))))
                y = max(0, min(h_img - 1, int(round(min(y1, y2) / scale))))
                w = min(w_img - x, int(round(abs(x2 - x1) / scale)))
                h = min(h_img - y, int(round(abs(y2 - y1) / scale)))
                if w < 30 or h < 30:
                    print('  框选区域太小，请重新拖拽更大一点的取料区！')
                    continue
                print('已确认取料区 ROI：[{}, {}, {}, {}]'.format(x, y, w, h))
                return [x, y, w, h]
    finally:
        cv2.destroyWindow(win)
        cv2.waitKey(1)


def pick_one_color(cap, roi, color_name, init_sliders):
    # 沿用经典的 3 窗口滑动调参风格（camera 画面 + mask 掩膜 + controls 独立滑块窗）
    # 直接通过滑动 6 根滑块调节色值，无需按 a 采样；画面底部提供鼠标按钮【Save】与【Skip】
    scale = 1.25  # 640x480 -> 800x600
    win_cam = 'camera [{}] (Slide controls -> Click Save)'.format(color_name.upper())
    win_mask = 'mask [{}] (ROI only)'.format(color_name.upper())
    win_ctrl = 'controls [{}]'.format(color_name.upper())

    cv2.namedWindow(win_cam, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(win_mask, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(win_ctrl, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_ctrl, 420, 260)  # 独立滑块面板，清爽不挡画面

    names = ['H_lo', 'S_lo', 'V_lo', 'H_hi', 'S_hi', 'V_hi']
    maxes = [179, 255, 255, 179, 255, 255]
    for name, val, mx in zip(names, init_sliders, maxes):
        cv2.createTrackbar(name, win_ctrl, int(val), mx, lambda _x: None)

    state = {'action': None, 'rects': {}, 'clicked_hsv': None}
    latest_hsv = {'img': None}

    def on_mouse(event, mx, my, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        clicked = hit_button(state['rects'], mx, my)
        if clicked:
            state['action'] = clicked
            return
        # 点击画面任意处仍可顺便在左上角显示该点 HSV 数值作为滑动参考
        if latest_hsv['img'] is not None:
            ox = int(round(mx / scale))
            oy = int(round(my / scale))
            h_img, w_img = latest_hsv['img'].shape[:2]
            if 0 <= ox < w_img and 0 <= oy < h_img:
                patch = latest_hsv['img'][max(0, oy - 3):oy + 4, max(0, ox - 3):ox + 4]
                state['clicked_hsv'] = tuple(np.median(patch.reshape(-1, 3), axis=0).astype(int).tolist())

    cv2.setMouseCallback(win_cam, on_mouse)
    print('\n=== 滑动调节 {}（{}）HSV 阈值 ==='.format(COLOR_CN[color_name], color_name))
    print('请把{}小方块放到取料区绿框内：'.format(COLOR_CN[color_name]))
    print('  1) 拖动 controls 窗口的 6 根滑块（H_lo/S_lo/V_lo/H_hi/S_hi/V_hi）')
    print('  2) 观察 mask 窗口中方块变纯白饱满、背景纯黑（可把方块移到四角检查）')
    print('  3) 点击画面底部绿色 [Save] 按钮保存（或终端输入 s 回车；点 [Skip] 跳过）')

    rx, ry, rw, rh = roi
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            full_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            latest_hsv['img'] = full_hsv

            vals = [cv2.getTrackbarPos(n, win_ctrl) for n in names]
            ranges = sliders_to_ranges(*vals)

            # 只在 ROI 区域内做掩膜与半透明黄色高亮叠加（同旧版 hsv_picker 视觉风格）
            roi_hsv = full_hsv[ry:ry + rh, rx:rx + rw]
            mask = build_mask(roi_hsv, ranges)

            view = frame.copy()
            roi_view = view[ry:ry + rh, rx:rx + rw]
            overlay = roi_view.copy()
            overlay[mask > 0] = (0, 255, 255)  # 命中的区域高亮成半透明黄色
            view[ry:ry + rh, rx:rx + rw] = cv2.addWeighted(roi_view, 0.55, overlay, 0.45, 0)
            cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (0, 220, 0), 2)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_area = 0.0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 200:
                    continue
                best_area = max(best_area, area)
                bx, by, bw, bh = cv2.boundingRect(cnt)
                cv2.rectangle(view, (rx + bx, ry + by), (rx + bx + bw, ry + by + bh), COLOR_BGR[color_name], 2)

            cv2.putText(
                view, '{} | H:[{},{}] S:[{},{}] V:[{},{}] | Area={:.0f}'.format(
                    color_name.upper(), vals[0], vals[3], vals[1], vals[4], vals[2], vals[5], best_area),
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BGR[color_name], 2,
            )
            if state['clicked_hsv'] is not None:
                cv2.putText(view, 'Clicked HSV: {}'.format(state['clicked_hsv']),
                            (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)

            disp_cam = cv2.resize(view, (int(view.shape[1] * scale), int(view.shape[0] * scale)))
            canvas, rects = draw_button_bar(disp_cam, [
                ('Save {}'.format(color_name.upper()), (20, 210), (40, 155, 40)),
                ('Skip', (230, 340), (70, 70, 150)),
            ])
            state['rects'] = rects
            disp_mask = cv2.resize(mask, (int(mask.shape[1] * 1.4), int(mask.shape[0] * 1.4)))

            cv2.imshow(win_cam, canvas)
            cv2.imshow(win_mask, disp_mask)

            key = cv2.waitKey(30) & 0xFF
            tcmd = read_terminal_cmd()
            do_save = (state['action'] == 'Save {}'.format(color_name.upper())) or (key == ord('s')) or (tcmd == 's')
            do_skip = (state['action'] == 'Skip') or (key in (ord('q'), 27)) or (tcmd == 'q')
            state['action'] = None

            if do_save:
                print('  已保存 {} HSV 范围：{}'.format(COLOR_CN[color_name], ranges))
                return ranges, best_area
            if do_skip:
                print('  跳过 {}。'.format(COLOR_CN[color_name]))
                return None, 0.0
    finally:
        cv2.destroyWindow(win_cam)
        cv2.destroyWindow(win_mask)
        cv2.destroyWindow(win_ctrl)
        cv2.waitKey(1)


def run_test(cap, data):
    # 实时同时检测取料区 ROI 内的红/绿/蓝/黄四色方块并标注像素坐标
    roi = data['roi']
    colors = data['colors']
    rx, ry, rw, rh = roi
    scale = 1.35
    win = 'Day2 4-Color Live Detection (Click Quit or press q)'
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {'quit': False, 'rects': {}}

    def on_mouse(event, mx, my, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and hit_button(state['rects'], mx, my) == 'Quit':
            state['quit'] = True

    cv2.setMouseCallback(win, on_mouse)
    print('\n=== 实时四色识别测试（点击底部 [Quit] 或按 q 退出） ===')
    print('请把红/绿/蓝/黄小方块任意放进绿色取料框，观察颜色标签与中心像素坐标 (u, v)。')
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            view = frame.copy()
            cv2.rectangle(view, (rx, ry), (rx + rw, ry + rh), (0, 220, 0), 2)
            roi_hsv = cv2.cvtColor(frame[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2HSV)

            summary = []
            for cname, ranges in colors.items():
                mask = build_mask(roi_hsv, ranges)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < 400 or area > 15000:
                        continue
                    (cx, cy), (w, h), _ = cv2.minAreaRect(cnt)
                    if min(w, h) < 8 or max(w, h) / min(w, h) > 1.8:
                        continue
                    u, v = rx + cx, ry + cy
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    bgr = COLOR_BGR.get(cname, (255, 255, 255))
                    cv2.rectangle(view, (rx + bx, ry + by), (rx + bx + bw, ry + by + bh), bgr, 2)
                    cv2.circle(view, (int(u), int(v)), 4, bgr, -1)
                    cv2.putText(view, '{} ({:.0f},{:.0f})'.format(cname.upper(), u, v),
                                (rx + bx, max(18, ry + by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 2)
                    summary.append(cname)

            cv2.putText(view, 'Detected: {}'.format(summary),
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2)
            disp = cv2.resize(view, (int(view.shape[1] * scale), int(view.shape[0] * scale)))
            canvas, rects = draw_button_bar(disp, [('Quit', (20, 140), (60, 60, 160))])
            state['rects'] = rects
            cv2.imshow(win, canvas)

            key = cv2.waitKey(30) & 0xFF
            tcmd = read_terminal_cmd()
            if state['quit'] or key in (ord('q'), 27) or tcmd == 'q':
                break
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--color', choices=COLOR_ORDER, help='只重新调节某 1 个颜色')
    parser.add_argument('--reselect-roi', action='store_true', help='重新框选取料区 ROI')
    parser.add_argument('--test', action='store_true', help='实时测试已保存的四色识别效果')
    args = parser.parse_args()

    data = json.loads(DATA_FILE.read_text(encoding='utf-8')) if DATA_FILE.exists() else {'colors': {}}
    cap = open_camera()
    try:
        if args.test:
            if 'roi' not in data or not data.get('colors'):
                raise ValueError('请先运行 python3 05_hsv_4color_picker.py 完成取色')
            run_test(cap, data)
            return

        if 'roi' not in data or args.reselect_roi:
            data['roi'] = select_roi(cap)

        target_colors = [args.color] if args.color else COLOR_ORDER
        for cname in target_colors:
            init = (
                ranges_to_sliders(data['colors'][cname])
                if cname in data['colors']
                else DEFAULT_SLIDERS[cname]
            )
            ranges, area = pick_one_color(cap, data['roi'], cname, init)
            if ranges is not None:
                data['colors'][cname] = ranges
                if area > 200:
                    data.setdefault('sample_areas', {})[cname] = round(area, 1)

        DATA_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        print('\nHSV 四色配置已保存到：{}'.format(DATA_FILE))
        print('下一步可运行实时四色识别测试或视觉按压按钮：')
        print('  DISPLAY=:0 python3 05_hsv_4color_picker.py --test')
        print('  DISPLAY=:0 python3 06_vision_button_press.py --teach --color red')
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == '__main__':
    main()
