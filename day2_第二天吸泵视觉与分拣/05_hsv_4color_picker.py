#!/usr/bin/env python3
# Day 2 - 实操 05：OpenCV 取料区 ROI 框选 + HSV 四色（红/绿/蓝/黄）交互取色与实时检测。
#
# 用法（需要 VNC / 桌面环境，建议先让机械臂停在观察位）：
#   DISPLAY=:0 python3 05_hsv_4color_picker.py              # 完整向导：框选 ROI -> 依次取红/绿/蓝/黄 4 色
#   DISPLAY=:0 python3 05_hsv_4color_picker.py --color red  # 只重新调某个颜色（red/green/blue/yellow）
#   DISPLAY=:0 python3 05_hsv_4color_picker.py --test       # 实时同时检测画面中 4 种颜色的小方块
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块，用于保存/读取 ROI 与四色 HSV 阈值
import pathlib  # 导入路径模块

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
    if h_min <= h_max:
        return [[[h_min, s_min, v_min], [h_max, s_max, v_max]]]
    return [
        [[0, s_min, v_min], [h_max, s_max, v_max]],
        [[h_min, s_min, v_min], [179, s_max, v_max]],
    ]


def ranges_to_sliders(ranges):
    if len(ranges) == 1:
        lo, hi = ranges[0]
        return [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
    lo0, hi0 = ranges[0]
    lo1, _hi1 = ranges[1]
    return [lo1[0], lo0[1], lo0[2], hi0[0], hi0[1], hi0[2]]


def build_mask(hsv_img, ranges):
    mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        part = cv2.inRange(hsv_img, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        mask = cv2.bitwise_or(mask, part)  # 多段区间（如红色两段）取并集
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # 开运算：消除外部零星小白噪点
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 闭运算：填补方块内部反光小黑洞
    return mask


def select_roi(cap):
    for _ in range(10):  # 预读几帧等相机自动曝光稳定
        ok, frame = cap.read()
    if not ok:
        raise RuntimeError('读取摄像头画面失败')
    print('\n=== 框选取料区 ROI ===')
    print('请用鼠标框出中央白色取料区（避开四周的红/绿/蓝/黄仓库盒），按 Enter 或空格确认。')
    view = frame.copy()
    cv2.putText(view, 'Drag Pickup ROI (exclude bins), press Enter/Space',
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
    x, y, w, h = cv2.selectROI('Select Pickup ROI', view, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow('Select Pickup ROI')
    if w < 30 or h < 30:
        raise RuntimeError('ROI 过小或已取消')
    return [int(x), int(y), int(w), int(h)]


def pick_one_color(cap, roi, color_name, init_sliders):
    win_ctrl = 'HSV Picker [{}] - click cube, a=auto, c=clear, s=save, q=skip'.format(color_name.upper())
    win_mask = 'HSV Mask [{}] (ROI only)'.format(color_name.upper())
    cv2.namedWindow(win_ctrl)
    cv2.namedWindow(win_mask)

    names = ['H min', 'S min', 'V min', 'H max', 'S max', 'V max']
    maxes = [179, 255, 255, 179, 255, 255]
    for name, val, mx in zip(names, init_sliders, maxes):
        cv2.createTrackbar(name, win_ctrl, int(val), mx, lambda _x: None)

    samples = []  # 存放鼠标左键采样的 HSV 样本
    latest_hsv = {'img': None}

    def on_mouse(event, mx, my, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and latest_hsv['img'] is not None:
            h_img, w_img = latest_hsv['img'].shape[:2]
            if 0 <= mx < w_img and 0 <= my < h_img:
                patch = latest_hsv['img'][max(0, my - 1):my + 2, max(0, mx - 1):mx + 2]
                med = np.median(patch.reshape(-1, 3), axis=0).astype(int).tolist()
                samples.append(med)
                print('  [{}] 采样 ({}, {}) HSV={}，已采 {} 点'.format(
                    COLOR_CN[color_name], mx, my, med, len(samples)))

    cv2.setMouseCallback(win_ctrl, on_mouse)
    print('\n=== 采集 {}（{}）HSV ==='.format(COLOR_CN[color_name], color_name))
    print('请把{}小方块放到取料区绿框内：'.format(COLOR_CN[color_name]))
    print('  1) 用鼠标左键点方块顶面 3~5 下（中心和边缘各点一点）')
    print('  2) 按 a 自动生成阈值（也可直接拖动滑块微调）')
    print('  3) 把方块挪到取料区边角检查 Mask 仍饱满后，按 s 保存（c 清空重采，q 跳过）')

    rx, ry, rw, rh = roi
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            full_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)  # BGR 转 HSV
            latest_hsv['img'] = full_hsv

            vals = [cv2.getTrackbarPos(n, win_ctrl) for n in names]  # 读取 6 个滑块实时值
            ranges = sliders_to_ranges(*vals)

            # 只在 ROI 裁剪区域内生成 Mask（框外仓库不参与识别）
            roi_hsv = full_hsv[ry:ry + rh, rx:rx + rw]
            mask = build_mask(roi_hsv, ranges)

            view = frame.copy()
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
                view, '{} | samples={} | maxArea={:.0f} | a=auto s=save q=skip'.format(
                    color_name.upper(), len(samples), best_area),
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BGR[color_name], 2,
            )
            cv2.imshow(win_ctrl, view)
            cv2.imshow(win_mask, mask)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('c'):
                samples.clear()
                print('  已清空采样点。')
            elif key == ord('a'):
                if not samples:
                    print('  请先用鼠标左键点击方块顶面 3~5 下！')
                    continue
                arr = np.array(samples, dtype=int)
                hs, ss, vs = arr[:, 0], arr[:, 1], arr[:, 2]
                # 红色跨越 0/179 时分别统计低段与高段色相
                if color_name == 'red' and (hs.max() - hs.min() > 90):
                    low_h = hs[hs < 90]
                    high_h = hs[hs >= 90]
                    h_min = max(140, int(high_h.min()) - 10)
                    h_max = min(35, int(low_h.max()) + 10)
                else:
                    h_min = max(0, int(hs.min()) - 12)
                    h_max = min(179, int(hs.max()) + 12)
                # S min 留出边角光照余量，避免拉太高导致边角残缺
                s_min = max(40, min(160, int(ss.min()) - 45))
                v_min = max(35, int(vs.min()) - 45)
                auto_vals = [h_min, s_min, v_min, h_max, 255, 255]
                for n, v in zip(names, auto_vals):
                    cv2.setTrackbarPos(n, win_ctrl, int(v))
                print('  已自动生成 {} 阈值：{}'.format(COLOR_CN[color_name], auto_vals))
            elif key == ord('s'):
                print('  已保存 {} HSV 范围：{}'.format(COLOR_CN[color_name], ranges))
                return ranges, best_area
            elif key in (ord('q'), 27):
                print('  跳过 {}。'.format(COLOR_CN[color_name]))
                return None, 0.0
    finally:
        cv2.destroyWindow(win_ctrl)
        cv2.destroyWindow(win_mask)


def run_test(cap, data):
    roi = data['roi']
    colors = data['colors']
    rx, ry, rw, rh = roi
    win = 'Day2 4-Color Live Detection (q=quit)'
    print('\n=== 实时四色识别测试（按 q 退出） ===')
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
            for cname, ranges in colors.items():  # 遍历每种已保存的颜色阈值
                mask = build_mask(roi_hsv, ranges)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < 400 or area > 15000:  # 过滤过小噪点或过大干扰
                        continue
                    (cx, cy), (w, h), _ = cv2.minAreaRect(cnt)
                    if min(w, h) < 8 or max(w, h) / min(w, h) > 1.8:  # 过滤细长干扰条
                        continue
                    u, v = rx + cx, ry + cy  # 还原回整幅图像素坐标
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    bgr = COLOR_BGR.get(cname, (255, 255, 255))
                    cv2.rectangle(view, (rx + bx, ry + by), (rx + bx + bw, ry + by + bh), bgr, 2)
                    cv2.circle(view, (int(u), int(v)), 4, bgr, -1)
                    cv2.putText(view, '{} ({:.0f},{:.0f})'.format(cname.upper(), u, v),
                                (rx + bx, max(18, ry + by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 2)
                    summary.append(cname)

            cv2.putText(view, 'Detected: {} | q=quit'.format(summary),
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2)
            cv2.imshow(win, view)
            if (cv2.waitKey(30) & 0xFF) in (ord('q'), 27):
                break
    finally:
        cv2.destroyAllWindows()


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
            data['roi'] = select_roi(cap)  # 首次运行或指定重框时框选 ROI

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
        print('下一步可运行实时四色识别测试：')
        print('  DISPLAY=:0 python3 05_hsv_4color_picker.py --test')
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
