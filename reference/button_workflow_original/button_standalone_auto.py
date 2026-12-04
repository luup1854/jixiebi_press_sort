# -*- coding: utf-8 -*-
"""myCobot 280 Pi 红绿按钮自动参考换算。

填写 HSV、标签距离，粘贴位置记录工具生成的完整数据（含观察画面数据）。
程序根据观察画面和按钮上方位置自动计算参考；--approach-only 只到上方，
--execute 按压。旧记录没有画面数据时，可以在观察位运行 --calibrate。
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from pymycobot.mycobot280 import MyCobot280 as MyCobot
except ImportError:
    from pymycobot.mycobot import MyCobot

# ============================================================
# 一、需要按你的现场标定的参数
# ============================================================

# --- 机械臂连接与相机 ---
PORT = "/dev/ttyAMA0"             # myCobot 280 Pi 常用串口
BAUD = 1000000                    # 串口波特率
CAM_ID = None                     # None=自动扫描可用相机；也可指定编号，如 0、1

# --- HSV 颜色阈值；按 hsv_picker 的结果填写 ---
# 每组依次是 [H, S, V]：色相、饱和度、亮度；LO 是下限，HI 是上限。
# OpenCV 色相 H 范围是 0～179；红色跨越两端，所以分两段识别。
# --- HSV 颜色阈值（务必用取色工具按现场光照微调） ---
# 每组数组按 [H, S, V] 排列：H=色相，S=饱和度，V=亮度。
# lo / LO 表示下限，hi / HI 表示上限；红色跨越 0，需要拆成两段。
# 第一段                  下限 [0, S_lo, V_lo]；   上限 [H_hi, S_hi, V_hi]
RED_LO_1, RED_HI_1 = np.array([0, 150, 100]),   np.array([10, 255, 255])
# 第二段                   下限[H_lo, S_lo, V_lo]；  上限 [180, S_hi, V_hi]
RED_LO_2, RED_HI_2 = np.array([124, 204, 56]), np.array([51, 255, 205])
# 绿色                    下限 [H_lo, S_lo, V_lo]； 上限 [H_hi, S_hi, V_hi]
GREEN_LO, GREEN_HI = np.array([40, 80, 60]),   np.array([85, 255, 255])
# 颜色识别开关：True 开启，False 关闭；至少开启一种颜色。
# 只识别红色：RED=True、GREEN=False；只识别绿色：RED=False、GREEN=True。
# 两种都识别：RED=True、GREEN=True。颜色阈值请保留，程序校验记录时会用到。
ENABLE_RED = True
ENABLE_GREEN = False

MIN_AREA = 150       # 轮廓最小面积（像素），过滤噪点，按苹果在画面中的大小调整

# --- ArUco 标定（两张标签贴在工作区的对角附近） ---
ARUCO_DICT = cv2.aruco.DICT_4X4_50  # 标签所属字典，必须与打印的标签一致
MARKER_ID_A, MARKER_ID_B = 0, 1   # 两张标签各自的 ID，必须与实际标签一致
MARKER_REAL_DIST = 235.0          # 两张标签中心到中心的实际距离，单位 mm，用尺子测量
# 程序用实测距离除以画面中两标签的像素距离，自动得到 mm/像素比例。
# 保持相机、标签及其相对于机械臂基座的安装位置固定；改变后重新标定。

# --- 将位置记录文件的三个位置复制到这里 ---
# 这些数据来自用户提供的记录；更换机械臂后必须重新位置记录并替换。
# ANGLES 是 6 个关节角度（度）；COORDS 依次为 [X, Y, Z, RX, RY, RZ]。
# X、Y、Z 单位为 mm，RX、RY、RZ 是末端姿态角度（度）。
# observion 是观察位；approach 是按钮上方位；press 是轻按按钮的位置。
# 观察位应同时看见按钮和两个标签；上方位和按压位尽量保持相同的 XY 和姿态。
# 从位置记录中整块复制下面六行，替换这一区域即可；变量名请保持一致。
# 按钮记录 2026-11-08 11:04

observion_ANGLES = [86.3, -19.59, -35.85, -28.74, -0.79, 44.64]
observion_COORDS = [76.4, 190.8, 260.0, -175.3, 3.5, -48.2]

approach_ANGLES = [81.47, -65.03, -106.96, 81.03, 4.83, 45.43]
approach_COORDS = [86.7, 176.8, 44.2, 175.9, 2.7, -54.1]

press_ANGLES = [81.38, -82.88, -97.38, 93.6, 3.51, 45.43]
press_COORDS = [87.8, 175.4, 16.0, 179.8, 4.8, -54.0]

observion_VISION = {'vision_signature': 'c2897b08da5f9e7b82cc3a2c7b614c10290a88777cd493a6b676e600fd5eb820', 'button_pixel': [315.5242453295456, 251.33034025772685], 'marker_center': [292.925, 256.95], 'ratio': 0.5552075394010096, 'marker_points': [175.1, 81.15, 410.75, 432.75], 'frame_shape': [480, 640]}
# --- 运行设置 ---
SPEED = 30                       # 机械臂运动速度
HOLD_SECONDS = 2                # 到达按压位后停留时间，秒
STABLE_SECONDS = 2.0              # 按钮保持稳定多久后才执行，秒
STABLE_RADIUS_MM = 2.0            # 稳定检测时允许的位置变化，mm
RETRIGGER_DISTANCE_MM = 5.0       # 按过后按钮移动至少该距离，才允许再次按压，mm
MOVE_TIMEOUT = 25.0               # 单段运动等待到位的最长时间，秒
POSITION_TOLERANCE = 3.0          # 坐标到位容差，mm
ANGLE_TOLERANCE = 5.0             # 关节角或姿态到位容差，度
Y_COORD_LIMIT = 281.45           # 沿用旧版 Y 坐标绝对值上限，mm；SDK 范围因版本和型号而异
# 自动标定的参考数据保存在本文件所在文件夹；程序自动生成和读取，不需手动填写。
REFERENCE_FILE = Path(__file__).resolve().parent / "button_auto_reference.json"
# 每次运行自动创建一份带时间的日志，终端仍会正常显示运行信息。
LOG_DIR = Path(__file__).resolve().parent / "button_run_logs"


# ============================================================
# 二、视觉模块
# ============================================================

def open_camera(cam_id=None):
    for index in ([cam_id] if cam_id is not None else range(16)):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            for _ in range(10):
                ok, _ = cap.read()
                if ok:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    print(f"相机已打开: /dev/video{index}")
                    return cap
                time.sleep(.05)
        cap.release()
    raise RuntimeError("找不到可用相机，请检查 USB 连接。")


class Vision:
    def __init__(self):
        self.cap = open_camera(CAM_ID)
        aruco = cv2.aruco
        if hasattr(aruco, 'ArucoDetector'):
            self.dictionary = aruco.getPredefinedDictionary(ARUCO_DICT)
            self.detector = aruco.ArucoDetector(self.dictionary, aruco.DetectorParameters())
        else:
            self.dictionary = aruco.Dictionary_get(ARUCO_DICT)
            self.detector = None
            self.params = aruco.DetectorParameters_create()

    def read_fresh_frame(self):
        for _ in range(5):
            self.cap.read()
        ok, frame = self.cap.read()
        return frame if ok else None

    def markers(self, frame):
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(frame)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(frame, self.dictionary, parameters=self.params)
        ids = [] if ids is None else [int(i) for i in ids.flatten()]
        if ids.count(MARKER_ID_A) != 1 or ids.count(MARKER_ID_B) != 1:
            return None
        a = corners[ids.index(MARKER_ID_A)][0].mean(axis=0)
        b = corners[ids.index(MARKER_ID_B)][0].mean(axis=0)
        distance = float(np.linalg.norm(a - b))
        if distance <= 0:
            return None
        center = (a + b) / 2.0
        return (float(center[0]), float(center[1]), MARKER_REAL_DIST / distance,
                [float(a[0]), float(a[1]), float(b[0]), float(b[1])])

    def detect_button(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        masks = []
        if ENABLE_RED:
            red = cv2.inRange(hsv, RED_LO_1, RED_HI_1) | cv2.inRange(hsv, RED_LO_2, RED_HI_2)
            masks.append(("red", red))
        if ENABLE_GREEN:
            masks.append(("green", cv2.inRange(hsv, GREEN_LO, GREEN_HI)))
        best = None
        for color, mask in masks:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < MIN_AREA or (best is not None and area <= best[3]):
                    continue
                m = cv2.moments(contour)
                if m['m00']:
                    best = (color, m['m10'] / m['m00'], m['m01'] / m['m00'], area)
        return best


def config_signature():
    """位置记录或取色变化后，旧参考不能继续使用。"""
    data = [observion_ANGLES, observion_COORDS, approach_ANGLES, approach_COORDS,
            press_ANGLES, press_COORDS, MARKER_REAL_DIST, MARKER_ID_A, MARKER_ID_B,
            RED_LO_1.tolist(), RED_HI_1.tolist(), RED_LO_2.tolist(), RED_HI_2.tolist(),
            GREEN_LO.tolist(), GREEN_HI.tolist(), MIN_AREA, CAM_ID]
    # 方向公式变化后不能沿用其他公式计算出的参考中心。
    data.append('v2_direction')
    return hashlib.sha256(json.dumps(data).encode('utf-8')).hexdigest()


def vision_signature():
    """记录画面时的视觉设置；记录后改动则不能继续使用旧画面。"""
    data = [MARKER_REAL_DIST, MARKER_ID_A, MARKER_ID_B, int(ARUCO_DICT), CAM_ID,
            RED_LO_1.tolist(), RED_HI_1.tolist(), RED_LO_2.tolist(), RED_HI_2.tolist(),
            GREEN_LO.tolist(), GREEN_HI.tolist(), MIN_AREA]
    return hashlib.sha256(json.dumps(data).encode('utf-8')).hexdigest()


def calculate_center(px, py, cx, cy, ratio):
    """以记录的按钮画面及上方 XY 确定旧版 v2 的参考点。"""
    return (approach_COORDS[0] - (py - cy) * ratio,
            approach_COORDS[1] - (px - cx) * ratio)


def pixel_to_robot(px, py, cx, cy, ratio, center):
    raw_x = (py - cy) * ratio + center[0]
    raw_y = (px - cx) * ratio + center[1]
    dx, dy = raw_x - approach_COORDS[0], raw_y - approach_COORDS[1]
    return (approach_COORDS[0] - 1.25546503 * dx - 0.0271451712 * dy,
            approach_COORDS[1] + 0.121627331 * dx - 0.699501847 * dy)


def angle_error(actual, target):
    return max(abs((a - b + 180) % 360 - 180) for a, b in zip(actual, target))


def valid_vector(value):
    return (isinstance(value, (list, tuple)) and len(value) == 6 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value))












def read_reference():
    if observion_VISION is not None:
        data = observion_VISION
        if not isinstance(data, dict) or data.get('vision_signature') != vision_signature():
            raise ValueError("观察画面的颜色、标签或相机设置已改变，请重新记录观察画面。")
        pixel, midpoint, points = data.get('button_pixel'), data.get('marker_center'), data.get('marker_points')
        ratio, shape = data.get('ratio'), data.get('frame_shape')
        def valid_numbers(value, count):
            return (isinstance(value, (list, tuple)) and len(value) == count and
                    all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value))
        if (not valid_numbers(pixel, 2) or not valid_numbers(midpoint, 2) or not valid_numbers(points, 4)
                or not valid_numbers(shape, 2) or not isinstance(ratio, (int, float))
                or not math.isfinite(ratio) or ratio <= 0):
            raise ValueError("观察画面数据不完整，请重新记录观察位。")
        center = calculate_center(pixel[0], pixel[1], midpoint[0], midpoint[1], ratio)
        print(f"已根据记录的观察画面自动计算参考：Pixel={pixel}，上方 XY={approach_COORDS[:2]}")
        return {'center': list(center), 'marker_center': list(midpoint),
                'marker_points': list(points), 'ratio': ratio, 'frame_shape': list(shape)}
    if not REFERENCE_FILE.exists():
        raise ValueError("记录中没有观察画面数据；请使用新位置记录工具，或在观察位运行 --calibrate。")
    data = json.loads(REFERENCE_FILE.read_text(encoding='utf-8'))
    if data.get('signature') != config_signature():
        raise ValueError("位置记录或颜色参数已改变，请重新运行 --calibrate。")
    center = data.get('center')
    if not isinstance(center, list) or len(center) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in center):
        raise ValueError("参考数据无效，请重新标定。")
    return data


# ============================================================
# 三、机械臂按压动作
# ============================================================

class ButtonPress:
    def __init__(self):
        self.mc = MyCobot(PORT, BAUD)
        time.sleep(1)

    def read_start_angles(self):
        """启动时允许串口短暂无响应；无法读取时不发送运动指令。"""
        for attempt in range(5):
            angles = self.mc.get_angles()
            if valid_vector(angles):
                return angles
            print(f"关节角读取失败，正在重试（{attempt + 1}/5）：{angles}", flush=True)
            time.sleep(.3)
        return None

    def wait_arrival(self, target, angles=False, position_tolerance=POSITION_TOLERANCE):
        deadline = time.monotonic() + MOVE_TIMEOUT
        stable = 0
        actual = None
        moving = None
        while time.monotonic() < deadline:
            actual = self.mc.get_angles() if angles else self.mc.get_coords()
            moving = self.mc.is_moving()
            if valid_vector(actual) and moving == 0:
                ok = (angle_error(actual, target) <= ANGLE_TOLERANCE if angles else
                      position_tolerance is None or
                      (math.dist(actual[:3], target[:3]) <= position_tolerance and
                       angle_error(actual[3:], target[3:]) <= ANGLE_TOLERANCE))
                stable = stable + 1 if ok else 0
                if stable >= 3:
                    if angles:
                        print(f"已到观察位：实际关节角={actual}，最大角度差={angle_error(actual, target):.1f} 度", flush=True)
                    else:
                        label = "机械臂已停止（未核验到位）" if position_tolerance is None else "已到目标"
                        print(f"{label}：实际坐标={actual}，位置距离={math.dist(actual[:3], target[:3]):.1f} mm", flush=True)
                    return
            else:
                stable = 0
            time.sleep(.2)
        if valid_vector(actual):
            tolerance_text = "不检查" if position_tolerance is None else f"{position_tolerance:g} mm"
            detail = (f"最大角度差={angle_error(actual, target):.1f} 度" if angles else
                      f"位置差={math.dist(actual[:3], target[:3]):.1f} mm（容差 {tolerance_text}），"
                      f"姿态差={angle_error(actual[3:], target[3:]):.1f} 度（容差 {ANGLE_TOLERANCE:g} 度）")
        else:
            detail = "反馈无效"
        raise RuntimeError(f"未确认到位，已停止后续动作；目标={target}，反馈={actual}，"
                           f"运动状态={moving}，连续到位次数={stable}，{detail}")

    def go_observe(self):
        print("移动到观察位…", flush=True)
        self.mc.send_angles(observion_ANGLES, SPEED)
        self.wait_arrival(observion_ANGLES, angles=True)

    def press_button(self, x, y, approach_only=False):
        # 按苹果格式：视觉 XY 搭配位置记录的高度和姿态。
        up = [x, y] + approach_COORDS[2:]
        down = [x + press_COORDS[0] - approach_COORDS[0],
                y + press_COORDS[1] - approach_COORDS[1]] + press_COORDS[2:]
        # 运动前检查实际上方及按压目标；只到上方时无需检查不会使用的按压点。
        if abs(up[1]) > Y_COORD_LIMIT or (not approach_only and abs(down[1]) > Y_COORD_LIMIT):
            raise ValueError(f"目标超出 Y 坐标范围：上方 Y={up[1]:.1f}，"
                             f"按压 Y={down[1]:.1f} mm；限制为 ±{Y_COORD_LIMIT:.2f} mm。")
        try:
            print(f"1. 上方: {up}", flush=True)
            self.mc.send_coords(up, SPEED, 1)
            self.wait_arrival(up, position_tolerance=None)
            if not approach_only:
                print(f"2. 按压: {down}", flush=True)
                self.mc.send_coords(down, SPEED, 0)
                self.wait_arrival(down, position_tolerance=None)
                time.sleep(HOLD_SECONDS)
                print("3. 抬起", flush=True)
                self.mc.send_coords(up, SPEED, 0)
                self.wait_arrival(up, position_tolerance=None)
            print("4. 回观察位", flush=True)
            self.go_observe()
        except BaseException:
            try:
                self.mc.stop()
            except Exception:
                pass
            raise


def validate_press():
    if not all(valid_vector(v) for v in (observion_ANGLES, observion_COORDS, approach_ANGLES,
                                           approach_COORDS, press_ANGLES, press_COORDS)):
        raise ValueError("三个位置记录位置都必须填写 6 个有效数字。")
    if approach_COORDS[2] <= press_COORDS[2]:
        raise ValueError("上方 Z 必须高于按压 Z。")


# ============================================================
# 四、观察位自动计算参考与主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--calibrate', action='store_true', help='观察位自动记录按钮与标签并计算参考')
    modes.add_argument('--approach-only', action='store_true', help='只到上方再返回，不下降')
    modes.add_argument('--execute', action='store_true', help='识别后自动按压')
    args = parser.parse_args()
    if not os.environ.get('DISPLAY'):
        raise RuntimeError("需要图形显示，请在桌面终端使用 DISPLAY=:0 运行。")
    if not ENABLE_RED and not ENABLE_GREEN:
        raise ValueError("请至少开启一种颜色识别：ENABLE_RED 或 ENABLE_GREEN 设为 True。")
    if not math.isfinite(MARKER_REAL_DIST) or MARKER_REAL_DIST <= 0:
        raise ValueError("MARKER_REAL_DIST 须填写大于 0 的实测距离。")
    print("视觉换算：旧版 v2 方向和比例系数", flush=True)
    if args.execute:
        validate_press()
    ref = None if args.calibrate else read_reference()
    vision = Vision()
    robot = None
    stable_sample = None
    stable_since = None
    last_pressed = None
    reference_warning = None
    try:
        if args.calibrate:
            robot = ButtonPress()
            current = robot.read_start_angles()
            if not valid_vector(current) or angle_error(current, observion_ANGLES) > ANGLE_TOLERANCE:
                raise RuntimeError("当前机械臂不在位置记录观察位；请先安全移至观察位后重试。")
            print("自动标定：保持按钮在位置记录的上方位置、两张标签在画面内并保持不动。")
        elif args.execute or args.approach_only:
            robot = ButtonPress()
            current = robot.read_start_angles()
            if not valid_vector(current):
                raise RuntimeError("无法读取当前关节角度，未发送运动指令。")
            observe_error = angle_error(current, observion_ANGLES)
            approach_error = angle_error(current, approach_ANGLES)
            press_error = angle_error(current, press_ANGLES)
            print(f"启动位置：当前角度={current}，与观察位最大角度差={observe_error:.1f} 度，"
                  f"与上方位差={approach_error:.1f} 度，与按压位差={press_error:.1f} 度", flush=True)
            if observe_error > 45:
                print("启动位置与观察位相差较大，即将返回观察位，请留意运动路径。", flush=True)
            robot.go_observe()
        print("预览：点击画面按 p 打印位置，q 退出。", flush=True)
        while True:
            frame = vision.read_fresh_frame()
            if frame is None:
                continue
            markers = vision.markers(frame)
            button = vision.detect_button(frame)
            sample = None
            reference_problem = None
            if button and markers:
                color, px, py, _ = button
                cx, cy, ratio, marker_points = markers
                sample = (px, py, cx, cy, ratio)
                if ref is not None:
                    if list(frame.shape[:2]) != ref['frame_shape']:
                        reference_problem = "画面尺寸已改变，请重新标定"
                    if reference_problem == "画面尺寸已改变，请重新标定":
                        sample = None
                        cv2.putText(frame, "Frame size changed: motion paused", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
                    else:
                        x, y = pixel_to_robot(px, py, cx, cy, ratio, ref['center'])
                        cv2.putText(frame, f"Robot XY: {x:.1f}, {y:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
                cv2.circle(frame, (int(px), int(py)), 12, (0, 255, 0), 2)
                cv2.putText(frame, f"Pixel: {px:.1f}, {py:.1f} Color: {color}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Need button and ArUco 0, 1", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            if reference_problem != reference_warning:
                if reference_problem:
                    if sample is None:
                        print(f"{reference_problem}；保持预览并暂停动作。", flush=True)
                    else:
                        print(f"{reference_problem}；继续预览，识别稳定后仍会执行动作，坐标可能偏差。", flush=True)
                elif reference_warning:
                    print("参考检查暂时恢复，等待按钮及标签稳定。", flush=True)
                reference_warning = reference_problem
            cv2.imshow('button preview', frame)
            key = cv2.waitKey(1) & 0xff
            if key == ord('q'):
                break
            if key == ord('p') and sample:
                print(f"Pixel=({px:.1f}, {py:.1f})" + (f" Robot XY=({x:.1f}, {y:.1f})" if ref else " 正在自动标定"), flush=True)
            if key == ord('p') and reference_problem:
                print(f"像素=({px:.1f}, {py:.1f})，标签中点=({cx:.1f}, {cy:.1f})，比例={ratio:.4f}；"
                      f"{reference_problem}。", flush=True)
                print(f"记录的标签中点={ref['marker_center']}，比例={ref['ratio']:.4f}，"
                      f"当前标签位置={marker_points}，记录位置={ref.get('marker_points')}", flush=True)
            now = time.monotonic()
            if not sample:
                stable_sample, stable_since = None, None
                continue
            if (stable_sample is None or max(abs(sample[i] - stable_sample[i]) for i in range(4)) > 2 or
                    abs(sample[4] / stable_sample[4] - 1) > .02):
                stable_sample, stable_since = sample, now
            if now - stable_since < STABLE_SECONDS:
                continue
            if args.calibrate:
                current = robot.mc.get_angles()
                if not valid_vector(current) or angle_error(current, observion_ANGLES) > ANGLE_TOLERANCE:
                    raise RuntimeError("标定时观察位发生变化，未保存参考。")
                center = calculate_center(px, py, cx, cy, ratio)
                data = {'signature': config_signature(), 'center': list(center), 'button_pixel': [px, py],
                        'marker_center': [cx, cy], 'marker_points': marker_points,
                        'ratio': ratio, 'frame_shape': list(frame.shape[:2])}
                REFERENCE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f"自动标定完成: Pixel=({px:.1f}, {py:.1f})，Robot XY=({approach_COORDS[0]:.1f}, {approach_COORDS[1]:.1f})，比例={ratio:.4f}")
                print(f"已保存参考: {REFERENCE_FILE}")
                break
            if robot and (last_pressed is None or math.dist((x, y), last_pressed) >= RETRIGGER_DISTANCE_MM):
                print(f"识别稳定：颜色={color}，Pixel=({px:.1f}, {py:.1f})，目标 XY=({x:.1f}, {y:.1f}) mm", flush=True)
                if last_pressed is not None:
                    print(f"距离上次按压位置：{math.dist((x, y), last_pressed):.1f} mm", flush=True)
                robot.press_button(x, y, approach_only=args.approach_only)
                last_pressed = (x, y)
                stable_sample, stable_since = None, None
    finally:
        vision.cap.release()
        cv2.destroyAllWindows()


class TimestampedLog:
    """终端原样输出；日志每行加日期和时间，写入后立即刷新。"""
    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file
        self.pending = ''

    def write(self, message):
        self.terminal.write(message)
        self.pending += message
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            self.log_file.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {line}\n")
        self.log_file.flush()
        return len(message)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def finish(self):
        if self.pending:
            self.log_file.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {self.pending}\n")
            self.pending = ''
        self.flush()

    def isatty(self):
        return self.terminal.isatty()


def run_with_log():
    """每次运行新建日志；异常也记录，退出状态保持原样。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    name = f"button_run_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    path = LOG_DIR / name
    with path.open('x', encoding='utf-8') as log_file:
        out = TimestampedLog(sys.stdout, log_file)
        err = TimestampedLog(sys.stderr, log_file)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                print(f"运行日志：{path}", flush=True)
                print(f"启动参数：{sys.argv[1:]}", flush=True)
                main()
            except KeyboardInterrupt:
                print("用户中断运行。", flush=True)
                raise
            except Exception:
                traceback.print_exc()
                raise SystemExit(1) from None
            finally:
                print("运行结束。", flush=True)
                out.finish()
                err.finish()


if __name__ == '__main__':
    run_with_log()
