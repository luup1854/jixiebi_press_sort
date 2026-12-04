#!/usr/bin/env python3
"""阶段二公共模块：AprilTag 视角配准、ROI 红块检测、5点平面标定与安全机械臂配置。"""
import pathlib as _pathlib, sys as _sys
_ROOT = str(_pathlib.Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.append(_ROOT)

import math
import time

import cv2
import numpy as np

from cube_pick.button_routes import observe_step
from cube_pick.frame_guard import compare_frame_state
from cube_pick.guided_routes import check_route, execute_steps, move
from cube_pick.hardware import observation_matches
from cube_pick.settings import ROOT, angle_error, read_json, vector, write_json
from cube_pick.small_site import CONFIG, DATA
from cube_pick.small_vision import mask_for, rectangle

STAGE2_DIR = DATA / 'stage2_red'
SETUP_FILE = STAGE2_DIR / 'setup.json'
MODEL_FILE = STAGE2_DIR / 'model.json'

DEFAULT_MIN_MM = [-281.45, -281.45, -70.0]
DEFAULT_MAX_MM = [281.45, 281.45, 412.67]
DEFAULT_TAG_DICT = 'DICT_APRILTAG_36h11'


def load_robot_cfg(use_pump=True):
    cfg = read_json(CONFIG)
    cfg['robot'] = dict(cfg['robot'], legacy_joint_observe=True, cartesian_wait_stopped=use_pump)
    site = dict(cfg['site'])
    if site.get('workspace_min_mm') is None:
        site['workspace_min_mm'] = list(DEFAULT_MIN_MM)
    if site.get('workspace_max_mm') is None:
        site['workspace_max_mm'] = list(DEFAULT_MAX_MM)
    cfg['site'] = site
    return cfg


def load_setup():
    return read_json(SETUP_FILE) if SETUP_FILE.exists() else {}


def save_setup(data):
    write_json(SETUP_FILE, data)


def load_model():
    if not MODEL_FILE.exists():
        raise ValueError('尚未生成标定模型 {}，请先运行 stage2_red_setup.py'.format(MODEL_FILE.relative_to(ROOT)))
    return read_json(MODEL_FILE)


def save_model(model):
    write_json(MODEL_FILE, model)


def _aruco_dict(dict_name=DEFAULT_TAG_DICT):
    a = cv2.aruco
    code = getattr(a, dict_name, None)
    if code is None:
        raise ValueError('当前 OpenCV 不支持标签字典：{}'.format(dict_name))
    if hasattr(a, 'getPredefinedDictionary'):
        return a.getPredefinedDictionary(code)
    return a.Dictionary_get(code)


def detect_tags(frame, dict_name=DEFAULT_TAG_DICT, required_ids=None):
    """检测画面中的 AprilTag。
    - required_ids=None: 返回 {id: 4x2 float ndarray}（仅保留出现恰好1次的 ID）
    - required_ids=[id1, id2]: 返回 (ordered_8x2_corners, {id: 4x2})；若缺码返回 (None, found_dict)
    """
    a = cv2.aruco
    dictionary = _aruco_dict(dict_name)
    if hasattr(a, 'ArucoDetector'):
        corners, ids, _ = a.ArucoDetector(dictionary, a.DetectorParameters()).detectMarkers(frame)
    else:
        corners, ids, _ = a.detectMarkers(frame, dictionary, parameters=a.DetectorParameters_create())

    counts = {}
    found = {}
    if ids is not None:
        for c, raw_id in zip(corners, ids.flatten().tolist()):
            counts[raw_id] = counts.get(raw_id, 0) + 1
            found[raw_id] = np.asarray(c[0], dtype=float)
    unique = {k: v for k, v in found.items() if counts[k] == 1}

    if required_ids is None:
        return unique
    if any(tid not in unique for tid in required_ids):
        return None, unique
    stacked = np.vstack([unique[tid] for tid in required_ids])
    return stacked, unique


def project_point(matrix, pt):
    h = np.asarray(matrix, dtype=float)
    p = h @ np.array([float(pt[0]), float(pt[1]), 1.0], dtype=float)
    if abs(p[2]) < 1e-8 or not np.isfinite(p).all():
        raise ValueError('透视投影退化')
    return [float(p[0] / p[2]), float(p[1] / p[2])]


def register_pixel(cur_corners, ref_corners, pixel, max_reproj_px=4.0):
    """用两个基准标签的 8 个角点，把当前帧像素映射回标定时的标准参考视角。"""
    cur = np.asarray(cur_corners, dtype=float)
    ref = np.asarray(ref_corners, dtype=float)
    if cur.shape != (8, 2) or ref.shape != (8, 2):
        raise ValueError('基准标签角点数量无效')
    h_reg, _ = cv2.findHomography(cur, ref, method=0)
    if h_reg is None or not np.isfinite(h_reg).all():
        raise ValueError('基准标签配准失败')
    reproj = np.array([project_point(h_reg, pt) for pt in cur], dtype=float)
    max_err = float(np.linalg.norm(reproj - ref, axis=1).max())
    if max_err > max_reproj_px:
        raise ValueError('基准标签配准残差过大（{:.2f}px > {:.1f}px），请检查标签是否遮挡或移动'.format(
            max_err, max_reproj_px))
    shift = float(np.linalg.norm(cur - ref, axis=1).mean())
    px_reg = project_point(h_reg, pixel)
    return px_reg, max_err, shift


def detect_red_cubes(frame, roi, red_ranges, area_bounds=(250, 15000), max_aspect=1.65, min_fill=0.62):
    """在 ROI 内识别红色小方块顶面，返回候选列表（按面积降序）。"""
    x, y, w, h = rectangle(roi, frame.shape)
    crop = frame[y:y + h, x:x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = mask_for(hsv, red_ranges)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items = []
    lo_area, hi_area = area_bounds
    for contour in found:
        area = float(cv2.contourArea(contour))
        if area < 60:
            continue
        (cx, cy), (a, b), rot = cv2.minAreaRect(contour)
        if min(a, b) < 4:
            continue
        aspect = max(a, b) / min(a, b)
        fill = area / (a * b)
        bx, by, bw, bh = cv2.boundingRect(contour)
        touches_edge = (bx <= 1 or by <= 1 or bx + bw >= w - 1 or by + bh >= h - 1)
        usable = (lo_area <= area <= hi_area and aspect <= max_aspect and fill >= min_fill and not touches_edge)
        items.append({
            'pixel': [float(cx + x), float(cy + y)],
            'area': area,
            'aspect': float(aspect),
            'fill': float(fill),
            'touches_edge': touches_edge,
            'usable': usable,
            'box': ((cx + x, cy + y), (a, b), rot),
        })
    items.sort(key=lambda item: item['area'], reverse=True)
    return items


def circular_mean_deg(angles_deg):
    """处理 ±180° 跳变的圆周均值（例如 -179.8° 与 +179.7° 的均值应为 ±180° 而不是 0°）。"""
    rads = np.deg2rad(angles_deg)
    mean_rad = math.atan2(float(np.mean(np.sin(rads))), float(np.mean(np.cos(rads))))
    return float(np.rad2deg(mean_rad))


def fit_planar_model(setup_data, existing_offset=None):
    """由 5 个标定点（已配准参考像素 -> 机械臂接触 XY）拟合透视变换矩阵。"""
    pts_map = setup_data.get('points', {})
    names = sorted(pts_map.keys())
    complete = [(n, pts_map[n]) for n in names if 'px_reg' in pts_map[n] and 'pose' in pts_map[n]]
    if len(complete) < 4:
        raise ValueError('至少需要 4 个已完成配对的标定点，当前只有 {} 个'.format(len(complete)))

    px_regs = np.array([p['px_reg'] for _, p in complete], dtype=float)
    xys = np.array([p['pose']['coords'][:2] for _, p in complete], dtype=float)

    # 检查不共线且覆盖面积足够
    for arr, thr, label in ((px_regs, 15.0, '像素'), (xys, 8.0, '机械臂XY')):
        if np.linalg.svd(arr - arr.mean(axis=0), compute_uv=False)[-1] < thr:
            raise ValueError('标定点{}分布过窄或近乎共线，请让 4 个角尽量拉开'.format(label))

    h_plane, _ = cv2.findHomography(px_regs, xys, method=0)
    if h_plane is None or not np.isfinite(h_plane).all() or np.linalg.matrix_rank(h_plane) < 3:
        raise ValueError('平面透视矩阵拟合失败，请检查标定点配对')

    errors = []
    for name, p in complete:
        pred = project_point(h_plane, p['px_reg'])
        err = float(math.dist(pred, p['pose']['coords'][:2]))
        errors.append({'name': name, 'error_mm': round(err, 2),
                       'actual_xy': [round(v, 2) for v in p['pose']['coords'][:2]],
                       'pred_xy': [round(v, 2) for v in pred]})

    zs = [p['pose']['coords'][2] for _, p in complete]
    rx = circular_mean_deg([p['pose']['coords'][3] for _, p in complete])
    ry = circular_mean_deg([p['pose']['coords'][4] for _, p in complete])
    rz = circular_mean_deg([p['pose']['coords'][5] for _, p in complete])
    hull = cv2.convexHull(px_regs.astype(np.float32)).reshape(-1, 2).tolist()

    offset = list(existing_offset) if vector(existing_offset, 3) else [0.0, 0.0, 0.0]
    return {
        'matrix': h_plane.tolist(),
        'pixel_hull': hull,
        'point_names': [n for n, _ in complete],
        'errors': errors,
        'max_error_mm': max(e['error_mm'] for e in errors),
        'mean_error_mm': round(float(np.mean([e['error_mm'] for e in errors])), 2),
        'grasp_z_mm': round(float(np.mean(zs)), 2),
        'z_range_mm': round(float(max(zs) - min(zs)), 2),
        'ref_rpy': [round(rx, 2), round(ry, 2), round(rz, 2)],
        'offset_mm': [round(float(v), 2) for v in offset],
        'fitted_at': time.time(),
    }


def predict_contact(model, px_reg, margin_px=18.0):
    """由配准后像素换算机械臂吸附接触坐标 [x, y, z, rx, ry, rz] 及距标定凸包边界的距离。"""
    hull = np.asarray(model['pixel_hull'], dtype=np.float32)
    dist_inside = float(cv2.pointPolygonTest(hull, (float(px_reg[0]), float(px_reg[1])), True))
    xy = project_point(model['matrix'], px_reg)
    ox, oy, oz = model.get('offset_mm', [0.0, 0.0, 0.0])
    contact = [
        round(xy[0] + ox, 2),
        round(xy[1] + oy, 2),
        round(model['grasp_z_mm'] + oz, 2),
        model['ref_rpy'][0],
        model['ref_rpy'][1],
        model['ref_rpy'][2],
    ]
    return contact, dist_inside, (dist_inside >= -margin_px)


def safe_hover_z(contact_z, lift_mm=30.0):
    if lift_mm < 30.0:
        raise ValueError('上方抬起高度至少 30 mm')
    hz = round(contact_z + lift_mm, 2)
    while hz - contact_z < 30.0:
        hz = round(hz + 0.1, 2)
    return hz


def countdown(seconds, message):
    print(message + '（Ctrl+C 取消）', flush=True)
    for remaining in range(seconds, 0, -1):
        print('{}…'.format(remaining), flush=True)
        time.sleep(1)


def lock_and_go_observe(robot, cfg, setup_data):
    """安全处理松电锁定，并按示教关节角回到观察位。"""
    observe = setup_data['observe']
    enabled = robot.mc.is_all_servo_enable()
    if type(enabled) is not int or enabled not in (0, 1):
        raise RuntimeError('无法确认舵机使能状态（返回={}）'.format(enabled))

    if enabled == 0 or setup_data.get('needs_lock', False):
        countdown(3, '请继续扶稳机械臂，即将锁定当前位置')
        before = robot.snapshot(teaching=True)
        robot.mc.focus_all_servos()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = robot.mc.is_all_servo_enable()
            if type(state) is int and state == 1:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError('未确认全部舵机使能，请继续扶稳')
        after = robot.snapshot()
        if (angle_error(before['angles'], after['angles']) > 3.5 or
                math.dist(before['coords'][:3], after['coords'][:3]) > 6.0):
            raise RuntimeError('锁定前后姿态变化偏大（角度差 {:.2f}°，位移 {:.2f}mm），请核对现场'.format(
                angle_error(before['angles'], after['angles']),
                math.dist(before['coords'][:3], after['coords'][:3])))
        setup_data['needs_lock'] = False
        save_setup(setup_data)
        countdown(3, '舵机已锁定！确认能自行保持后请移开双手，即将按关节角回观察位')
        current = robot.snapshot()
    else:
        robot.require_ready()
        current = robot.snapshot()
        if observation_matches(current, observe, cfg):
            return
        countdown(3, '请确认周围无障碍并移开双手，即将按关节角先回到观察位')

    compare_frame_state(observe['frame_state'], current['frame_state'])
    back = [observe_step(observe)]
    check_route(cfg, [move('当前点检查', current['coords'])] + back)
    robot.validate_route(back)
    execute_steps(robot, cfg, back, use_pump=False)
    robot.require_observe(observe)
    print('已回到观察位。', flush=True)


def draw_overlay(frame, setup_data=None, model=None, tags_found=None, cubes=None, status_text=''):
    """绘制调试/预览叠加层（ROI、AprilTag、已采标定点、红块、状态提示）。"""
    view = frame.copy()
    if setup_data and setup_data.get('roi'):
        x, y, w, h = setup_data['roi']
        cv2.rectangle(view, (x, y), (x + w, y + h), (255, 190, 0), 2)
    if model and model.get('pixel_hull'):
        hull = np.asarray(model['pixel_hull'], dtype=np.int32)
        cv2.polylines(view, [hull], True, (0, 200, 80), 2, cv2.LINE_AA)
    if setup_data and setup_data.get('points'):
        for name, p in setup_data['points'].items():
            if 'px_reg' in p and 'pose' in p:
                pt = tuple(int(round(v)) for v in p['px_reg'])
                cv2.circle(view, pt, 6, (0, 200, 80), -1)
                cv2.putText(view, name, (pt[0] + 7, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 60), 2)
    if tags_found:
        for tid, corners in tags_found.items():
            pts = corners.astype(np.int32)
            cv2.polylines(view, [pts], True, (255, 90, 0), 2)
            c = pts.mean(axis=0).astype(int)
            cv2.putText(view, 'ID {}'.format(tid), (int(c[0]) - 18, int(c[1]) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 90, 0), 2)
    if cubes:
        for item in cubes:
            col = (0, 220, 0) if item['usable'] else (150, 150, 150)
            box = cv2.boxPoints(item['box']).astype(np.int32)
            cv2.polylines(view, [box], True, col, 2)
            pt = tuple(int(round(v)) for v in item['pixel'])
            cv2.circle(view, pt, 4, (0, 0, 255), -1)
            cv2.putText(view, 'A={:.0f}'.format(item['area']), (pt[0] + 6, pt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    if status_text:
        cv2.putText(view, status_text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(view, status_text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1, cv2.LINE_AA)
    return view


DISPLAY_SCALE = 1.4  # 窗口放大倍率（640x480 -> 896x672），不影响底层坐标计算
def show_large(win, img, scale=DISPLAY_SCALE):
    if scale != 1.0:
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
    cv2.imshow(win, img)
