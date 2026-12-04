#!/usr/bin/env python3
"""阶段二示教与标定（红色小方块）：观察位/基准码 -> ROI 框选 -> 红色取色 -> 红仓位 -> 5点标定。"""
import pathlib as _pathlib, sys as _sys
_ROOT = str(_pathlib.Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.append(_ROOT)

import argparse
import fcntl
import os
import select
import sys
import termios
import time

import cv2
import numpy as np

from cube_pick.frame_guard import compare_frame_state
from cube_pick.hardware import Robot
from cube_pick.settings import ROOT, angle_error, vector
from cube_pick.small_controls import color_picker
from cube_pick.small_session import require_no_hold
from cube_pick.small_vision import camera, frame_from, require_display
from stage2_red_common import (DEFAULT_TAG_DICT, DISPLAY_SCALE, MODEL_FILE, SETUP_FILE,
                               detect_red_cubes, detect_tags, draw_overlay, fit_planar_model,
                               load_model, load_robot_cfg, load_setup, lock_and_go_observe,
                               register_pixel, save_model, save_setup, show_large)
from teach_release import release_for_teaching

CALIB_POINTS = [
    ('P1', '显示屏蓝框正中心'),
    ('P2', '显示屏蓝框左上角（整块在框内）'),
    ('P3', '显示屏蓝框右上角（避开二维码，别离底座太近）'),
    ('P4', '显示屏蓝框右下角（别离底座太近，机械臂好够到）'),
    ('P5', '显示屏蓝框左下角（避开二维码，整块在框内）'),
]

JOINT_LIMITS = [165.0, 165.0, 150.0, 165.0, 165.0, 175.0]


def _select_roi_zh(image, title):
    state = {'drag': False, 'p0': None, 'p1': None, 'box': None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state['drag'] = True
            state['p0'] = (x, y)
            state['p1'] = (x, y)
            state['box'] = None
        elif event == cv2.EVENT_MOUSEMOVE and state['drag']:
            state['p1'] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state['drag']:
            state['drag'] = False
            state['p1'] = (x, y)
            x1, y1 = state['p0']
            x2, y2 = state['p1']
            lx, rx = sorted((max(0, x1), min(image.shape[1] - 1, x2)))
            ty, by = sorted((max(0, y1), min(image.shape[0] - 1, y2)))
            if rx - lx >= 20 and by - ty >= 20:
                state['box'] = (lx, ty, rx - lx, by - ty)

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    try:
        while True:
            vis = image.copy()
            if state['drag'] and state['p0'] and state['p1']:
                cv2.rectangle(vis, state['p0'], state['p1'], (0, 255, 255), 2)
            elif state['box'] is not None:
                x, y, w, h = state['box']
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imshow(title, vis)
            key = cv2.waitKey(20) & 0xff
            if key in (10, 13, 32):
                if state['box'] is not None:
                    return state['box']
                print('请先按住鼠标左键拖动框选一块有效区域，再按 Enter 或空格确认。', flush=True)
            elif key in (ord('c'), ord('C')):
                state['box'] = None
                state['p0'] = None
                state['p1'] = None
                print('已清空选框，请重新用鼠标拖动框选。', flush=True)
            elif key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt('已取消框选取料区 ROI')
    finally:
        cv2.destroyWindow(title)


def flush_stdin():
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError):
        pass


def wait_enter(prompt):
    while True:
        flush_stdin()
        ans = input(prompt + '（Enter 确认，q 退出）\n').strip().lower()
        if ans == 'q':
            raise KeyboardInterrupt('用户退出')
        if not ans:
            return
        print('请仅按 Enter。', flush=True)


def _preview_current_observe(vision):
    """机械臂已锁定时，先开实时相机预览让用户确认当前视野：Enter 沿用 / m 重摆 / q 退出。"""
    title = 'Current Observe Preview - Enter keep / m adjust / q quit'
    print('已打开实时相机预览：请查看当前画面（2 个标签与取料区是否都在视野内）。', flush=True)
    print('  在画面或终端按 Enter = 直接沿用当前位置；按 m = 松电手动重摆观察位；按 q = 退出。', flush=True)
    flush_stdin()
    with camera(vision) as cap:
        while True:
            frame = frame_from(cap, vision)
            found = detect_tags(frame, DEFAULT_TAG_DICT)
            status = 'IDs={} | Enter=Keep  m=Adjust  q=Quit'.format(sorted(found.keys()))
            show_large(title, draw_overlay(frame, tags_found=found, status_text=status))
            key = cv2.waitKey(1) & 0xff
            choice = None
            if key in (10, 13):
                choice = 'keep'
            elif key in (ord('m'), ord('M')):
                choice = 'move'
            elif key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt('用户退出')
            if choice is None and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise KeyboardInterrupt('终端关闭')
                text = line.strip().lower()
                if text == 'q':
                    raise KeyboardInterrupt('用户退出')
                elif text == 'm':
                    choice = 'move'
                elif not text:
                    choice = 'keep'
            if choice is not None:
                cv2.destroyAllWindows()
                return choice == 'keep'


def record_observe_and_tags(robot, cfg, data):
    vision = cfg['vision']
    enabled = robot.mc.is_all_servo_enable()
    use_current = False
    if enabled == 1 and not data.get('needs_lock', False):
        use_current = _preview_current_observe(vision)

    if use_current:
        pose = robot.snapshot()
        print('已读取当前观察位：coords={}'.format(pose['coords']), flush=True)
    else:
        print('请扶稳机械臂，3 秒倒计时后松电，拖动到观察位...', flush=True)
        release_for_teaching(robot.mc, undamped=True)
        data['needs_lock'] = True
        save_setup(data)
        pose = _drag_observe_preview(robot, vision)
        data['observe'] = pose
        save_setup(data)
        lock_and_go_observe(robot, cfg, data)

    # 在锁定的观察位连续采样 12 帧，记录两个基准 AprilTag 的参考角点
    print('正在观察位检测 2 个基准 AprilTag（{}）...'.format(DEFAULT_TAG_DICT), flush=True)
    samples = []
    chosen_ids = None
    with camera(vision) as cap:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and len(samples) < 12:
            frame = frame_from(cap, vision)
            found = detect_tags(frame, DEFAULT_TAG_DICT)
            if len(found) == 2:
                ids_now = sorted(found.keys())
                if chosen_ids is None:
                    chosen_ids = ids_now
                if ids_now == chosen_ids:
                    samples.append(np.vstack([found[i] for i in chosen_ids]))
            view = draw_overlay(frame, tags_found=found,
                                status_text='Locking 2 tags: {}/12 (IDs={})'.format(len(samples), sorted(found.keys())))
            show_large('Stage2 Tag Check', view)
            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                raise KeyboardInterrupt('用户退出')
        cv2.destroyAllWindows()

    if len(samples) < 12 or chosen_ids is None:
        raise RuntimeError('未能稳定识别到恰好 2 个 AprilTag，请检查两个标签是否完整入镜、留有白边且不反光')

    ref_corners = np.median(np.array(samples), axis=0)
    data['observe'] = pose
    data['tag_dict'] = DEFAULT_TAG_DICT
    data['tag_ids'] = chosen_ids
    data['ref_corners'] = ref_corners.tolist()
    data['frame_shape'] = [vision['height'], vision['width']]
    save_setup(data)
    print('观察位与基准标签已记录！基准 ID = {}'.format(chosen_ids), flush=True)


def _drag_observe_preview(robot, vision):
    title = 'Observe Pose - Make 2 tags visible, Enter record / q quit'
    with camera(vision) as cap:
        print('已打开相机预览：确保 2 个 AprilTag 和整个取料区入镜后，按 Enter 记录观察位。', flush=True)
        while True:
            frame = frame_from(cap, vision)
            found = detect_tags(frame, DEFAULT_TAG_DICT)
            ready = (len(found) == 2)
            text = 'READY (IDs={}) - Enter to record'.format(sorted(found.keys())) if ready else 'Need 2 tags visible (now {})'.format(len(found))
            show_large(title, draw_overlay(frame, tags_found=found, status_text=text))
            key = cv2.waitKey(1) & 0xff
            pressed_enter = key in (10, 13)
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line or line.strip().lower() == 'q':
                    raise KeyboardInterrupt('用户退出')
                pressed_enter = pressed_enter or not line.strip()
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt('用户退出')
            if pressed_enter:
                if not ready:
                    print('当前只看到 {} 个标签，请调整到恰好看到 2 个标签再按 Enter。'.format(len(found)), flush=True)
                    continue
                try:
                    pose = robot.snapshot_teaching_once()
                    cv2.destroyAllWindows()
                    return pose
                except (ValueError, RuntimeError) as err:
                    print('未记录：{}；扶稳再按 Enter。'.format(err), flush=True)


def setup_roi_and_red_hsv(cfg, data):
    vision = cfg['vision']
    print('\n=== 框选取料区 ROI ===', flush=True)
    print('请用鼠标左键在画面里拖动框出中央白色取料区（避开红色仓库盒），按 Enter 或空格确认，按 c 清空重画，按 q 退出。', flush=True)
    with camera(vision) as cap:
        frame = frame_from(cap, vision)
        found = detect_tags(frame, data['tag_dict'])
        annotated = draw_overlay(frame, tags_found=found, status_text='Drag ROI, Enter/Space=OK, c=Clear, q=Quit')
    big_ann = cv2.resize(annotated, (int(annotated.shape[1] * DISPLAY_SCALE), int(annotated.shape[0] * DISPLAY_SCALE)))
    big_roi = _select_roi_zh(big_ann, 'Select Red Pickup ROI (Enter/Space confirm, c clear)')
    roi = [int(round(v / DISPLAY_SCALE)) for v in big_roi]
    data['roi'] = roi
    save_setup(data)
    print('取料区 ROI 已保存：{}'.format(roi), flush=True)

    print('\n=== 红色小方块取色（HSV） ===', flush=True)
    print('请把红方块（纯红面朝上）放在刚才框选的取料区内。', flush=True)
    print('在预览窗口用鼠标左键点击红块顶面 3~5 下 -> 按 a 自动生成阈值 -> 看 HSV mask 干净后按 s 保存！', flush=True)
    picker_vision = dict(vision, roi=roi, hsv={'red': data['red_ranges']} if data.get('red_ranges') else {})
    ranges = color_picker(picker_vision, 'red')
    cv2.destroyAllWindows()
    if ranges is None:
        raise KeyboardInterrupt('未保存红色 HSV，已退出')
    data['red_ranges'] = ranges

    # 自动测量当前红块面积，省去手工填面积范围
    areas = []
    with camera(vision) as cap:
        for _ in range(10):
            frame = frame_from(cap, vision)
            cubes = detect_red_cubes(frame, roi, ranges, area_bounds=(100, 30000))
            usable = [c for c in cubes if c['usable']]
            if len(usable) == 1:
                areas.append(usable[0]['area'])
    if areas:
        med_area = float(np.median(areas))
        bounds = [max(200, int(med_area * 0.35)), max(1500, int(med_area * 2.6))]
        print('实测红块面积约 {:.0f} px²，自动设置有效面积范围：{}'.format(med_area, bounds), flush=True)
    else:
        bounds = [250, 15000]
        print('未检测到单个红块，使用默认有效面积范围：{}'.format(bounds), flush=True)
    data['area_bounds'] = bounds
    save_setup(data)
    print('红色 HSV 已保存：{}'.format(ranges), flush=True)


def record_red_bin_pose(robot, cfg, data):
    print('\n=== 示教红色仓库放置位 ===', flush=True)
    wait_enter('请扶稳机械臂，按 Enter 开始 3 秒松电倒计时')
    release_for_teaching(robot.mc, undamped=True)
    data['needs_lock'] = True
    save_setup(data)
    while True:
        wait_enter('请拖动吸嘴到红色仓库正上方（留出带着 30mm 方块越过 60mm 盒沿的高度）')
        try:
            pose = robot.snapshot(teaching=True)
            compare_frame_state(data['observe']['frame_state'], pose['frame_state'])
            data['place_red'] = pose
            save_setup(data)
            print('红色仓库放置位已保存：coords={}'.format(pose['coords']), flush=True)
            break
        except (ValueError, RuntimeError) as err:
            print('未记录：{}；扶稳再按 Enter。'.format(err), flush=True)
    lock_and_go_observe(robot, cfg, data)


def capture_point_pixel(vision, data, name, hint):
    title = 'Calib {} - Place red cube, hands off, Enter to capture'.format(name)
    tag_ids = data['tag_ids']
    ref_corners = data['ref_corners']
    roi = data['roi']
    red_ranges = data['red_ranges']
    area_bounds = data.get('area_bounds', [250, 15000])

    print('\n--- 采集 {}/5：{} ---'.format(name, hint), flush=True)
    print('请把红方块（纯红面朝上）摆到 {}，手移出画面，看到绿框稳定框住红块且 2 个蓝框标签都在后，按 Enter 记录像素。'.format(hint), flush=True)

    with camera(vision) as cap:
        while True:
            frame = frame_from(cap, vision)
            stacked, found = detect_tags(frame, data['tag_dict'], required_ids=tag_ids)
            cubes = detect_red_cubes(frame, roi, red_ranges, area_bounds=area_bounds)
            usable = [c for c in cubes if c['usable']]

            status = ''
            ready = False
            if stacked is None:
                status = '{} - Need tags {} (now {})'.format(name, tag_ids, sorted(found.keys()))
            elif len(usable) != 1:
                status = '{} - Need 1 red cube in ROI (now {})'.format(name, len(usable))
            else:
                try:
                    px_reg, err, shift = register_pixel(stacked, ref_corners, usable[0]['pixel'])
                    ready = True
                    status = '{} READY! px=({:.1f},{:.1f}) shift={:.1f}px - Enter'.format(
                        name, px_reg[0], px_reg[1], shift)
                except ValueError as e:
                    status = '{} - {}'.format(name, e)

            show_large(title, draw_overlay(frame, setup_data=data, tags_found=found, cubes=cubes, status_text=status))
            key = cv2.waitKey(1) & 0xff
            pressed_enter = key in (10, 13)
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line or line.strip().lower() == 'q':
                    raise KeyboardInterrupt('用户退出')
                pressed_enter = pressed_enter or not line.strip()
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt('用户退出')
            if pressed_enter:
                if not ready:
                    print('尚未满足采集条件：{}'.format(status), flush=True)
                    continue
                # 连续平均 10 帧提高像素精度
                regs = []
                raws = []
                for _ in range(10):
                    f = frame_from(cap, vision)
                    st, _ = detect_tags(f, data['tag_dict'], required_ids=tag_ids)
                    cs = [c for c in detect_red_cubes(f, roi, red_ranges, area_bounds=area_bounds) if c['usable']]
                    if st is not None and len(cs) == 1:
                        r, _, _ = register_pixel(st, ref_corners, cs[0]['pixel'])
                        regs.append(r)
                        raws.append(cs[0]['pixel'])
                if len(regs) < 7:
                    print('采样期间画面抖动或丢帧，请手移开后重新按 Enter。', flush=True)
                    continue
                px_reg_med = np.median(np.array(regs), axis=0).tolist()
                px_raw_med = np.median(np.array(raws), axis=0).tolist()
                cv2.destroyAllWindows()
                print('{} 像素已记录：配准后=({:.2f}, {:.2f})'.format(name, px_reg_med[0], px_reg_med[1]), flush=True)
                return px_reg_med, px_raw_med


def calibrate_five_points(robot, cfg, data, resume=False):
    vision = cfg['vision']
    points = data.setdefault('points', {})
    if not resume:
        points.clear()
        save_setup(data)

    ref_contact = None
    for n in [p[0] for p in CALIB_POINTS]:
        if n in points and 'pose' in points[n]:
            ref_contact = points[n]['pose']
            break

    for name, hint in CALIB_POINTS:
        if resume and name in points and 'px_reg' in points[name] and 'pose' in points[name]:
            print('跳过已完成的 {}。'.format(name), flush=True)
            continue
        lock_and_go_observe(robot, cfg, data)
        px_reg, px_raw = capture_point_pixel(vision, data, name, hint)

        wait_enter('{} 像素已记好。请保持红方块绝对不动，扶稳机械臂后按 Enter 开始松电'.format(name))
        release_for_teaching(robot.mc, undamped=True)
        data['needs_lock'] = True
        save_setup(data)

        while True:
            wait_enter('{}：轻扶机械臂，让吸泵筒竖直、吸嘴中心轻贴红方块顶面中心'.format(name))
            try:
                pose = robot.snapshot(teaching=True)
                compare_frame_state(data['observe']['frame_state'], pose['frame_state'])
                if not vector(pose['coords'], 6) or not vector(pose['angles'], 6):
                    raise ValueError('坐标或关节角无效')
                over = [
                    'J{}={:.1f}°(限位±{:.0f}°)'.format(i + 1, a, lim)
                    for i, (a, lim) in enumerate(zip(pose['angles'], JOINT_LIMITS))
                    if abs(a) > lim - 2.0
                ]
                if over:
                    raise ValueError('关节接近或超过限位：{}；锁定后控制器会拒绝回位，请把方块略微远离底座或调整臂姿'.format('、'.join(over)))
                if ref_contact is not None:
                    dz = abs(pose['coords'][2] - ref_contact['coords'][2])
                    da = angle_error(pose['coords'][3:], ref_contact['coords'][3:])
                    if dz > 5.0:
                        print('提示：本次接触高度与首点相差 {:.1f} mm（超过 5 mm），请确认贴在方块顶面且没压斜！'.format(dz), flush=True)
                    if da > 6.0:
                        print('提示：本次吸泵姿态与首点相差 {:.1f}°，尽量保持吸泵筒竖直。'.format(da), flush=True)
                else:
                    ref_contact = pose
                points[name] = {
                    'px_reg': [round(v, 2) for v in px_reg],
                    'px_raw': [round(v, 2) for v in px_raw],
                    'pose': pose,
                    'recorded_at': time.time(),
                }
                save_setup(data)
                print('{} 吸附坐标已保存：coords={}'.format(name, pose['coords']), flush=True)
                break
            except (ValueError, RuntimeError) as err:
                print('未记录：{}；扶稳再按 Enter。'.format(err), flush=True)

    lock_and_go_observe(robot, cfg, data)
    refit_and_print(data)


def refit_and_print(data):
    existing_offset = None
    if MODEL_FILE.exists():
        try:
            existing_offset = load_model().get('offset_mm')
        except Exception:
            pass
    model = fit_planar_model(data, existing_offset=existing_offset)
    save_model(model)
    print('\n================ 5 点平面标定结果 ================', flush=True)
    print('平均误差 = {:.2f} mm | 最大误差 = {:.2f} mm'.format(model['mean_error_mm'], model['max_error_mm']), flush=True)
    print('统一吸附高度 Z = {:.2f} mm（5点 Z 极差 {:.2f} mm）'.format(model['grasp_z_mm'], model['z_range_mm']), flush=True)
    print('统一吸附姿态 RPY = {}'.format(model['ref_rpy']), flush=True)
    for row in model['errors']:
        print('  {}：实测XY={}  预测XY={}  误差={:.2f} mm'.format(
            row['name'], row['actual_xy'], row['pred_xy'], row['error_mm']), flush=True)
    print('标定模型已保存到：{}'.format(MODEL_FILE.relative_to(ROOT)), flush=True)
    if model['max_error_mm'] > 3.5:
        print('提示：最大拟合误差 > 3.5 mm，建议先用 --hover 检查，必要时重采误差最大的点。', flush=True)
    print('\n下一步推荐先空载验证对准（不启泵）：', flush=True)
    print('  DISPLAY=:0 python3 stage2_red_run.py --hover', flush=True)
    print('确认每次都精准停在红块正上方后，再运行正式自动分拣：', flush=True)
    print('  DISPLAY=:0 python3 stage2_red_run.py', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='从中断处继续采集未完成的标定点')
    parser.add_argument('--only-vision', action='store_true', help='只重做 ROI 框选和红色取色')
    parser.add_argument('--only-place', action='store_true', help='只重录红色仓库放置位')
    parser.add_argument('--only-calib', action='store_true', help='只重采 5 个标定点并重新拟合')
    parser.add_argument('--refit', action='store_true', help='不移动机械臂，直接用已存的 5 个点重新拟合模型')
    args = parser.parse_args()

    cfg = load_robot_cfg(use_pump=False)
    data = load_setup()

    if args.refit:
        refit_and_print(data)
        return

    if not sys.stdin.isatty():
        raise ValueError('请在交互终端运行本命令')
    if not args.only_place:
        require_display()

    require_no_hold()
    robot = Robot(cfg)
    try:
        if args.only_vision:
            if 'observe' not in data:
                raise ValueError('请先完成完整示教（缺少观察位）')
            lock_and_go_observe(robot, cfg, data)
            setup_roi_and_red_hsv(cfg, data)
            return
        if args.only_place:
            if 'observe' not in data:
                raise ValueError('请先完成完整示教（缺少观察位）')
            record_red_bin_pose(robot, cfg, data)
            return
        if args.only_calib:
            for k in ('observe', 'roi', 'red_ranges', 'ref_corners'):
                if k not in data:
                    raise ValueError('缺少 {}，请不加 --only-calib 运行完整示教'.format(k))
            calibrate_five_points(robot, cfg, data, resume=args.resume)
            return

        # 完整流程（或 --resume 断点续采）
        if not args.resume or 'observe' not in data or 'ref_corners' not in data:
            record_observe_and_tags(robot, cfg, data)
        if not args.resume or 'roi' not in data or 'red_ranges' not in data:
            lock_and_go_observe(robot, cfg, data)
            setup_roi_and_red_hsv(cfg, data)
        if not args.resume or 'place_red' not in data:
            record_red_bin_pose(robot, cfg, data)
        calibrate_five_points(robot, cfg, data, resume=args.resume)
    finally:
        cv2.destroyAllWindows()
        robot.close()


if __name__ == '__main__':
    try:
        with (ROOT / '.small_sort.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('已有其他机械臂控制程序正在运行，请先退出')
            main()
    except KeyboardInterrupt:
        print('\n用户退出。若刚执行完松电，请继续扶稳机械臂。', flush=True)
        sys.exit(130)
    except Exception as error:
        print('示教中止：{}'.format(error), file=sys.stderr, flush=True)
        sys.exit(1)
