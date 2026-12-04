#!/usr/bin/env python3
"""阶段二执行（红色小方块自由移动分拣）：预览 / 上方试走(--hover) / 自动循环吸取入红仓。"""
import pathlib as _pathlib, sys as _sys
_ROOT = str(_pathlib.Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.append(_ROOT)

import argparse
import fcntl
import math
import sys
import time

import cv2
import numpy as np

from cube_pick.button_routes import observe_step
from cube_pick.frame_guard import compare_frame_state
from cube_pick.guided_routes import check_route, execute_steps, move
from cube_pick.hardware import Pump, Robot, validate_pump
from cube_pick.settings import ROOT, read_json
from cube_pick.small_session import HeldPump, require_no_hold
from cube_pick.small_site import HOLD
from cube_pick.small_vision import camera, frame_from, require_display
from stage2_red_common import (MODEL_FILE, detect_red_cubes, detect_tags, draw_overlay,
                               load_model, load_robot_cfg, load_setup, lock_and_go_observe,
                               predict_contact, register_pixel, safe_hover_z, save_model,
                               show_large)


def build_red_route(cfg, setup_data, contact, use_pump=True, lift_mm=30.0):
    observe = setup_data['observe']
    hover = list(contact)
    hover[2] = safe_hover_z(contact[2], lift_mm)

    above = dict(move('到红块正上方 (+{:.0f}mm)'.format(lift_mm), hover),
                 arrival={'kind': 'clearance', 'surface_z': contact[2]})
    back = observe_step(observe)

    if not use_pump:
        steps = [
            above,
            {'action': 'wait', 'label': '在红块正上方停留 2 秒供肉眼验收对准', 'seconds': 2.0},
            back,
        ]
    else:
        place_red = setup_data.get('place_red')
        if place_red is None:
            raise ValueError('尚未示教红色仓库放置位，请运行 stage2_red_setup.py --only-place')
        compare_frame_state(observe['frame_state'], place_red['frame_state'])
        descent = dict(move('低速下降到红块顶面吸附位', contact),
                       arrival={'kind': 'suction_contact'})
        retreat = dict(above, label='保持吸气，竖直抬到方块上方')
        carry_observe = dict(back, label='保持吸气，带方块按关节角回观察位')
        to_bin = {'action': 'joint', 'label': '按示教关节角到红色仓库正上方', 'pose': place_red}
        steps = [
            above,
            descent,
            {'action': 'pump_on', 'label': '启动吸泵吸附红块'},
            retreat,
            carry_observe,
            {'action': 'wait', 'label': '观察位保持吸气 0.5 秒', 'seconds': 0.5},
            to_bin,
            {'action': 'release', 'label': '在红色仓库正上方停泵泄气放置'},
            back,
        ]
    check_route(cfg, [back] + steps)
    return steps


def acquire_stable_red(cap, vision, setup_data, model, gui=True, stable_sec=1.2, min_frames=6,
                       last_picked_px=None, title='Stage2 Red Sort (q quit)'):
    """持续监控画面，等待基准标签与红块稳定出现后返回 (px_reg, contact, shift_px)。"""
    tag_ids = setup_data['tag_ids']
    ref_corners = setup_data['ref_corners']
    roi = setup_data['roi']
    red_ranges = setup_data['red_ranges']
    area_bounds = setup_data.get('area_bounds', [250, 15000])

    anchor = None
    since = None
    samples = []
    shifts = []
    warned_same = False

    # 刚回观察位时丢弃前 4 帧避免运动模糊
    for _ in range(4):
        frame_from(cap, vision)

    while True:
        frame = frame_from(cap, vision)
        stacked, found = detect_tags(frame, setup_data['tag_dict'], required_ids=tag_ids)
        cubes = detect_red_cubes(frame, roi, red_ranges, area_bounds=area_bounds)
        usable = [c for c in cubes if c['usable']]

        status = ''
        if stacked is None:
            anchor, since, samples, shifts = None, None, [], []
            status = 'Waiting for tags {} (seen {})'.format(tag_ids, sorted(found.keys()))
        elif not usable:
            anchor, since, samples, shifts = None, None, [], []
            warned_same = False
            status = 'Waiting for red cube in ROI...'
        else:
            target = usable[0]  # ROI 内最大合格红块
            try:
                px_reg, reproj_err, shift = register_pixel(stacked, ref_corners, target['pixel'])
                contact, dist_in, inside = predict_contact(model, px_reg)
                if not inside:
                    anchor, since, samples, shifts = None, None, [], []
                    status = 'Red cube outside calib zone ({:.0f}px) - move inside green box'.format(dist_in)
                elif last_picked_px is not None and math.dist(px_reg, last_picked_px) < 12.0:
                    anchor, since, samples, shifts = None, None, [], []
                    status = 'Same spot still has red cube! Check pickup or move cube'
                    if not warned_same:
                        print('提示：刚才吸取的原位置仍检测到红块，请确认是否未吸起；移走或重摆红块后自动继续。', flush=True)
                        warned_same = True
                else:
                    now = time.monotonic()
                    if anchor is None or math.dist(px_reg, anchor) > 3.0:
                        anchor, since, samples, shifts = px_reg, now, [px_reg], [shift]
                    else:
                        samples.append(px_reg)
                        shifts.append(shift)
                    elapsed = now - since
                    status = 'Locking red XY=({:.1f},{:.1f}) {:.1f}/{:.1f}s (shift={:.1f}px)'.format(
                        contact[0], contact[1], min(elapsed, stable_sec), stable_sec, shift)
                    if elapsed >= stable_sec and len(samples) >= min_frames:
                        med_reg = np.median(np.array(samples), axis=0).tolist()
                        med_contact, _, _ = predict_contact(model, med_reg)
                        if gui:
                            show_large(title, draw_overlay(frame, setup_data=setup_data, model=model,
                                                           tags_found=found, cubes=cubes,
                                                           status_text='GO! XY=({:.1f},{:.1f})'.format(med_contact[0], med_contact[1])))
                            cv2.waitKey(1)
                        return med_reg, med_contact, float(np.median(shifts))
            except ValueError as err:
                anchor, since, samples, shifts = None, None, [], []
                status = str(err)

        if gui:
            show_large(title, draw_overlay(frame, setup_data=setup_data, model=model,
                                           tags_found=found, cubes=cubes, status_text=status))
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt('用户退出预览')


def run_preview_only(cfg, setup_data, model):
    require_display()
    vision = cfg['vision']
    title = 'Stage2 Red Preview Only (q quit)'
    print('只读视觉预览（不连接机械臂）：移动红方块查看实时换算坐标，按 q 退出。', flush=True)
    with camera(vision) as cap:
        while True:
            frame = frame_from(cap, vision)
            stacked, found = detect_tags(frame, setup_data['tag_dict'], required_ids=setup_data['tag_ids'])
            cubes = detect_red_cubes(frame, setup_data['roi'], setup_data['red_ranges'],
                                     area_bounds=setup_data.get('area_bounds', [250, 15000]))
            usable = [c for c in cubes if c['usable']]
            if stacked is None:
                status = 'Need tags {} (now {})'.format(setup_data['tag_ids'], sorted(found.keys()))
            elif not usable:
                status = 'No red cube in ROI'
            else:
                try:
                    px_reg, err, shift = register_pixel(stacked, setup_data['ref_corners'], usable[0]['pixel'])
                    contact, dist_in, inside = predict_contact(model, px_reg)
                    status = '{} XY=({:.1f},{:.1f}) Z={:.1f} shift={:.1f}px'.format(
                        'IN' if inside else 'OUT', contact[0], contact[1], contact[2], shift)
                except ValueError as e:
                    status = str(e)
            show_large(title, draw_overlay(frame, setup_data=setup_data, model=model,
                                           tags_found=found, cubes=cubes, status_text=status))
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    cv2.destroyAllWindows()


def stop_pump_manually(cfg):
    validate_pump(cfg)
    if HOLD.exists() and read_json(HOLD)['pump'] != cfg['pump']:
        raise ValueError('当前泵配置与中断时不一致，请核对接线')
    pump = Pump(cfg)
    try:
        pump.release()
        if HOLD.exists():
            HOLD.unlink()
    finally:
        pump.close()
    print('已停泵并泄气，机械臂保持当前位置。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true', help='只开相机预览坐标换算，不移动机械臂')
    mode.add_argument('--hover', action='store_true', help='不启泵上方试走：停在红块正上方 30mm 停留 2 秒再回观察位')
    mode.add_argument('--stop-pump', action='store_true', help='中断后手接住方块，手动停泵泄气')
    mode.add_argument('--set-offset', nargs=3, type=float, metavar=('DX', 'DY', 'DZ'),
                      help='设置全局落点偏置补偿 mm（如 --set-offset 3 2 0）并保存')
    parser.add_argument('--once', action='store_true', help='只执行 1 次就退出（默认循环等待新红块）')
    parser.add_argument('--no-gui', action='store_true', help='不弹出预览窗口')
    parser.add_argument('--lift', type=float, default=30.0, help='方块上方过渡高度 mm，默认 30')
    args = parser.parse_args()

    use_pump = not (args.preview or args.hover or args.stop_pump or args.set_offset is not None)
    cfg = load_robot_cfg(use_pump=use_pump)

    if args.stop_pump:
        stop_pump_manually(cfg)
        return

    setup_data = load_setup()
    model = load_model()

    if args.set_offset is not None:
        model['offset_mm'] = [round(float(v), 2) for v in args.set_offset]
        save_model(model)
        print('全局偏置 offset_mm 已更新为 {} 并保存到 {}'.format(
            model['offset_mm'], MODEL_FILE.relative_to(ROOT)), flush=True)
        return

    if args.preview:
        run_preview_only(cfg, setup_data, model)
        return

    require_no_hold()
    if use_pump:
        validate_pump(cfg)

    gui = not args.no_gui
    if gui:
        require_display()

    vision = cfg['vision']
    title = 'Stage2 Red Hover Test (q quit)' if args.hover else 'Stage2 Red Auto Sort (q quit)'
    robot = Robot(cfg)
    try:
        lock_and_go_observe(robot, cfg, setup_data)
        with camera(vision) as cap:
            def ui_wait(seconds):
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    if gui:
                        frame = frame_from(cap, vision)
                        show_large(title, draw_overlay(frame, setup_data=setup_data, model=model,
                                                       status_text='Robot moving... (q to stop)'))
                        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                            raise KeyboardInterrupt('用户按下 q 停止')
                    else:
                        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

            robot.ui_wait = ui_wait
            print('开始{}（当前全局偏置 offset_mm={}；按 q 或 Ctrl+C 停止）'.format(
                '上方试走验证（不启泵）' if args.hover else '红块自动分拣入红仓',
                model.get('offset_mm', [0.0, 0.0, 0.0])), flush=True)

            count = 0
            last_picked_px = None
            while True:
                robot.require_observe(setup_data['observe'])
                px_reg, contact, shift = acquire_stable_red(
                    cap, vision, setup_data, model, gui=gui,
                    last_picked_px=None if args.hover else last_picked_px,
                    title=title)
                print('\n识别到稳定红块：配准像素=({:.1f}, {:.1f})  视角补偿={:.1f}px  目标吸附={}'.format(
                    px_reg[0], px_reg[1], shift, contact), flush=True)
                steps = build_red_route(cfg, setup_data, contact, use_pump=use_pump, lift_mm=args.lift)
                robot.validate_route(steps)
                execute_steps(robot, cfg, steps, use_pump=use_pump,
                              pump_factory=HeldPump if use_pump else None)
                robot.require_observe(setup_data['observe'])
                count += 1
                if args.hover:
                    print('第 {} 次上方试走完成！你可以把红块换个位置继续测试，或按 q 退出。'.format(count), flush=True)
                    if args.once:
                        break
                    # 上方试走后短暂等待，让用户有时间移动红块
                    last_px = px_reg
                    print('等待红块移动超过 15px 后再测下一点（或按 q 退出）...', flush=True)
                    while True:
                        f = frame_from(cap, vision)
                        st, fd = detect_tags(f, setup_data['tag_dict'], required_ids=setup_data['tag_ids'])
                        cs = [c for c in detect_red_cubes(f, setup_data['roi'], setup_data['red_ranges'],
                                                          area_bounds=setup_data.get('area_bounds', [250, 15000])) if c['usable']]
                        moved_far = False
                        if st is not None and cs:
                            try:
                                pr, _, _ = register_pixel(st, setup_data['ref_corners'], cs[0]['pixel'])
                                moved_far = math.dist(pr, last_px) > 15.0
                            except ValueError:
                                pass
                        if gui:
                            show_large(title, draw_overlay(f, setup_data=setup_data, model=model, tags_found=fd,
                                                           cubes=cs, status_text='Move red cube to next spot (q quit)'))
                            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                                raise KeyboardInterrupt('用户退出')
                        if moved_far:
                            break
                else:
                    last_picked_px = px_reg
                    print('第 {} 块红方块分拣动作完成！等待下一块红方块进入取料区（q 退出）。'.format(count), flush=True)
                    if args.once:
                        break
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
        print('\n用户停止。', flush=True)
        if HOLD.exists():
            print('可能仍吸着方块！请先手接住方块，再运行：python3 stage2_red_run.py --stop-pump', flush=True)
        sys.exit(130)
    except Exception as error:
        print('运行中止：{}'.format(error), file=sys.stderr, flush=True)
        if HOLD.exists():
            print('可能仍吸着方块！请先手接住方块，再运行：python3 stage2_red_run.py --stop-pump', file=sys.stderr, flush=True)
        sys.exit(1)
