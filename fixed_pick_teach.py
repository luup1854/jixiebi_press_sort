#!/usr/bin/env python3
"""无视觉三点示教：松电 -> 相机预览按 Enter 记观察位 -> 按 Enter 记吸取位 -> 按 Enter 记放置位。"""
import argparse
import fcntl
import math
import os
import select
import sys
import termios
import time

import cv2

from cube_pick.button_routes import observe_step
from cube_pick.frame_guard import compare_frame_state
from cube_pick.guided_routes import check_route, move
from cube_pick.hardware import Robot
from cube_pick.settings import ROOT, read_json, vector, write_json
from cube_pick.small_session import require_no_hold
from cube_pick.small_site import CONFIG, DATA
from teach_release import release_for_teaching

TEACH_FILE = DATA / 'fixed_pick_teach.json'
DEFAULT_MIN_MM = [-281.45, -281.45, -70.0]
DEFAULT_MAX_MM = [281.45, 281.45, 412.67]


def load_cfg():
    cfg = read_json(CONFIG)
    cfg['robot'] = dict(cfg['robot'], legacy_joint_observe=True)
    site = dict(cfg['site'])
    if site.get('workspace_min_mm') is None:
        site['workspace_min_mm'] = list(DEFAULT_MIN_MM)
    if site.get('workspace_max_mm') is None:
        site['workspace_max_mm'] = list(DEFAULT_MAX_MM)
    cfg['site'] = site
    return cfg


def flush_stdin():
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError):
        pass


def enter(message):
    flush_stdin()
    answer = input(message + '（Enter 记录，q 退出）\n').strip().lower()
    if answer == 'q':
        raise KeyboardInterrupt('用户退出')
    if answer:
        print('请仅按 Enter，未记录。', flush=True)
        return False
    return True


def record_observe_with_preview(robot, cfg):
    v = cfg['vision']
    cap = cv2.VideoCapture(v['camera'])
    title = '1/3 Observe Preview - Enter record / q quit'
    try:
        if not cap.isOpened():
            raise RuntimeError('相机打不开（{}）；请先关闭其他预览或取色程序'.format(v['camera']))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, v['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, v['height'])
        for _ in range(5):
            cap.read()
        print('1/3 观察位：已打开相机预览。拖动到合适观察位并扶稳后，在画面或终端按 Enter 记录（q 退出）。', flush=True)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('相机读帧失败')
            h, w = frame.shape[:2]
            cv2.line(frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 0), 1)
            cv2.line(frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 0), 1)
            cv2.putText(frame, '1/3 Observe pose - Enter to record | q to quit',
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xff
            pressed_enter = key in (10, 13)
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise KeyboardInterrupt('终端关闭')
                if line.strip().lower() == 'q':
                    raise KeyboardInterrupt('用户退出')
                pressed_enter = pressed_enter or not line.strip()
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt('用户退出预览')
            if pressed_enter:
                try:
                    pose = robot.snapshot_teaching_once()
                except (ValueError, RuntimeError) as error:
                    print('未记录：{}；请保持扶稳后再按 Enter。'.format(error), flush=True)
                    continue
                print('已记录 1/3 观察位：', flush=True)
                print('  coords = {}'.format(pose['coords']), flush=True)
                print('  angles = {}'.format(pose['angles']), flush=True)
                return pose
    finally:
        cap.release()
        cv2.destroyAllWindows()


def record_pose(robot, message, reference):
    while True:
        if not enter(message):
            continue
        try:
            pose = robot.snapshot(teaching=True)
            compare_frame_state(reference['frame_state'], pose['frame_state'])
            if not vector(pose['coords'], 6) or not vector(pose['angles'], 6):
                raise ValueError('关节角或坐标反馈无效')
            print('已记录：', flush=True)
            print('  coords = {}'.format(pose['coords']), flush=True)
            print('  angles = {}'.format(pose['angles']), flush=True)
            return pose
        except (ValueError, RuntimeError) as error:
            print('未记录：{}；保持支撑，调整后再按 Enter。'.format(error), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--damped', action='store_true', help='松电时保留默认阻尼（默认无阻尼拖动更轻）')
    args = parser.parse_args()

    if not sys.stdin.isatty() or not os.environ.get('DISPLAY'):
        raise ValueError('请在树莓派图形桌面终端运行，或加上 DISPLAY=:0 python3 fixed_pick_teach.py')

    require_no_hold()
    cfg = load_cfg()
    robot = Robot(cfg)
    try:
        print('请先扶稳机械臂前臂和末端，3 秒倒计时后松电。', flush=True)
        release_for_teaching(robot.mc, undamped=not args.damped)

        observe = record_observe_with_preview(robot, cfg)
        print('预览已关闭；请保持小方块放在吸取位置不要移动，继续扶稳机械臂。', flush=True)

        pick = record_pose(robot, '2/3 吸取位置：拖动吸嘴中心轻贴小方块上表面，不压迫', observe)
        place = record_pose(robot, '3/3 放置位置：拖动吸嘴到仓库正上方（留出带着小方块越过盒沿的高度）', observe)

        hover = list(pick['coords'])
        hover[2] = round(hover[2] + 30.0, 2)
        while hover[2] - pick['coords'][2] < 30.0:
            hover[2] = round(hover[2] + 0.1, 2)
        check_route(cfg, [
            observe_step(observe),
            move('方块上方校验', hover),
            move('吸附接触校验', pick['coords']),
            {'action': 'joint', 'pose': place, 'label': '放置位校验'},
        ])

        payload = {
            'observe': observe,
            'pick': pick,
            'place': place,
            'needs_lock': True,
            'recorded_at': time.time(),
        }
        write_json(TEACH_FILE, payload)
        print('\n三点示教已保存到：{}'.format(TEACH_FILE.relative_to(ROOT)), flush=True)
        print('下一步请保持扶稳，运行执行命令：', flush=True)
        print('  PYTHONDONTWRITEBYTECODE=1 python3 fixed_pick_run.py', flush=True)
    finally:
        robot.close()
        print('串口已关闭。舵机当前仍处于松电状态，请继续扶稳，直到执行命令完成锁定。', flush=True)


if __name__ == '__main__':
    try:
        with (ROOT / '.small_sort.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('已有其他机械臂控制程序正在运行，请先退出')
            main()
    except KeyboardInterrupt:
        print('\n用户退出。若仍处于松电状态，请持续扶稳机械臂。', flush=True)
        sys.exit(130)
    except Exception as error:
        print('示教中止：{}'.format(error), file=sys.stderr, flush=True)
        sys.exit(1)
