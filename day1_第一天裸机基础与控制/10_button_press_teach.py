#!/usr/bin/env python3
"""Day 1 - 实操 10：无视觉定点模仿按按钮 —— 示教命令（按 Enter 记待机位和按钮按下位）。

用法：
  python3 10_button_press_teach.py                # 示教单按钮（待机位 + 按钮1按下位）
  python3 10_button_press_teach.py --two-buttons  # 示教双按钮（待机位 + 按钮1 + 按钮2）
"""
import argparse
import json
import pathlib
import sys
import termios
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000
DATA_FILE = pathlib.Path(__file__).resolve().parent / 'button_positions.json'


def flush_stdin():
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError):
        pass


def read_stable_pose(mc):
    """读取有效关节角和坐标，确认手扶稳定后返回。"""
    for _ in range(15):
        angles = mc.get_angles()
        coords = mc.get_coords()
        if (isinstance(angles, list) and len(angles) == 6 and
                isinstance(coords, list) and len(coords) == 6):
            return {'angles': angles, 'coords': coords}
        time.sleep(0.15)
    raise RuntimeError('无法读到有效关节角/坐标，请保持手稳后重试')


def record_step(mc, prompt):
    while True:
        flush_stdin()
        ans = input(prompt + '（按 Enter 记录，q 退出）\n').strip().lower()
        if ans == 'q':
            raise KeyboardInterrupt('用户退出')
        if ans:
            print('请直接按 Enter。')
            continue
        try:
            pose = read_stable_pose(mc)
            print('  已记录 angles = {}'.format(pose['angles']))
            print('  已记录 coords = {}'.format(pose['coords']))
            return pose
        except RuntimeError as err:
            print('  未记录：{}，请扶稳再按 Enter。'.format(err))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--two-buttons', action='store_true', help='连续示教两个按钮（按钮1 + 按钮2）')
    args = parser.parse_args()

    mc = MyCobot280(PORT, BAUD)
    try:
        print('请双手扶稳机械臂前臂与末端，3 秒后松电以便手动拖动示教...')
        for sec in (3, 2, 1):
            print('{}...'.format(sec), flush=True)
            time.sleep(1)
        mc.release_all_servos(1)
        mc.set_color(255, 180, 0)  # 黄灯：松电示教中
        print('已松电！请全程扶稳机械臂。\n')

        standby = record_step(mc, '1) 待机安全位：拖动机械臂到按钮上方较远的安全位置')
        buttons = {}
        buttons['button1'] = record_step(mc, '2) 按钮 1 按下位：拖动末端轻轻压下按钮 1（刚好触发按钮即可，勿猛压）')
        if args.two_buttons:
            buttons['button2'] = record_step(mc, '3) 按钮 2 按下位：拖动末端轻轻压下按钮 2（刚好触发按钮即可，勿猛压）')

        payload = {
            'standby': standby,
            'buttons': buttons,
            'needs_lock': True,
            'recorded_at': time.time(),
        }
        DATA_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('\n示教位置已保存到：{}'.format(DATA_FILE))
        print('下一步保持扶稳机械臂，运行执行命令：')
        print('  python3 11_button_press_run.py')
    except KeyboardInterrupt:
        print('\n用户退出示教。请继续扶稳机械臂。')
        sys.exit(130)
    finally:
        mc.close()
        print('串口已关闭（舵机仍为松电状态，请继续扶稳直到运行 11_button_press_run.py 完成锁定）。')


if __name__ == '__main__':
    main()
