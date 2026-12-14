#!/usr/bin/env python3
"""Day 1 - 实操 11：无视觉定点模仿按按钮 —— 执行命令。

流程：自动锁定 -> 回待机位 -> 按钮正上方(+30mm) -> 低速按下(亮绿灯停0.5s) -> 竖直抬起 -> 回待机位。
支持单按钮与双按钮（--two-buttons 示教结果），以及单按钮连按（--repeat N）。

用法：
  python3 11_button_press_run.py              # 默认：按顺序把已示教的按钮各按 1 次
  python3 11_button_press_run.py --repeat 2   # 每个按钮连续按 2 次
"""
import argparse
import json
import pathlib
import sys
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000
DATA_FILE = pathlib.Path(__file__).resolve().parent / 'button_positions.json'


def countdown(seconds, message):
    print(message + '（Ctrl+C 取消）', flush=True)
    for sec in range(seconds, 0, -1):
        print('{}...'.format(sec), flush=True)
        time.sleep(1)


def wait_until_stopped(mc, timeout=15.0):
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


def press_one_button(mc, name, pose, standby, repeat=1, lift_mm=30.0):
    above_coords = list(pose['coords'])
    above_coords[2] = round(above_coords[2] + lift_mm, 1)

    print('\n=== 执行按压：{}（共 {} 次） ==='.format(name, repeat))
    for i in range(1, repeat + 1):
        print('  [{}/{}] 1. 移动到按钮正上方 (+{:.0f}mm)：{}'.format(i, repeat, lift_mm, above_coords[:3]))
        mc.set_color(0, 160, 255)  # 蓝灯：接近中
        mc.send_coords(above_coords, 18, 1)
        wait_until_stopped(mc)

        print('  [{}/{}] 2. 低速下降按压按钮（按示教关节角精准落点）...'.format(i, repeat))
        mc.send_angles(pose['angles'], 10)
        wait_until_stopped(mc)

        # 按下到位：亮绿灯停留 0.5 秒
        mc.set_color(0, 255, 0)
        print('  [{}/{}] 3. 已按下！绿灯保持 0.5 秒'.format(i, repeat))
        time.sleep(0.5)

        print('  [{}/{}] 4. 竖直抬起离开按钮...'.format(i, repeat))
        mc.set_color(0, 160, 255)
        mc.send_coords(above_coords, 18, 1)
        wait_until_stopped(mc)

    print('  5. 返回待机安全位...')
    mc.send_angles(standby['angles'], 20)
    wait_until_stopped(mc)
    mc.set_color(0, 255, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', type=int, default=1, help='每个按钮连续按压次数（默认 1）')
    parser.add_argument('--lift', type=float, default=30.0, help='按钮上方安全过渡高度 mm（默认 30）')
    args = parser.parse_args()

    if not DATA_FILE.exists():
        raise ValueError('未找到示教文件 {}，请先运行 python3 10_button_press_teach.py'.format(DATA_FILE.name))

    data = json.loads(DATA_FILE.read_text(encoding='utf-8'))
    standby = data['standby']
    buttons = data.get('buttons') or {'button1': data['button']}

    mc = MyCobot280(PORT, BAUD)
    try:
        # 示教后首次运行先倒计时锁定
        if data.get('needs_lock', False) or mc.is_all_servo_enable() == 0:
            countdown(3, '请继续扶稳机械臂，即将锁定当前位置')
            mc.focus_all_servos()
            time.sleep(0.6)
            data['needs_lock'] = False
            DATA_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
            countdown(3, '舵机已锁定！请确认能自行稳住后移开双手，即将回到待机位')
        else:
            countdown(2, '请确认周围无障碍并移开双手，即将开始按压动作')

        print('回到待机安全位...')
        mc.set_color(0, 160, 255)
        mc.send_angles(standby['angles'], 20)
        wait_until_stopped(mc)

        for name, pose in buttons.items():
            press_one_button(mc, name, pose, standby, repeat=args.repeat, lift_mm=args.lift)

        print('\n全部定点按压动作完成，已回到待机位！')
    except KeyboardInterrupt:
        mc.stop()
        print('\n用户中断，已停止机械臂。')
        sys.exit(130)
    finally:
        mc.close()


if __name__ == '__main__':
    main()
