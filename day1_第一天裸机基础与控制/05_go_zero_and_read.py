#!/usr/bin/env python3
"""Day 1 上午 - 实操 05：安全归零 + 实时读取关节角/坐标 + 松电手掰认识 J1~J6。

用法：
  python3 05_go_zero_and_read.py           # 先安全归零并打印当前关节角与坐标
  python3 05_go_zero_and_read.py --drag    # 扶稳后松电，用手轻掰各关节并实时观察 6 个角度变化
"""
import argparse
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000
SAFE_SPEED = 20  # 初始安全速度


def go_zero(mc):
    print('请确认机械臂上方无遮挡，即将以速度 {} 归零 [0, 0, 0, 0, 0, 0]...'.format(SAFE_SPEED))
    mc.set_color(0, 150, 255)  # 蓝灯表示运动中
    mc.send_angles([0, 0, 0, 0, 0, 0], SAFE_SPEED)
    time.sleep(4.0)
    mc.set_color(0, 255, 0)  # 绿灯表示到位
    print('归零完成！')
    print('当前关节角 (J1~J6)：', mc.get_angles())
    print('当前末端坐标 (XYZRPY)：', mc.get_coords())


def drag_and_observe(mc):
    print('=== 松电手掰认识 J1~J6 关节 ===')
    print('请先双手扶稳机械臂前臂与末端！3 秒后松电...')
    for sec in (3, 2, 1):
        print('{}...'.format(sec), flush=True)
        time.sleep(1)
    mc.release_all_servos(1)
    mc.set_color(255, 180, 0)  # 黄灯表示松电自由状态
    print('已松电！请依次轻轻转动各个关节，观察屏幕 J1~J6 数字变化（按 Ctrl+C 结束并重新锁定）：\n')
    try:
        while True:
            angles = mc.get_angles()
            coords = mc.get_coords()
            print('\r关节角={}   坐标={}'.format(angles, coords), end='', flush=True)
            time.sleep(0.25)
    except KeyboardInterrupt:
        print('\n\n即将锁定当前姿态，请扶稳不要松手...')
        time.sleep(1.0)
        mc.focus_all_servos()
        time.sleep(0.5)
        mc.set_color(0, 255, 0)
        print('舵机已重新锁定！确认机械臂能自行稳住后再移开双手。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drag', action='store_true', help='松电手掰模式：实时打印 J1~J6 角度')
    args = parser.parse_args()

    mc = MyCobot280(PORT, BAUD)
    try:
        if args.drag:
            drag_and_observe(mc)
        else:
            go_zero(mc)
    finally:
        mc.close()


if __name__ == '__main__':
    main()
