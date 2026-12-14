#!/usr/bin/env python3
"""Day 1 上午 - 实操 02：使能全部舵机（锁定当前位置，不上旧目标、不回零）。

用法：
  python3 02_focus_servos.py
"""
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000


def main():
    mc = MyCobot280(PORT, BAUD)
    try:
        print('=== 使能全部舵机（锁定当前姿态） ===')
        print('请继续扶稳机械臂，2 秒后锁定全部舵机...')
        for sec in (2, 1):
            print('{}...'.format(sec), flush=True)
            time.sleep(1)

        result = mc.focus_all_servos()
        time.sleep(0.5)
        enabled = mc.is_all_servo_enable()
        mc.set_color(0, 255, 0)  # 绿灯：已锁定就绪

        print('锁定指令返回={}，舵机使能状态={}'.format(result, enabled))
        print('当前关节角 (J1~J6)：', mc.get_angles())
        print('当前末端坐标 (XYZRPY)：', mc.get_coords())
        print('\n舵机已使能（绿灯）！请先轻试确认机械臂能自行稳住，再慢慢移开双手。')
    except KeyboardInterrupt:
        print('\n用户取消操作，请继续扶稳机械臂。')
    finally:
        mc.close()


if __name__ == '__main__':
    main()
