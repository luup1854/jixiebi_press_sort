#!/usr/bin/env python3
"""Day 1 上午 - 实操 03：远程 SSH 连接后的机械臂与系统体检（只读，不产生任何运动）。"""
import os
import shutil
import sys

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000


def main():
    print('=== 1. 系统环境检查 ===')
    print('Python 版本：', sys.version.split()[0])
    total, used, free = shutil.disk_usage('.')
    print('磁盘空间：总计 {:.1f} GB | 已用 {:.1f} GB | 可用 {:.2f} GB'.format(
        total / 1e9, used / 1e9, free / 1e9))
    print('串口 {} 存在：{}'.format(PORT, os.path.exists(PORT)))

    print('\n=== 2. 机械臂通讯体检（只读，不移动） ===')
    mc = MyCobot280(PORT, BAUD)
    try:
        print('上电状态 (is_power_on)        :', mc.is_power_on())
        print('舵机使能 (is_all_servo_enable):', mc.is_all_servo_enable())
        print('当前 6 关节角 (get_angles)    :', mc.get_angles())
        print('当前末端坐标 (get_coords)     :', mc.get_coords())
        print('\n体检完成！如果上方显示了 6 个数字，说明 SSH 与机械臂串口通讯全部正常。')
    finally:
        mc.close()


if __name__ == '__main__':
    main()
