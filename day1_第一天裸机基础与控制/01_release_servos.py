#!/usr/bin/env python3
"""Day 1 上午 - 实操 01：释放全部舵机（松电，用于手扶拖动示教）。

用法：
  python3 01_release_servos.py           # 默认：3秒倒计时后无阻尼松电（拖动最轻）
  python3 01_release_servos.py --damped  # 带默认阻尼松电（可对比两种手感）
"""
import argparse
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--damped', action='store_true', help='保留默认阻尼，不传 release_all_servos(1)')
    args = parser.parse_args()

    mc = MyCobot280(PORT, BAUD)
    try:
        print('=== 释放全部舵机（松电） ===')
        print('注意：松电后机械臂会失去支撑并下垂，请现在双手扶稳前臂与末端！')
        for sec in (3, 2, 1):
            print('{}...'.format(sec), flush=True)
            time.sleep(1)

        mc.stop()
        time.sleep(0.2)
        if args.damped:
            result = mc.release_all_servos()
            mode_text = '默认阻尼松电 release_all_servos()'
        else:
            result = mc.release_all_servos(1)
            mode_text = '无阻尼松电 release_all_servos(1)'

        mc.set_color(255, 180, 0)  # 黄灯：提醒当前处于松电状态
        time.sleep(0.3)
        print('已发送 {}，返回={}'.format(mode_text, result))
        print('机械臂现已松电（黄灯），请保持扶稳；摆好位置后运行 02_focus_servos.py 锁定。')
    except KeyboardInterrupt:
        print('\n用户取消操作。若已倒计时结束，请按可能已松电处理并扶稳机械臂。')
    finally:
        mc.close()


if __name__ == '__main__':
    main()
