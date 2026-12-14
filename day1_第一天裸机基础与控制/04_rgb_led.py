#!/usr/bin/env python3
"""Day 1 上午 - 实操 04：控制末端 Atom RGB 变色灯（七彩流水 + 红蓝闪烁 + 红色心跳呼吸灯）。

说明：
  myCobot 280 Pi 串口协议仅提供整块灯板统一变色的 set_color(r, g, b)，
  不支持单独点亮 5×5 点阵中某几颗灯珠来画静态“爱心”图案（强行刷 Atom 固件会覆盖机械臂控制程序）。
  因此这里用“红色心跳呼吸灯”模拟爱心律动；如果想展示“爱心”，下午的 02_xyz_square.py --heart
  可以让机械臂亮粉红灯并在空中画出一颗立体爱心！
"""
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000

RAINBOW = [
    ('红色', (255, 0, 0)),
    ('橙色', (255, 100, 0)),
    ('黄色', (255, 255, 0)),
    ('绿色', (0, 255, 0)),
    ('青色', (0, 255, 255)),
    ('蓝色', (0, 0, 255)),
    ('紫色', (180, 0, 255)),
]


def heartbeat(mc, beats=4):
    """用红/粉红亮度渐变模拟“咚-咚...停顿”的心跳呼吸效果。"""
    print('\n=== 3. 红色心跳呼吸灯（{} 次心跳） ==='.format(beats))
    for b in range(1, beats + 1):
        print('  心跳第 {} 次（咚-咚）...'.format(b))
        # 第一跳（强）
        for v in (40, 120, 255, 160, 50):
            mc.set_color(v, 0, v // 6)
            time.sleep(0.06)
        time.sleep(0.08)
        # 第二跳（稍柔）
        for v in (60, 180, 220, 120, 40, 10):
            mc.set_color(v, 0, v // 5)
            time.sleep(0.07)
        time.sleep(0.45)


def main():
    mc = MyCobot280(PORT, BAUD)
    try:
        print('=== 1. 七彩变色流水灯（循环 2 轮） ===')
        for round_idx in range(1, 3):
            print('第 {} 轮：'.format(round_idx))
            for name, (r, g, b) in RAINBOW:
                print('  点亮 {} RGB=({}, {}, {})'.format(name, r, g, b))
                mc.set_color(r, g, b)
                time.sleep(0.5)

        print('\n=== 2. 红蓝警报闪烁（4 次） ===')
        for _ in range(4):
            mc.set_color(255, 0, 0)
            time.sleep(0.25)
            mc.set_color(0, 0, 255)
            time.sleep(0.25)

        heartbeat(mc, beats=4)

        mc.set_color(0, 255, 0)
        print('\nRGB 变色灯演示完成！当前保持绿灯就绪。')
    except KeyboardInterrupt:
        print('\n用户中断演示。')
    finally:
        mc.close()


if __name__ == '__main__':
    main()
