#!/usr/bin/env python3
"""Day 1 - 实操 08：认识基座 XYZ 坐标系（+X/+Y/+Z 三轴方向演示）+ 空中画爱心（send_coords）。

用法：
  python3 08_xyz_axes_and_heart.py          # 默认：依次沿 +X、+Y、+Z 各走 30mm，肉眼辨认三轴正方向
  python3 08_xyz_axes_and_heart.py --heart  # 趣味拓展：亮粉红灯在空中画一颗爱心
"""
import argparse
import math
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000

# 非奇异悬空起始姿态（避免在 [0,0,0,0,0,0] 奇异点直接发 send_coords）
START_ANGLES = [0, -15, -55, -20, 0, 0]


def go_start(mc):
    print('先移动到悬空安全起始点（远离桌面、避开奇异点）...')
    mc.set_color(0, 180, 255)
    mc.send_angles(START_ANGLES, 25)
    time.sleep(3.5)
    coords = mc.get_coords()
    if not isinstance(coords, list) or len(coords) != 6:
        raise RuntimeError('读取起始坐标失败：{}'.format(coords))
    print('起始坐标 [X, Y, Z, Rx, Ry, Rz] = {}'.format(coords))
    return coords


def demo_axes(mc, start, step_mm=30.0):
    print('\n=== 肉眼认识基座 XYZ 正方向（步长 {:.0f} mm，直线插补 mode=1） ==='.format(step_mm))
    tests = [
        (0, '+X（红轴）：正前方，远离底座', (255, 0, 0)),
        (1, '+Y（绿轴）：机械臂自己的左手边', (0, 255, 0)),
        (2, '+Z（蓝轴）：竖直向上，离开桌面', (0, 120, 255)),
    ]
    for idx, desc, color in tests:
        target = list(start)
        target[idx] = round(start[idx] + step_mm, 1)
        print('\n即将移动：{} -> 目标={}'.format(desc, target[:3]))
        mc.set_color(*color)
        mc.send_coords(target, 20, 1)
        time.sleep(2.5)
        print('  实际反馈：', mc.get_coords())

        print('  返回起始点...')
        mc.send_coords(start, 20, 1)
        time.sleep(2.5)


def demo_heart(mc, start, scale=1.8, steps=24):
    """用经典心形参数方程，在水平悬空平面亮粉红灯画出一颗爱心。"""
    print('\n=== 空中画爱心（约 {:.0f}mm × {:.0f}mm，末端亮粉红灯） ==='.format(32 * scale, 29 * scale))
    x0, y0, z0, rx, ry, rz = start
    mc.set_color(255, 30, 120)
    # 起点 t=0 时心形方程对应 (0, 5*scale)，做居中平移让起点平滑落回 start
    for i in range(steps + 1):
        t = 2.0 * math.pi * i / steps
        hx = 16.0 * (math.sin(t) ** 3)
        hy = 13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t)
        # 映射到水平 XY 平面：心尖朝 +X（前），左右宽沿 Y
        tx = round(x0 - (hy - 5.0) * scale, 1)
        ty = round(y0 + hx * scale, 1)
        mc.send_coords([tx, ty, z0, rx, ry, rz], 25, 0)
        time.sleep(0.35)
    print('空中爱心绘制完成！')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heart', action='store_true', help='亮粉红灯在空中画一颗爱心')
    parser.add_argument('--step', type=float, default=30.0, help='三轴演示单步距离 mm（默认 30）')
    args = parser.parse_args()

    mc = MyCobot280(PORT, BAUD)
    try:
        start = go_start(mc)
        if args.heart:
            demo_heart(mc, start)
        else:
            demo_axes(mc, start, step_mm=args.step)
        mc.set_color(0, 255, 0)
    except KeyboardInterrupt:
        mc.stop()
        print('\n用户中断，已停止运动。')
    finally:
        mc.close()


if __name__ == '__main__':
    main()
