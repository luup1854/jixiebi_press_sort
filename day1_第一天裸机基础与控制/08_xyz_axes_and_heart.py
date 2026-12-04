#!/usr/bin/env python3
# Day 1 - 实操 08：认识基座 XYZ 坐标系（+X/+Y/+Z 三轴方向演示）+ 空中画爱心（send_coords）。
#
# 用法：
#   python3 08_xyz_axes_and_heart.py          # 默认：依次沿 +X、+Y、+Z 各走 30mm，肉眼辨认三轴正方向
#   python3 08_xyz_axes_and_heart.py --heart  # 趣味拓展：亮粉红灯在空中画一颗爱心
import argparse  # 导入命令行参数解析模块
import math  # 导入数学模块，用于计算心形参数方程的三角函数
import time  # 导入时间模块，用于等待机械臂到位

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率

# 非奇异悬空起始姿态（避免在 [0,0,0,0,0,0] 奇异点直接发 send_coords 导致无法逆解）
START_ANGLES = [0, -15, -55, -20, 0, 0]


def go_start(mc):
    print('先移动到悬空安全起始点（远离桌面、避开奇异点）...')
    mc.set_color(0, 180, 255)  # 亮蓝灯表示正在前往起始点
    mc.send_angles(START_ANGLES, 25)  # 用关节空间指令移动到安全弯曲姿态
    time.sleep(3.5)  # 等待 3.5 秒确保到位
    coords = mc.get_coords()  # 读取当前末端坐标 [X, Y, Z, Rx, Ry, Rz]
    if not isinstance(coords, list) or len(coords) != 6:
        raise RuntimeError('读取起始坐标失败：{}'.format(coords))  # 校验坐标有效性
    print('起始坐标 [X, Y, Z, Rx, Ry, Rz] = {}'.format(coords))  # 打印基准坐标
    return coords  # 返回基准坐标列表


def demo_axes(mc, start, step_mm=30.0):
    print('\n=== 肉眼认识基座 XYZ 正方向（步长 {:.0f} mm，直线插补 mode=1） ==='.format(step_mm))
    # 定义三轴测试项：(坐标索引 0/1/2, 中文方向说明, 对应轴 RGB 颜色)
    tests = [
        (0, '+X（红轴）：正前方，远离底座', (255, 0, 0)),      # X 轴对应索引 0，亮红灯
        (1, '+Y（绿轴）：机械臂自己的左手边', (0, 255, 0)),    # Y 轴对应索引 1，亮绿灯
        (2, '+Z（蓝轴）：竖直向上，离开桌面', (0, 120, 255)),  # Z 轴对应索引 2，亮蓝灯
    ]
    for idx, desc, color in tests:  # 依次测试三个轴
        target = list(start)  # 复制起始坐标，避免修改原列表
        target[idx] = round(start[idx] + step_mm, 1)  # 仅在当前测试轴上增加 step_mm
        print('\n即将移动：{} -> 目标={}'.format(desc, target[:3]))  # 打印目标 XYZ
        mc.set_color(*color)  # 点亮对应轴的颜色
        mc.send_coords(target, 20, 1)  # 以速度 20、mode=1（直线插补）移动到目标坐标
        time.sleep(2.5)  # 等待 2.5 秒到达目标
        print('  实际反馈：', mc.get_coords())  # 打印实际停靠坐标

        print('  返回起始点...')
        mc.send_coords(start, 20, 1)  # 沿直线退回起始点
        time.sleep(2.5)  # 等待 2.5 秒回到起点


def demo_heart(mc, start, scale=1.8, steps=24):
    print('\n=== 空中画爱心（约 {:.0f}mm × {:.0f}mm，末端亮粉红灯） ==='.format(32 * scale, 29 * scale))
    x0, y0, z0, rx, ry, rz = start  # 拆包起始点坐标与姿态（保持高度 z0 和姿态不变）
    mc.set_color(255, 30, 120)  # 末端亮粉红灯
    # 起点 t=0 时心形方程对应 (0, 5*scale)，做居中平移让起点平滑落回 start
    for i in range(steps + 1):  # 将 0~2π 均匀离散为 steps 段路点
        t = 2.0 * math.pi * i / steps  # 计算当前参数角 t（弧度）
        hx = 16.0 * (math.sin(t) ** 3)  # 心形方程 X 分量
        hy = 13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t)  # Y 分量
        # 映射到水平 XY 平面：心尖朝 +X（前），左右宽度沿 Y 轴展开
        tx = round(x0 - (hy - 5.0) * scale, 1)
        ty = round(y0 + hx * scale, 1)
        mc.send_coords([tx, ty, z0, rx, ry, rz], 25, 0)  # mode=0 连续平滑插值走过每个路点
        time.sleep(0.35)  # 每段路点间隔 0.35 秒，形成连贯画心轨迹
    print('空中爱心绘制完成！')


def main():
    parser = argparse.ArgumentParser()  # 创建参数解析器
    parser.add_argument('--heart', action='store_true', help='亮粉红灯在空中画一颗爱心')  # 爱心模式开关
    parser.add_argument('--step', type=float, default=30.0, help='三轴演示单步距离 mm（默认 30）')  # 步长参数
    args = parser.parse_args()  # 解析参数

    mc = MyCobot280(PORT, BAUD)  # 连接机械臂串口
    try:
        start = go_start(mc)  # 先移动到悬空起始点并获取基准坐标
        if args.heart:
            demo_heart(mc, start)  # 若传了 --heart，则在空中画爱心
        else:
            demo_axes(mc, start, step_mm=args.step)  # 默认演示 +X/+Y/+Z 三轴方向
        mc.set_color(0, 255, 0)  # 演示结束亮绿灯
    except KeyboardInterrupt:
        mc.stop()  # 按 Ctrl+C 立刻急停
        print('\n用户中断，已停止运动。')
    finally:
        mc.close()  # 关闭串口释放资源


if __name__ == '__main__':
    main()  # 程序入口
