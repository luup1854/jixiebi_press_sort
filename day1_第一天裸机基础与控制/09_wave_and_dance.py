#!/usr/bin/env python3
"""Day 1 - 实操 09：多关节协同招手 + 点头致意 + 快节奏灯光机械臂跳舞。

用法：
  python3 09_wave_and_dance.py          # 完整演示：招手打招呼 + 快节奏灯光舞蹈
  python3 09_wave_and_dance.py --wave   # 只演示招手打招呼
  python3 09_wave_and_dance.py --dance  # 只演示灯光舞蹈
"""
import argparse
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000


def move_pose(mc, angles, speed, wait_sec, color=None, desc=''):
    if desc:
        print('  -> {}'.format(desc))
    if color is not None:
        mc.set_color(*color)
    mc.send_angles(angles, speed)
    time.sleep(wait_sec)


def do_wave(mc):
    print('\n=== 1. 招手打招呼 & 点头致意 ===')
    move_pose(mc, [0, 0, 0, 0, 0, 0], 40, 2.0, (0, 200, 255), '立正归零')
    # 利落抬臂面向前方
    move_pose(mc, [0, -15, -25, 10, 0, 0], 60, 1.0, (0, 255, 120), '抬臂准备招手')

    # 快节奏左右摆腕招手 3 次
    for i in range(1, 4):
        print('  招手第 {} 次...'.format(i))
        move_pose(mc, [0, -15, -25, 10, 38, 0], 80, 0.42, (255, 200, 0))
        move_pose(mc, [0, -15, -25, 10, -38, 0], 80, 0.42, (0, 255, 200))

    # 轻快点头致意 2 次
    move_pose(mc, [0, -15, -25, 10, 0, 0], 65, 0.55, (0, 255, 0), '回正')
    for _ in range(2):
        move_pose(mc, [0, -15, -25, 45, 0, 0], 75, 0.48, (255, 80, 180), '点头')
        move_pose(mc, [0, -15, -25, 5, 0, 0], 75, 0.48, (80, 180, 255))


def do_dance(mc):
    print('\n=== 2. 快节奏灯光机械臂舞蹈（学生可修改下方动作列表自编舞蹈！） ===')
    # 每个动作：(6个关节角, 速度 0~100, 节拍停留秒数, RGB颜色, 动作说明)
    choreography = [
        # 起势
        ([0, 0, 0, 0, 0, 0], 45, 1.4, (255, 255, 255), '起势归零'),

        # 第一段：左右卡点摇摆（4 拍）
        ([35, -20, -40, 20, 35, 30], 75, 0.65, (255, 0, 80), '左摇卡点'),
        ([-35, -20, -40, 20, -35, -30], 75, 0.72, (0, 180, 255), '右摇卡点'),
        ([35, -20, -40, 20, 35, 30], 80, 0.65, (255, 160, 0), '左摇卡点'),
        ([-35, -20, -40, 20, -35, -30], 80, 0.72, (160, 0, 255), '右摇卡点'),

        # 第二段：上下弹跳律动（Bounce）
        ([0, -28, -50, 50, 0, 0], 80, 0.55, (255, 0, 160), '下压蓄力'),
        ([0, 8, -22, -15, 0, 45], 85, 0.55, (0, 255, 120), '上弹展开'),
        ([0, -28, -50, 50, 0, -45], 80, 0.55, (255, 220, 0), '下压蓄力'),
        ([0, 8, -22, -15, 0, 45], 85, 0.55, (0, 220, 255), '上弹展开'),

        # 第三段：左右大伸展 + 回扣切拍
        ([45, -10, -55, 50, 40, 50], 80, 0.68, (255, 40, 40), '左高位伸展'),
        ([18, -25, -30, 15, -20, -20], 85, 0.48, (255, 180, 0), '左回扣'),
        ([-45, -10, -55, 50, -40, -50], 80, 0.68, (40, 120, 255), '右高位伸展'),
        ([-18, -25, -30, 15, 20, 20], 85, 0.48, (180, 0, 255), '右回扣'),

        # 第四段：高潮高频快切律动（短拍强舞感）
        ([25, -15, -35, 35, 40, -40], 85, 0.45, (255, 0, 200), '高潮快切 L1'),
        ([-25, -15, -35, 35, -40, 40], 85, 0.45, (0, 255, 255), '高潮快切 R1'),
        ([25, -25, -20, 10, 40, -40], 85, 0.45, (255, 255, 0), '高潮快切 L2'),
        ([-25, -25, -20, 10, -40, 40], 85, 0.45, (0, 255, 80), '高潮快切 R2'),

        # 结尾定格亮相 + 鞠躬致谢 + 安全归零
        ([0, -25, 30, -25, 0, 0], 70, 0.85, (255, 255, 255), '后仰定格亮相'),
        ([0, 20, -45, 45, 0, 0], 60, 0.95, (255, 100, 180), '鞠躬致谢'),
        ([0, 0, 0, 0, 0, 0], 40, 2.0, (0, 255, 0), '舞蹈结束，安全归零'),
    ]
    for angles, speed, wait_sec, color, desc in choreography:
        move_pose(mc, angles, speed, wait_sec, color, desc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wave', action='store_true', help='只演示招手与点头')
    parser.add_argument('--dance', action='store_true', help='只演示灯光舞蹈')
    args = parser.parse_args()

    mc = MyCobot280(PORT, BAUD)
    try:
        if args.wave:
            do_wave(mc)
            move_pose(mc, [0, 0, 0, 0, 0, 0], 40, 2.0, (0, 255, 0), '安全归零')
        elif args.dance:
            do_dance(mc)
        else:
            do_wave(mc)
            do_dance(mc)
        print('\n表演完成！')
    except KeyboardInterrupt:
        mc.stop()
        print('\n用户中断，已停止运动。')
    finally:
        mc.close()


if __name__ == '__main__':
    main()
