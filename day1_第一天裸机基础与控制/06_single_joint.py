#!/usr/bin/env python3
"""Day 1 上午 - 实操 06：单关节运动（send_angle），逐个演示 J1~J6 并同步变色。"""
import time

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000
SPEED = 25

# (关节编号, 关节说明, 安全往返角度, 对应LED颜色)
JOINT_DEMOS = [
    (1, 'J1 底座左右旋转（摇头）', 35, (255, 0, 0)),
    (2, 'J2 大臂前后俯仰', 25, (255, 120, 0)),
    (3, 'J3 肘部上下弯曲', 35, (255, 255, 0)),
    (4, 'J4 手腕上下俯仰（点头）', 40, (0, 255, 0)),
    (5, 'J5 手腕左右偏摆', 40, (0, 180, 255)),
    (6, 'J6 末端法兰自转', 60, (180, 0, 255)),
]


def main():
    mc = MyCobot280(PORT, BAUD)
    try:
        print('第一步：先回到零位 [0, 0, 0, 0, 0, 0]...')
        mc.send_angles([0, 0, 0, 0, 0, 0], 20)
        time.sleep(3.5)

        print('\n第二步：依次演示 J1 ~ J6 单关节运动（正转 -> 反转 -> 回 0）')
        for joint_id, desc, deg, (r, g, b) in JOINT_DEMOS:
            print('\n正在演示 {}（幅度 ±{}°）'.format(desc, deg))
            mc.set_color(r, g, b)

            mc.send_angle(joint_id, deg, SPEED)
            time.sleep(1.8)
            print('  正向到位，当前角度：', mc.get_angles())

            mc.send_angle(joint_id, -deg, SPEED)
            time.sleep(2.2)
            print('  反向到位，当前角度：', mc.get_angles())

            mc.send_angle(joint_id, 0, SPEED)
            time.sleep(1.8)

        mc.set_color(0, 255, 0)
        print('\nJ1~J6 单关节演示全部完成，已回到零位！')
    except KeyboardInterrupt:
        mc.stop()
        print('\n用户中断，已发送停止指令。')
    finally:
        mc.close()


if __name__ == '__main__':
    main()
