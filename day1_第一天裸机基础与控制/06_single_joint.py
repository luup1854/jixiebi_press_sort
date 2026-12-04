#!/usr/bin/env python3
# Day 1 - 实操 06：单关节运动（send_angle），逐个演示 J1~J6 并同步变色。
import time  # 导入时间模块，用于等待单关节运动到位

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
SPEED = 25  # 单关节演示运动速度（0~100）

# 定义 6 个关节的演示参数列表，每项为：(关节编号 1~6, 中文说明, 安全往返幅度, 对应 RGB 颜色)
JOINT_DEMOS = [
    (1, 'J1 底座左右旋转（摇头）', 35, (255, 0, 0)),     # J1 正负 35°，亮红灯
    (2, 'J2 大臂前后俯仰', 25, (255, 120, 0)),           # J2 正负 25°，亮橙灯
    (3, 'J3 肘部上下弯曲', 35, (255, 255, 0)),           # J3 正负 35°，亮黄灯
    (4, 'J4 手腕上下俯仰（点头）', 40, (0, 255, 0)),     # J4 正负 40°，亮绿灯
    (5, 'J5 手腕左右偏摆', 40, (0, 180, 255)),           # J5 正负 40°，亮青蓝灯
    (6, 'J6 末端法兰自转', 60, (180, 0, 255)),           # J6 正负 60°，亮紫灯
]


def main():
    mc = MyCobot280(PORT, BAUD)  # 建立机械臂串口连接
    try:
        print('第一步：先回到零位 [0, 0, 0, 0, 0, 0]...')  # 第一步提示
        mc.send_angles([0, 0, 0, 0, 0, 0], 20)  # 以速度 20 先全轴归零，保证起始姿态一致
        time.sleep(3.5)  # 等待 3.5 秒确保归零完成

        print('\n第二步：依次演示 J1 ~ J6 单关节运动（正转 -> 反转 -> 回 0）')  # 第二步提示
        for joint_id, desc, deg, (r, g, b) in JOINT_DEMOS:  # 遍历 6 个关节的演示配置
            print('\n正在演示 {}（幅度 ±{}°）'.format(desc, deg))  # 打印当前演示的关节名与幅度
            mc.set_color(r, g, b)  # 同步切换末端灯板颜色，方便肉眼区分关节

            mc.send_angle(joint_id, deg, SPEED)  # 控制指定关节正向转动到 +deg
            time.sleep(1.8)  # 等待 1.8 秒（send_angle 为异步指令，不等待会被下一条覆盖）
            print('  正向到位，当前角度：', mc.get_angles())  # 读取并打印当前 6 轴角度

            mc.send_angle(joint_id, -deg, SPEED)  # 控制同一关节反向转动到 -deg
            time.sleep(2.2)  # 跨越幅度翻倍（2*deg），等待 2.2 秒
            print('  反向到位，当前角度：', mc.get_angles())  # 读取并打印当前 6 轴角度

            mc.send_angle(joint_id, 0, SPEED)  # 将该关节归回 0°
            time.sleep(1.8)  # 等待归零完成再演示下一个关节

        mc.set_color(0, 255, 0)  # 全部演示完成，亮绿灯
        print('\nJ1~J6 单关节演示全部完成，已回到零位！')  # 打印结束提示
    except KeyboardInterrupt:
        mc.stop()  # 按 Ctrl+C 时立刻发送急停指令，防止机械臂继续执行未完成运动
        print('\n用户中断，已发送停止指令。')  # 打印中断提示
    finally:
        mc.close()  # 关闭串口释放资源


if __name__ == '__main__':
    main()  # 程序入口
