#!/usr/bin/env python3
# Day 1 - 实操 05：安全归零 + 实时读取关节角/坐标 + 松电手掰认识 J1~J6。
#
# 用法：
#   python3 05_go_zero_and_read.py           # 先安全归零并打印当前关节角与坐标
#   python3 05_go_zero_and_read.py --drag    # 扶稳后松电，用手轻掰各关节并实时观察 6 个角度变化
import argparse  # 导入命令行参数解析模块，用于支持 --drag 模式
import time  # 导入时间模块，用于延时等待机械臂到位

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
SAFE_SPEED = 20  # 归零时使用的初始安全速度（范围 0~100）


def go_zero(mc):
    print('请确认机械臂上方无遮挡，即将以速度 {} 归零 [0, 0, 0, 0, 0, 0]...'.format(SAFE_SPEED))
    mc.set_color(0, 150, 255)  # 亮蓝灯，表示机械臂正在运动中
    mc.send_angles([0, 0, 0, 0, 0, 0], SAFE_SPEED)  # 下发 6 轴全部归零的目标角度
    time.sleep(4.0)  # 等待 4 秒，确保机械臂有足够时间回到零位
    mc.set_color(0, 255, 0)  # 亮绿灯，表示已安全到位
    print('归零完成！')  # 打印完成提示
    print('当前关节角 (J1~J6)：', mc.get_angles())  # 读取反馈关节角，可观察 ±1° 伺服死区
    print('当前末端坐标 (XYZRPY)：', mc.get_coords())  # 读取末端坐标，零位时 Z 约 418mm


def drag_and_observe(mc):
    print('=== 松电手掰认识 J1~J6 关节 ===')  # 打印模式标题
    print('请先双手扶稳机械臂前臂与末端！3 秒后松电...')  # 安全提醒
    for sec in (3, 2, 1):  # 3 秒倒计时
        print('{}...'.format(sec), flush=True)  # 实时刷新输出
        time.sleep(1)  # 停顿 1 秒
    mc.release_all_servos(1)  # 无阻尼释放全部舵机，方便用手轻掰各关节
    mc.set_color(255, 180, 0)  # 亮黄灯，提示当前处于松电自由态
    print('已松电！请依次轻轻转动各个关节，观察屏幕 J1~J6 数字变化（按 Ctrl+C 结束并重新锁定）：\n')
    try:
        while True:  # 持续循环读取
            angles = mc.get_angles()  # 读取当前 6 轴角度
            coords = mc.get_coords()  # 读取当前末端 XYZRPY 坐标
            # 使用 \r 回到行首原地刷新，避免终端刷屏
            print('\r关节角={}   坐标={}'.format(angles, coords), end='', flush=True)
            time.sleep(0.25)  # 每 0.25 秒刷新一次（4 Hz）
    except KeyboardInterrupt:
        # 按 Ctrl+C 退出循环后，先提醒扶稳再自动锁定舵机
        print('\n\n即将锁定当前姿态，请扶稳不要松手...')
        time.sleep(1.0)  # 留出 1 秒反应时间
        mc.focus_all_servos()  # 重新使能全部舵机锁紧当前位置
        time.sleep(0.5)  # 等待锁紧稳定
        mc.set_color(0, 255, 0)  # 切回绿灯表示已锁定
        print('舵机已重新锁定！确认机械臂能自行稳住后再移开双手。')  # 撤手提示


def main():
    parser = argparse.ArgumentParser()  # 创建参数解析器
    parser.add_argument('--drag', action='store_true', help='松电手掰模式：实时打印 J1~J6 角度')  # 添加 --drag 参数
    args = parser.parse_args()  # 解析命令行参数

    mc = MyCobot280(PORT, BAUD)  # 连接机械臂串口
    try:
        if args.drag:
            drag_and_observe(mc)  # 若传了 --drag，进入松电手掰实时观察模式
        else:
            go_zero(mc)  # 默认模式：执行安全归零并打印姿态
    finally:
        mc.close()  # 关闭串口释放资源


if __name__ == '__main__':
    main()  # 程序入口
