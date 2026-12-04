#!/usr/bin/env python3
# Day 1 - 实操 04：控制末端 Atom RGB 变色灯（七彩流水 + 红蓝闪烁 + 红色心跳呼吸灯）。
#
# 说明：
#   myCobot 280 Pi 串口协议仅提供整块灯板统一变色的 set_color(r, g, b)，
#   不支持单独点亮 5×5 点阵中某几颗灯珠来画静态“爱心”图案（强行刷 Atom 固件会覆盖机械臂控制程序）。
#   因此这里用“红色心跳呼吸灯”模拟爱心律动；如果想展示“爱心”，08_xyz_axes_and_heart.py --heart
#   可以让机械臂亮粉红灯并在空中画出一颗立体爱心！
import time  # 导入时间模块，用于控制灯光切换与呼吸节拍

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派与末端 Atom 通信的串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率

# 定义七彩颜色列表，每项为 (颜色名称, (R, G, B))，每个通道取值范围 0~255
RAINBOW = [
    ('红色', (255, 0, 0)),      # 纯红
    ('橙色', (255, 100, 0)),    # 红+部分绿=橙
    ('黄色', (255, 255, 0)),    # 红+绿=黄
    ('绿色', (0, 255, 0)),      # 纯绿
    ('青色', (0, 255, 255)),    # 绿+蓝=青
    ('蓝色', (0, 0, 255)),      # 纯蓝
    ('紫色', (180, 0, 255)),    # 红+蓝=紫
]


def heartbeat(mc, beats=4):
    print('\n=== 3. 红色心跳呼吸灯（{} 次心跳） ==='.format(beats))  # 打印心跳灯环节标题
    for b in range(1, beats + 1):  # 循环执行指定次数的心跳
        print('  心跳第 {} 次（咚-咚）...'.format(b))  # 打印当前第几次心跳
        # 第一跳（强搏动）：亮度先快速爬升到 255 再回落
        for v in (40, 120, 255, 160, 50):
            mc.set_color(v, 0, v // 6)  # 红色为主通道，叠加少量蓝色呈玫瑰红
            time.sleep(0.06)  # 每步间隔 60 毫秒，形成平滑渐变
        time.sleep(0.08)  # 两跳之间的短暂停顿
        # 第二跳（稍柔搏动）：峰值 220，随后渐暗
        for v in (60, 180, 220, 120, 40, 10):
            mc.set_color(v, 0, v // 5)  # 设置渐变亮度
            time.sleep(0.07)  # 每步间隔 70 毫秒
        time.sleep(0.45)  # 一次完整心跳后的舒张期停顿


def main():
    mc = MyCobot280(PORT, BAUD)  # 连接机械臂串口
    try:
        print('=== 1. 七彩变色流水灯（循环 2 轮） ===')  # 第一环节标题
        for round_idx in range(1, 3):  # 循环 2 轮
            print('第 {} 轮：'.format(round_idx))  # 打印当前轮次
            for name, (r, g, b) in RAINBOW:  # 遍历七彩列表并拆包 RGB 值
                print('  点亮 {} RGB=({}, {}, {})'.format(name, r, g, b))  # 打印颜色信息
                mc.set_color(r, g, b)  # 发送整板设色指令给末端 Atom
                time.sleep(0.5)  # 每种颜色保持 0.5 秒

        print('\n=== 2. 红蓝警报闪烁（4 次） ===')  # 第二环节标题
        for _ in range(4):  # 红蓝交替闪烁 4 次
            mc.set_color(255, 0, 0)  # 亮红灯
            time.sleep(0.25)  # 保持 0.25 秒
            mc.set_color(0, 0, 255)  # 亮蓝灯
            time.sleep(0.25)  # 保持 0.25 秒

        heartbeat(mc, beats=4)  # 第三环节：调用心跳呼吸灯函数，跳动 4 次

        mc.set_color(0, 255, 0)  # 演示结束，切回绿灯表示就绪
        print('\nRGB 变色灯演示完成！当前保持绿灯就绪。')  # 打印完成提示
    except KeyboardInterrupt:
        print('\n用户中断演示。')  # 捕获 Ctrl+C 优雅退出
    finally:
        mc.close()  # 关闭串口释放资源


if __name__ == '__main__':
    main()  # 程序入口
