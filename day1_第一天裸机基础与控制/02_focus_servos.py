#!/usr/bin/env python3
# Day 1 - 实操 02：使能全部舵机（锁定当前位置，不上旧目标、不回零）。
#
# 用法：
#   python3 02_focus_servos.py
import time  # 导入时间模块，用于倒计时和等待舵机锁定

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派与末端 Atom 通信的内部硬件串口设备路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率 1000000


def main():
    # 实例化机械臂对象并打开串口连接
    mc = MyCobot280(PORT, BAUD)
    try:
        print('=== 使能全部舵机（锁定当前姿态） ===')  # 打印操作标题
        print('请继续扶稳机械臂，2 秒后锁定全部舵机...')  # 提醒用户保持支撑
        # 2 秒倒计时，确保用户双手稳住机械臂后再上电锁紧
        for sec in (2, 1):
            print('{}...'.format(sec), flush=True)  # 实时刷新倒计时数字
            time.sleep(1)  # 停顿 1 秒

        result = mc.focus_all_servos()  # 原地使能全部 6 个舵机，锁住当前姿态不回零
        time.sleep(0.5)  # 等待舵机力矩建立稳定
        enabled = mc.is_all_servo_enable()  # 查询全部舵机是否已成功使能（1=成功，0=未使能）
        mc.set_color(0, 255, 0)  # 将末端 Atom 灯板设为绿色，表示已锁定就绪

        print('锁定指令返回={}，舵机使能状态={}'.format(result, enabled))  # 打印返回值与状态
        print('当前关节角 (J1~J6)：', mc.get_angles())  # 读取并打印当前 6 个关节角度（单位：度）
        print('当前末端坐标 (XYZRPY)：', mc.get_coords())  # 读取并打印当前末端坐标与欧拉角
        print('\n舵机已使能（绿灯）！请先轻试确认机械臂能自行稳住，再慢慢移开双手。')  # 安全撤手提示
    except KeyboardInterrupt:
        # 捕获 Ctrl+C 中断，提醒继续扶稳
        print('\n用户取消操作，请继续扶稳机械臂。')
    finally:
        # 无论成功或中断，均关闭串口连接
        mc.close()


if __name__ == '__main__':
    # 程序入口
    main()
