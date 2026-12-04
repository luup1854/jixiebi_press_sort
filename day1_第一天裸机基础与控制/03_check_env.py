#!/usr/bin/env python3
# Day 1 - 实操 03：远程 SSH/VNC 连接后的机械臂与系统体检（只读，不产生任何运动）。
import os  # 导入操作系统接口模块，用于检查串口设备文件是否存在
import shutil  # 导入高级文件操作模块，用于查询磁盘剩余空间
import sys  # 导入系统模块，用于读取当前 Python 解释器版本

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口设备节点
BAUD = 1000000  # 280-Pi 版本固定串口波特率 1000000


def main():
    print('=== 1. 系统环境检查 ===')  # 打印第一部分体检标题
    print('Python 版本：', sys.version.split()[0])  # 提取并打印当前 Python 主版本号
    total, used, free = shutil.disk_usage('.')  # 获取当前目录所在分区的总容量、已用和可用字节数
    print('磁盘空间：总计 {:.1f} GB | 已用 {:.1f} GB | 可用 {:.2f} GB'.format(
        total / 1e9, used / 1e9, free / 1e9))  # 换算为 GB 并格式化输出（防止 SD 卡写满）
    print('串口 {} 存在：{}'.format(PORT, os.path.exists(PORT)))  # 检查 /dev/ttyAMA0 设备节点是否存在

    print('\n=== 2. 机械臂通讯体检（只读，不移动） ===')  # 打印第二部分通讯体检标题
    mc = MyCobot280(PORT, BAUD)  # 建立与机械臂的串口连接
    try:
        print('上电状态 (is_power_on)        :', mc.is_power_on())  # 查询整机是否上电（1=已上电）
        print('舵机使能 (is_all_servo_enable):', mc.is_all_servo_enable())  # 查询全部舵机是否锁定
        print('当前 6 关节角 (get_angles)    :', mc.get_angles())  # 读取 6 个关节角 [J1~J6]
        print('当前末端坐标 (get_coords)     :', mc.get_coords())  # 读取末端空间坐标 [X,Y,Z,Rx,Ry,Rz]
        print('\n体检完成！如果上方显示了 6 个数字，说明 SSH 与机械臂串口通讯全部正常。')  # 验收提示
    finally:
        # 体检结束关闭串口，避免占用端口影响后续脚本
        mc.close()


if __name__ == '__main__':
    # 程序入口
    main()
