#!/usr/bin/env python3
# Day 1 - 实操 01：释放全部舵机（松电，用于手扶拖动示教）。
#
# 用法：
#   python3 01_release_servos.py           # 默认：3秒倒计时后无阻尼松电（拖动最轻）
#   python3 01_release_servos.py --damped  # 带默认阻尼松电（可对比两种手感）
import argparse  # 导入命令行参数解析模块，用于支持 --damped 参数
import time  # 导入时间模块，用于倒计时和等待指令生效

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派与末端 Atom 通信的内部硬件串口设备路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率为 1000000（M5 版为 115200）


def main():
    # 创建命令行参数解析器，说明文档自动取自文件顶部注释
    parser = argparse.ArgumentParser()
    # 添加布尔开关参数 --damped，传入时 args.damped 为 True，默认 False
    parser.add_argument('--damped', action='store_true', help='保留默认阻尼，不传 release_all_servos(1)')
    # 解析终端传入的参数
    args = parser.parse_args()

    # 实例化机械臂对象，建立与 /dev/ttyAMA0 的串口连接
    mc = MyCobot280(PORT, BAUD)
    try:
        print('=== 释放全部舵机（松电） ===')  # 打印标题提示
        print('注意：松电后机械臂会失去支撑并下垂，请现在双手扶稳前臂与末端！')  # 安全警示
        # 3 秒安全倒计时，给操作者留出双手扶稳机械臂的时间
        for sec in (3, 2, 1):
            print('{}...'.format(sec), flush=True)  # 立即刷新输出，避免缓冲延迟
            time.sleep(1)  # 每秒停顿 1 秒

        mc.stop()  # 先发送停止指令，清除可能残留的未完成运动
        time.sleep(0.2)  # 短暂等待串口指令处理完成
        if args.damped:
            # 不传参数 1 时为默认阻尼松电，关节仍有一定阻力
            result = mc.release_all_servos()
            mode_text = '默认阻尼松电 release_all_servos()'
        else:
            # 传入参数 1 为无阻尼松电，拖动示教时手感最轻盈
            result = mc.release_all_servos(1)
            mode_text = '无阻尼松电 release_all_servos(1)'

        mc.set_color(255, 180, 0)  # 将末端 Atom 灯板设为黄色，提示当前处于松电自由态
        time.sleep(0.3)  # 等待灯光指令生效
        print('已发送 {}，返回={}'.format(mode_text, result))  # 打印松电模式及接口返回值
        print('机械臂现已松电（黄灯），请保持扶稳；摆好位置后运行 02_focus_servos.py 锁定。')  # 下一步指引
    except KeyboardInterrupt:
        # 捕获 Ctrl+C 中断信号，提醒用户按可能已松电处理
        print('\n用户取消操作。若已倒计时结束，请按可能已松电处理并扶稳机械臂。')
    finally:
        # 无论是否发生异常，最后都必须关闭串口释放资源
        mc.close()


if __name__ == '__main__':
    # 仅当本脚本被直接运行时才执行 main()
    main()
