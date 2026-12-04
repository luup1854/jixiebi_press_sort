#!/usr/bin/env python3
# Day 2 - 实操 01：树莓派 GPIO20/21 真空吸泵与泄气阀测试（低电平有效）。
#
# 对应手册 PDF P.138 & P.175~177（已修正手册 P.177 将 20 错写成 21 与中文逗号的 Bug）：
#   - BCM20：真空吸泵（0=低电平开启抽气，1=高电平关闭）
#   - BCM21：泄气电磁阀（0=低电平打开泄气放料，1=高电平关闭保压）
#
# 用法：
#   python3 01_pump_test.py          # 交互测试：按 Enter 吸气 3 秒 -> 自动泄气释放
#   python3 01_pump_test.py --stop   # 紧急停泵并泄气释放
import argparse  # 导入命令行参数解析模块
import time  # 导入时间模块，用于控制吸气与泄气持续时间

import RPi.GPIO as GPIO  # 导入树莓派 GPIO 控制库，用于驱动吸泵和电磁阀

PUMP_PIN = 20   # BCM20（物理第 38 脚）：控制真空吸泵，低电平(0)开启
VALVE_PIN = 21  # BCM21（物理第 40 脚）：控制泄气电磁阀，低电平(0)打开泄气


def gpio_init():
    GPIO.setwarnings(False)  # 关闭引脚重复占用时的警告提示
    GPIO.setmode(GPIO.BCM)  # 采用 BCM 引脚编号模式（对应 GPIO20 / GPIO21）
    GPIO.setup(PUMP_PIN, GPIO.OUT, initial=GPIO.HIGH)   # 吸泵引脚设为输出，初始高电平(关闭)
    GPIO.setup(VALVE_PIN, GPIO.OUT, initial=GPIO.HIGH)  # 泄气阀引脚设为输出，初始高电平(关闭)


def pump_on():
    GPIO.output(VALVE_PIN, GPIO.HIGH)  # 先拉高泄气阀，确保气路密封不漏气
    GPIO.output(PUMP_PIN, GPIO.LOW)    # 拉低吸泵引脚，启动真空泵抽气


def pump_off(vent_sec=0.6):
    GPIO.output(PUMP_PIN, GPIO.HIGH)   # 先拉高吸泵引脚，停止抽气
    GPIO.output(VALVE_PIN, GPIO.LOW)   # 拉低泄气阀，放入空气破除负压使方块掉落
    time.sleep(vent_sec)               # 保持泄气 vent_sec 秒，确保彻底释放
    GPIO.output(VALVE_PIN, GPIO.HIGH)  # 放料完毕后关闭泄气阀，防止线圈长期通电发热


def main():
    parser = argparse.ArgumentParser()  # 创建参数解析器
    parser.add_argument('--stop', action='store_true', help='立即停泵并泄气')  # 紧急停泵参数
    parser.add_argument('--sec', type=float, default=3.0, help='测试吸气持续秒数（默认 3.0）')
    args = parser.parse_args()  # 解析参数

    gpio_init()  # 初始化 GPIO
    try:
        if args.stop:
            pump_off()  # 若传入 --stop，立刻停泵泄气并退出
            print('已停泵并泄气完成。')
            return

        print('=== 真空吸泵与泄气阀 GPIO 测试（BCM20=吸泵，BCM21=泄气阀） ===')
        input('请手拿一个小方块轻贴在吸嘴下方，按 Enter 开始吸气 {:.1f} 秒...'.format(args.sec))

        print('-> 开启吸泵抽气（BCM20=LOW, BCM21=HIGH）...')
        pump_on()  # 开启吸泵
        time.sleep(args.sec)  # 保持吸气指定秒数

        print('-> 停泵并打开泄气阀释放方块（BCM20=HIGH, BCM21=LOW 保持 0.6s）...')
        pump_off(0.6)  # 停泵并泄气 0.6 秒释放方块
        print('测试完成！如果刚才方块稳稳吸住并在泄气时利落掉落，说明气路与接线全部正常。')
    except KeyboardInterrupt:
        pump_off(0.4)  # 按 Ctrl+C 中断时安全停泵泄气
        print('\n用户中断，已安全停泵泄气。')
    finally:
        GPIO.output(PUMP_PIN, GPIO.HIGH)   # 兜底确保吸泵关闭
        GPIO.output(VALVE_PIN, GPIO.HIGH)  # 兜底确保泄气阀关闭


if __name__ == '__main__':
    main()  # 程序入口
