#!/usr/bin/env python3
"""Day 2 - 实操 01：树莓派 GPIO20/21 真空吸泵与泄气阀测试（低电平有效）。

对应手册 PDF P.138 & P.175~177（已修正手册 P.177 将 20 错写成 21 与中文逗号的 Bug）：
  - BCM20：真空吸泵（0=低电平开启抽气，1=高电平关闭）
  - BCM21：泄气电磁阀（0=低电平打开泄气放料，1=高电平关闭保压）

用法：
  python3 01_pump_test.py          # 交互测试：按 Enter 吸气 3 秒 -> 自动泄气释放
  python3 01_pump_test.py --stop   # 紧急停泵并泄气释放
"""
import argparse
import time

import RPi.GPIO as GPIO

PUMP_PIN = 20   # BCM20：真空吸泵（低电平开启）
VALVE_PIN = 21  # BCM21：泄气阀（低电平泄气）


def gpio_init():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    # 初始全部拉高（高电平 = 全部关闭，安全默认态）
    GPIO.setup(PUMP_PIN, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(VALVE_PIN, GPIO.OUT, initial=GPIO.HIGH)


def pump_on():
    """关闭泄气阀 + 开启真空泵抽气。"""
    GPIO.output(VALVE_PIN, GPIO.HIGH)
    GPIO.output(PUMP_PIN, GPIO.LOW)


def pump_off(vent_sec=0.6):
    """关闭真空泵 + 短暂打开泄气阀破真空放料，再关闭泄气阀。"""
    GPIO.output(PUMP_PIN, GPIO.HIGH)
    GPIO.output(VALVE_PIN, GPIO.LOW)
    time.sleep(vent_sec)
    GPIO.output(VALVE_PIN, GPIO.HIGH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stop', action='store_true', help='立即停泵并泄气')
    parser.add_argument('--sec', type=float, default=3.0, help='测试吸气持续秒数（默认 3.0）')
    args = parser.parse_args()

    gpio_init()
    try:
        if args.stop:
            pump_off()
            print('已停泵并泄气完成。')
            return

        print('=== 真空吸泵与泄气阀 GPIO 测试（BCM20=吸泵，BCM21=泄气阀） ===')
        input('请手拿一个小方块轻贴在吸嘴下方，按 Enter 开始吸气 {:.1f} 秒...'.format(args.sec))

        print('-> 开启吸泵抽气（BCM20=LOW, BCM21=HIGH）...')
        pump_on()
        time.sleep(args.sec)

        print('-> 停泵并打开泄气阀释放方块（BCM20=HIGH, BCM21=LOW 保持 0.6s）...')
        pump_off(0.6)
        print('测试完成！如果刚才方块稳稳吸住并在泄气时利落掉落，说明气路与接线全部正常。')
    except KeyboardInterrupt:
        pump_off(0.4)
        print('\n用户中断，已安全停泵泄气。')
    finally:
        GPIO.output(PUMP_PIN, GPIO.HIGH)
        GPIO.output(VALVE_PIN, GPIO.HIGH)


if __name__ == '__main__':
    main()
