#!/usr/bin/env python3
# Day 2 - 实操 04：无视觉定点吸泵搬运 —— 执行命令。
#
# 完整流程：
#   自动锁定 -> 观察位 -> 方块正上方(+30mm) -> 按示教关节角下降贴合 -> 开启吸泵
#   -> 竖直抬起(+30mm) -> 带方块回观察位(停0.5s) -> 到仓库正上方 -> 停泵泄气放料 -> 回观察位。
#
# 用法：
#   python3 04_fixed_pick_run.py             # 正常吸取并放置
#   python3 04_fixed_pick_run.py --no-pump   # 干跑验证轨迹（不开吸泵）
#   python3 04_fixed_pick_run.py --stop-pump # 紧急停泵并泄气
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块
import pathlib  # 导入路径模块
import sys  # 导入系统模块
import time  # 导入时间模块

import RPi.GPIO as GPIO  # 导入树莓派 GPIO 控制库
from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
PUMP_PIN = 20   # BCM20：真空吸泵（低电平开启）
VALVE_PIN = 21  # BCM21：泄气阀（低电平泄气）
DATA_FILE = pathlib.Path(__file__).resolve().parent / 'day2_fixed_pick.json'  # 示教配置文件


def gpio_init():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(PUMP_PIN, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(VALVE_PIN, GPIO.OUT, initial=GPIO.HIGH)


def pump_on():
    GPIO.output(VALVE_PIN, GPIO.HIGH)
    GPIO.output(PUMP_PIN, GPIO.LOW)
    time.sleep(0.5)  # 等待建立稳定负压再抬臂，防止掉块


def pump_off(vent_sec=0.6):
    GPIO.output(PUMP_PIN, GPIO.HIGH)
    GPIO.output(VALVE_PIN, GPIO.LOW)
    time.sleep(vent_sec)
    GPIO.output(VALVE_PIN, GPIO.HIGH)


def safe_hover_z(contact_z, lift_mm=30.0):
    hz = round(contact_z + lift_mm, 2)
    while hz - contact_z < lift_mm:  # 若因浮点舍入差了 0.0001，向上补 0.1mm
        hz = round(hz + 0.1, 2)
    return hz


def countdown(seconds, message):
    print(message + '（Ctrl+C 取消）', flush=True)
    for sec in range(seconds, 0, -1):
        print('{}...'.format(sec), flush=True)
        time.sleep(1)


def wait_until_stopped(mc, timeout=20.0):
    time.sleep(0.4)
    deadline = time.monotonic() + timeout
    settled = 0
    while time.monotonic() < deadline:
        moving = mc.is_moving()
        if isinstance(moving, int) and moving == 0:
            settled += 1
            if settled >= 3:
                return
        else:
            settled = 0
        time.sleep(0.2)
    raise RuntimeError('等待机械臂停止超时')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-pump', action='store_true', help='仅空走轨迹，不启泵')
    parser.add_argument('--stop-pump', action='store_true', help='紧急停泵并泄气')
    parser.add_argument('--lift', type=float, default=30.0, help='上方过渡高度 mm（默认 30）')
    args = parser.parse_args()

    gpio_init()  # 初始化气路 GPIO
    if args.stop_pump:
        pump_off()  # 紧急停泵泄气
        print('已停泵并泄气。')
        return

    if not DATA_FILE.exists():
        raise ValueError('未找到示教文件 {}，请先运行 DISPLAY=:0 python3 03_fixed_pick_teach.py'.format(DATA_FILE.name))

    data = json.loads(DATA_FILE.read_text(encoding='utf-8'))  # 读取三点示教数据
    observe = data['observe']
    pick = data['pick']
    place = data['place']

    above_pick = list(pick['coords'])  # 计算方块正上方 +30mm 安全过渡点
    above_pick[2] = safe_hover_z(pick['coords'][2], args.lift)

    mc = MyCobot280(PORT, BAUD)
    holding = False  # 持物状态标志，用于异常中断时自动泄气保护
    try:
        # 示教后首次运行先倒计时锁定
        if data.get('needs_lock', False) or mc.is_all_servo_enable() == 0:
            countdown(3, '请继续扶稳机械臂，即将锁定当前位置')
            mc.focus_all_servos()
            time.sleep(0.6)
            data['needs_lock'] = False
            DATA_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
            countdown(3, '舵机已锁定！请确认能自行稳住后移开双手，即将回到观察位')
        else:
            countdown(2, '请确认周围无障碍并移开双手，即将开始定点吸取放置')

        print('1/8 回到观察位...')
        mc.set_color(0, 160, 255)  # 蓝灯：运动中
        mc.send_angles(observe['angles'], 15)
        wait_until_stopped(mc)

        print('2/8 移动到小方块正上方 (+{:.0f}mm)：{}'.format(args.lift, above_pick[:3]))
        mc.send_coords(above_pick, 12, 1)  # 直线插补到方块正上方
        wait_until_stopped(mc)

        print('3/8 按示教关节角低速下降到小方块上表面...')
        mc.send_angles(pick['angles'], 10)  # 按示教关节角精准下降贴合
        wait_until_stopped(mc)

        print('4/8 {}...'.format('模拟吸气（--no-pump）' if args.no_pump else '启动吸泵吸附小方块'))
        mc.set_color(255, 160, 0)  # 橙灯：吸取中
        if not args.no_pump:
            pump_on()
            holding = True
        else:
            time.sleep(0.5)

        print('5/8 保持吸气，竖直抬到方块正上方...')
        mc.send_coords(above_pick, 12, 1)  # 竖直抬起，防止带偏方块
        wait_until_stopped(mc)

        print('6/8 带方块回到观察位并停留 0.5 秒...')
        mc.send_angles(observe['angles'], 15)  # 经高空观察位安全中转
        wait_until_stopped(mc)
        time.sleep(0.5)

        print('7/8 按示教关节角移动到仓库正上方并放料...')
        mc.send_angles(place['angles'], 15)  # 飞到仓库正上方
        wait_until_stopped(mc)
        if holding:
            pump_off(0.6)  # 停泵泄气放料
            holding = False
        mc.set_color(0, 255, 0)  # 绿灯：放料完成

        print('8/8 放料完成，回到观察位...')
        mc.send_angles(observe['angles'], 15)
        wait_until_stopped(mc)
        print('\n完整定点吸放流程完成：观察位 -> 吸取 -> 观察位 -> 放置 -> 观察位！')
    except KeyboardInterrupt:
        mc.stop()
        if holding:
            pump_off(0.4)
        print('\n用户中断，已停止机械臂并停泵泄气。')
        sys.exit(130)
    finally:
        if holding:  # 兜底保护：若仍处于持物状态则停泵泄气
            pump_off(0.4)
        mc.close()


if __name__ == '__main__':
    main()
