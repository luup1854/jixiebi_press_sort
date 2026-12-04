#!/usr/bin/env python3
# Day 1 - 实操 10：无视觉定点模仿按按钮 —— 示教命令（按 Enter 记待机位和按钮按下位）。
#
# 用法：
#   python3 10_button_press_teach.py                # 示教单按钮（待机位 + 按钮1按下位）
#   python3 10_button_press_teach.py --two-buttons  # 示教双按钮（待机位 + 按钮1 + 按钮2）
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块，用于将示教点位保存到本地文件
import pathlib  # 导入路径模块，用于定位当前脚本同级目录下的配置文件
import sys  # 导入系统模块，用于标准输入输出和退出码
import termios  # 导入终端控制模块，用于清空输入缓冲区防止误触回车
import time  # 导入时间模块，用于倒计时和记录时间戳

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
DATA_FILE = pathlib.Path(__file__).resolve().parent / 'button_positions.json'  # 示教点位保存路径


def flush_stdin():
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)  # 丢弃尚未被 input() 读取的按键缓存
    except (termios.error, OSError):
        pass  # 非交互终端下忽略异常


def read_stable_pose(mc):
    for _ in range(15):  # 最多重试 15 次
        angles = mc.get_angles()  # 读取当前 6 个关节角
        coords = mc.get_coords()  # 读取当前末端 6 维坐标
        # 必须同时读到长度为 6 的有效列表才认为数据可靠
        if (isinstance(angles, list) and len(angles) == 6 and
                isinstance(coords, list) and len(coords) == 6):
            return {'angles': angles, 'coords': coords}
        time.sleep(0.15)  # 短暂等待后重试
    raise RuntimeError('无法读到有效关节角/坐标，请保持手稳后重试')


def record_step(mc, prompt):
    while True:
        flush_stdin()  # 提问前先清空残留按键
        ans = input(prompt + '（按 Enter 记录，q 退出）\n').strip().lower()  # 等待用户确认
        if ans == 'q':
            raise KeyboardInterrupt('用户退出')  # 输入 q 主动退出示教
        if ans:
            print('请直接按 Enter。')  # 防止误输入其他字符
            continue
        try:
            pose = read_stable_pose(mc)  # 读取并校验当前姿态
            print('  已记录 angles = {}'.format(pose['angles']))  # 打印关节角
            print('  已记录 coords = {}'.format(pose['coords']))  # 打印空间坐标
            return pose
        except RuntimeError as err:
            print('  未记录：{}，请扶稳再按 Enter。'.format(err))  # 读取失败则提示重按


def main():
    parser = argparse.ArgumentParser()  # 创建参数解析器
    parser.add_argument('--two-buttons', action='store_true', help='连续示教两个按钮（按钮1 + 按钮2）')
    args = parser.parse_args()  # 解析参数

    mc = MyCobot280(PORT, BAUD)  # 建立机械臂串口连接
    try:
        print('请双手扶稳机械臂前臂与末端，3 秒后松电以便手动拖动示教...')
        for sec in (3, 2, 1):  # 3 秒安全倒计时
            print('{}...'.format(sec), flush=True)
            time.sleep(1)
        mc.release_all_servos(1)  # 无阻尼松电，方便手扶拖动
        mc.set_color(255, 180, 0)  # 亮黄灯提示当前处于松电示教状态
        print('已松电！请全程扶稳机械臂。\n')

        # 依次示教：1) 待机安全位  2) 按钮 1 按下位  3) 可选按钮 2 按下位
        standby = record_step(mc, '1) 待机安全位：拖动机械臂到按钮上方较远的安全位置')
        buttons = {}  # 用字典保存所有示教的按钮点位
        buttons['button1'] = record_step(mc, '2) 按钮 1 按下位：拖动末端轻轻压下按钮 1（刚好触发按钮即可，勿猛压）')
        if args.two_buttons:
            buttons['button2'] = record_step(mc, '3) 按钮 2 按下位：拖动末端轻轻压下按钮 2（刚好触发按钮即可，勿猛压）')

        payload = {
            'standby': standby,          # 待机安全位姿态
            'buttons': buttons,          # 按钮点位字典
            'needs_lock': True,          # 标记当前处于松电态，执行端首次运行必须先锁定
            'recorded_at': time.time(),  # 记录示教时间戳
        }
        # 将示教结果格式化写入 JSON 文件
        DATA_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('\n示教位置已保存到：{}'.format(DATA_FILE))
        print('下一步保持扶稳机械臂，运行执行命令：')
        print('  python3 11_button_press_run.py')
    except KeyboardInterrupt:
        print('\n用户退出示教。请继续扶稳机械臂。')
        sys.exit(130)  # 标准中断退出码
    finally:
        mc.close()  # 关闭串口释放资源
        print('串口已关闭（舵机仍为松电状态，请继续扶稳直到运行 11_button_press_run.py 完成锁定）。')


if __name__ == '__main__':
    main()  # 程序入口
