#!/usr/bin/env python3
# Day 1 - 实操 11：无视觉定点模仿按按钮 —— 执行命令。
#
# 流程：自动锁定 -> 回待机位 -> 按钮正上方(+30mm) -> 低速按下(亮绿灯停0.5s) -> 竖直抬起 -> 回待机位。
# 支持单按钮与双按钮（--two-buttons 示教结果），以及单按钮连按（--repeat N）。
#
# 用法：
#   python3 11_button_press_run.py              # 默认：按顺序把已示教的按钮各按 1 次
#   python3 11_button_press_run.py --repeat 2   # 每个按钮连续按 2 次
import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 模块，用于读取示教点位并更新锁定状态
import pathlib  # 导入路径模块
import sys  # 导入系统模块
import time  # 导入时间模块

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
DATA_FILE = pathlib.Path(__file__).resolve().parent / 'button_positions.json'  # 示教点位文件路径


def countdown(seconds, message):
    print(message + '（Ctrl+C 取消）', flush=True)
    for sec in range(seconds, 0, -1):
        print('{}...'.format(sec), flush=True)
        time.sleep(1)


def wait_until_stopped(mc, timeout=15.0):
    time.sleep(0.4)  # 先等 0.4 秒，让控制器开始执行后再查询状态
    deadline = time.monotonic() + timeout  # 计算超时截止时间
    settled = 0  # 连续读到停止状态的计数器
    while time.monotonic() < deadline:
        moving = mc.is_moving()  # 查询当前是否在运动（1=运动中，0=停止，-1=错误）
        if isinstance(moving, int) and moving == 0:
            settled += 1  # 确认停止一次，计数加 1
            if settled >= 3:  # 连续 3 次确认停止，防止偶发串口抖动误判
                return
        else:
            settled = 0  # 只要有一次还在动或无效，计数清零
        time.sleep(0.2)  # 每 200ms 轮询一次
    raise RuntimeError('等待机械臂停止超时')


def press_one_button(mc, name, pose, standby, repeat=1, lift_mm=30.0):
    above_coords = list(pose['coords'])  # 复制按钮按下位坐标
    above_coords[2] = round(above_coords[2] + lift_mm, 1)  # Z 轴抬高 lift_mm，作为正上方安全过渡点

    print('\n=== 执行按压：{}（共 {} 次） ==='.format(name, repeat))
    for i in range(1, repeat + 1):  # 按指定次数循环按压
        print('  [{}/{}] 1. 移动到按钮正上方 (+{:.0f}mm)：{}'.format(i, repeat, lift_mm, above_coords[:3]))
        mc.set_color(0, 160, 255)  # 亮蓝灯表示接近目标中
        mc.send_coords(above_coords, 18, 1)  # 用直线插补(mode=1)移动到按钮正上方
        wait_until_stopped(mc)  # 等待到位

        print('  [{}/{}] 2. 低速下降按压按钮（按示教关节角精准落点）...'.format(i, repeat))
        # 下压接触时直接发示教关节角，利用机械臂高重复定位精度保证落点最准
        mc.send_angles(pose['angles'], 10)
        wait_until_stopped(mc)  # 等待按压到位

        mc.set_color(0, 255, 0)  # 按下到位后亮绿灯
        print('  [{}/{}] 3. 已按下！绿灯保持 0.5 秒'.format(i, repeat))
        time.sleep(0.5)  # 保持 0.5 秒确保物理按钮可靠触发

        print('  [{}/{}] 4. 竖直抬起离开按钮...'.format(i, repeat))
        mc.set_color(0, 160, 255)  # 切回蓝灯
        mc.send_coords(above_coords, 18, 1)  # 沿直线竖直抬起，避免横移刮蹭按钮
        wait_until_stopped(mc)  # 等待抬起完成

    print('  5. 返回待机安全位...')
    mc.send_angles(standby['angles'], 20)  # 按关节角安全返回待机位
    wait_until_stopped(mc)  # 等待回位完成
    mc.set_color(0, 255, 0)  # 亮绿灯表示完成


def main():
    parser = argparse.ArgumentParser()  # 创建参数解析器
    parser.add_argument('--repeat', type=int, default=1, help='每个按钮连续按压次数（默认 1）')
    parser.add_argument('--lift', type=float, default=30.0, help='按钮上方安全过渡高度 mm（默认 30）')
    args = parser.parse_args()  # 解析参数

    if not DATA_FILE.exists():  # 检查是否已先运行过示教脚本
        raise ValueError('未找到示教文件 {}，请先运行 python3 10_button_press_teach.py'.format(DATA_FILE.name))

    data = json.loads(DATA_FILE.read_text(encoding='utf-8'))  # 读取示教 JSON 数据
    standby = data['standby']  # 取出待机安全位
    buttons = data.get('buttons') or {'button1': data['button']}  # 兼容新旧两种 JSON 格式

    mc = MyCobot280(PORT, BAUD)  # 建立机械臂串口连接
    try:
        # 示教后首次运行，或者检测到舵机未使能时，先执行安全锁定流程
        if data.get('needs_lock', False) or mc.is_all_servo_enable() == 0:
            countdown(3, '请继续扶稳机械臂，即将锁定当前位置')
            mc.focus_all_servos()  # 使能全部舵机
            time.sleep(0.6)  # 等待锁紧稳定
            data['needs_lock'] = False  # 清除待锁定标记并写回文件
            DATA_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
            countdown(3, '舵机已锁定！请确认能自行稳住后移开双手，即将回到待机位')
        else:
            countdown(2, '请确认周围无障碍并移开双手，即将开始按压动作')

        print('回到待机安全位...')
        mc.set_color(0, 160, 255)  # 蓝灯表示运动中
        mc.send_angles(standby['angles'], 20)  # 先回到待机安全位
        wait_until_stopped(mc)

        # 遍历字典，依次按压已示教的所有按钮（单按钮按 1 个，双按钮按 2 个）
        for name, pose in buttons.items():
            press_one_button(mc, name, pose, standby, repeat=args.repeat, lift_mm=args.lift)

        print('\n全部定点按压动作完成，已回到待机位！')
    except KeyboardInterrupt:
        mc.stop()  # 按 Ctrl+C 立刻急停
        print('\n用户中断，已停止机械臂。')
        sys.exit(130)
    finally:
        mc.close()  # 关闭串口释放资源


if __name__ == '__main__':
    main()  # 程序入口
