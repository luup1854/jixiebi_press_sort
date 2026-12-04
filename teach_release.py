#!/usr/bin/env python3
"""手动示教前释放舵机。须现场扶稳；不发送坐标，不控制吸泵，不自动上电。"""
import argparse
import sys
import time
from cube_pick.settings import load_config


def release_for_teaching(mc, undamped=False, immediate=False):
    mc.stop()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        moving = mc.is_moving()
        if type(moving) is int and moving == 0:
            break
        time.sleep(.15)
    else:
        raise RuntimeError('无法确认机械臂已停止，未发送释放舵机指令')
    if not immediate:
        print('即将释放全部舵机，请持续扶稳前臂和末端。', flush=True)
        for seconds in (3, 2, 1):
            print(seconds, flush=True)
            time.sleep(1)
        print('正在发送释放指令；从此刻起请按可能已松电处理。', flush=True)
    result = mc.release_all_servos(1) if undamped else mc.release_all_servos()
    time.sleep(.3)
    state = mc.is_all_servo_enable()
    if immediate:
        print('舵机使能反馈 {}'.format(state), flush=True)
    else:
        print('释放命令返回：{}；全部舵机使能反馈：{}'.format(result, state), flush=True)
        print('请保持支撑，确认关节已能轻柔移动后再摆位；若仍锁紧，不要强扳。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print('松电后机械臂可能下垂。先扶稳前臂和末端、手避开关节夹缝。')
    print('本命令无需输入确认，确认停止后倒计时 3 秒直接释放。', flush=True)
    # 复用串口连接与进程锁；构造 Robot 不上电或移动。
    from cube_pick.hardware import Robot
    robot = Robot(load_config())
    try:
        release_for_teaching(robot.mc)
    finally:
        robot.close()
        print('串口已关闭；本程序没有重新上电或回零，请继续扶稳机械臂。', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print('操作中止：{}。若释放指令已发出，机械臂可能已松电，请继续扶稳。'.format(error), flush=True)
        sys.exit(1)
