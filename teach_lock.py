#!/usr/bin/env python3
"""手动摆位后使能全部舵机；不上旧目标、不回零、不操作吸泵。"""
import argparse
import math
import sys
import time
from cube_pick.settings import load_config, angle_error


def lock_for_teaching(robot):
    before = robot.snapshot()
    print('即将使能舵机，请保持支撑；锁定瞬间可能轻微调整。', flush=True)
    robot.mc.focus_all_servos()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = robot.mc.is_all_servo_enable()
        if type(state) is int and state == 1:
            break
        time.sleep(.2)
    else:
        raise RuntimeError('未确认全部舵机使能，请继续扶稳，不自动再次松电')
    after = robot.snapshot()
    if (angle_error(before['angles'], after['angles']) > 1 or
            angle_error(before['coords'][3:], after['coords'][3:]) > 1 or
            math.dist(before['coords'][:3], after['coords'][:3]) > 2):
        raise RuntimeError('锁定前后姿态发生变化，请核对现场；未记录位置，也未再次松电')
    print('舵机使能且姿态稳定；现场确认能自行保持后，再逐渐移开支撑。', flush=True)
    print('当前位置：{}'.format(after), flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from cube_pick.hardware import Robot
    robot = Robot(load_config())
    try:
        lock_for_teaching(robot)
    finally:
        robot.close()


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print('锁定检查未完成：{}。请继续扶稳，未自动松电或回零。'.format(error), flush=True)
        sys.exit(1)
