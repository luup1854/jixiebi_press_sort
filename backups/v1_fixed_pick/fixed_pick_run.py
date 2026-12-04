#!/usr/bin/env python3
"""无视觉单次吸放执行：自动锁定 -> 回观察位 -> 吸附位吸取 -> 回观察位 -> 放置位放块 -> 回观察位。"""
import argparse
import fcntl
import math
import sys
import time

from cube_pick.button_routes import observe_step
from cube_pick.frame_guard import compare_frame_state
from cube_pick.guided_routes import check_route, execute_steps, move
from cube_pick.hardware import Pump, Robot, observation_matches, validate_pump
from cube_pick.settings import ROOT, angle_error, read_json, vector, write_json
from cube_pick.small_session import HeldPump, require_no_hold
from cube_pick.small_site import CONFIG, DATA, HOLD

TEACH_FILE = DATA / 'fixed_pick_teach.json'
DEFAULT_MIN_MM = [-281.45, -281.45, -70.0]
DEFAULT_MAX_MM = [281.45, 281.45, 412.67]


def load_cfg(use_pump=True):
    cfg = read_json(CONFIG)
    cfg['robot'] = dict(cfg['robot'], legacy_joint_observe=True, cartesian_wait_stopped=use_pump)
    site = dict(cfg['site'])
    if site.get('workspace_min_mm') is None:
        site['workspace_min_mm'] = list(DEFAULT_MIN_MM)
    if site.get('workspace_max_mm') is None:
        site['workspace_max_mm'] = list(DEFAULT_MAX_MM)
    cfg['site'] = site
    return cfg


def load_teach():
    if not TEACH_FILE.exists():
        raise ValueError('尚未找到三点示教文件 {}，请先运行 fixed_pick_teach.py'.format(TEACH_FILE.relative_to(ROOT)))
    data = read_json(TEACH_FILE)
    for key, label in (('observe', '观察位'), ('pick', '吸取位置'), ('place', '放置位置')):
        pose = data.get(key)
        if not isinstance(pose, dict) or not vector(pose.get('coords'), 6) or not vector(pose.get('angles'), 6):
            raise ValueError('示教数据不完整（缺少 {}），请重新运行 fixed_pick_teach.py'.format(label))
    compare_frame_state(data['observe']['frame_state'], data['pick']['frame_state'])
    compare_frame_state(data['observe']['frame_state'], data['place']['frame_state'])
    return data


def countdown(seconds, message):
    print(message + '（Ctrl+C 取消）', flush=True)
    for remaining in range(seconds, 0, -1):
        print('{}…'.format(remaining), flush=True)
        time.sleep(1)


def lock_if_needed_and_go_observe(robot, cfg, data):
    observe = data['observe']
    enabled = robot.mc.is_all_servo_enable()
    if type(enabled) is not int or enabled not in (0, 1):
        raise RuntimeError('无法确认舵机使能状态（返回={}），未执行运动'.format(enabled))

    if enabled == 0 or data.get('needs_lock', False):
        countdown(3, '请继续扶稳机械臂，即将锁定当前位置')
        before = robot.snapshot(teaching=True)
        robot.mc.focus_all_servos()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = robot.mc.is_all_servo_enable()
            if type(state) is int and state == 1:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError('未确认全部舵机使能，请继续扶稳，未自动松电或运动')
        after = robot.snapshot()
        if (angle_error(before['angles'], after['angles']) > 3.0 or
                math.dist(before['coords'][:3], after['coords'][:3]) > 5.0):
            raise RuntimeError('锁定前后姿态变化偏大（角度差 {:.2f}°，位移 {:.2f}mm），请核对现场后再试'.format(
                angle_error(before['angles'], after['angles']),
                math.dist(before['coords'][:3], after['coords'][:3])))
        data['needs_lock'] = False
        write_json(TEACH_FILE, data)
        countdown(3, '舵机已锁定！请确认机械臂能自行保持后移开双手，即将按关节角回到观察位')
        current = robot.snapshot()
    else:
        robot.require_ready()
        current = robot.snapshot()
        if observation_matches(current, observe, cfg):
            countdown(2, '当前已在观察位，请确认周围无障碍并移开双手，即将开始吸取放置')
            return
        countdown(3, '舵机已锁定，请确认路径畅通并移开双手，即将按关节角先回到观察位')

    compare_frame_state(observe['frame_state'], current['frame_state'])
    back = [observe_step(observe)]
    check_route(cfg, [move('当前点检查', current['coords'])] + back)
    robot.validate_route(back)
    execute_steps(robot, cfg, back, use_pump=False)
    robot.require_observe(observe)
    print('已回到观察位。', flush=True)


def build_cycle_steps(cfg, data, use_pump=True, lift_mm=30.0, use_coords_pick=False):
    if lift_mm < 30.0:
        raise ValueError('抬起高度 --lift 至少为 30 mm')
    observe, pick, place = data['observe'], data['pick'], data['place']
    contact = list(pick['coords'])
    hover = list(contact)
    hover[2] = round(contact[2] + lift_mm, 2)
    while hover[2] - contact[2] < 30.0:
        hover[2] = round(hover[2] + 0.1, 2)

    above = dict(move('到小方块正上方 (+{:.0f}mm)'.format(lift_mm), hover),
                 arrival={'kind': 'clearance', 'surface_z': contact[2]})
    if use_coords_pick:
        descent = dict(move('按坐标低速下降到小方块上表面', contact),
                       arrival={'kind': 'suction_contact'})
    else:
        descent = {'action': 'joint', 'label': '按示教关节角下降到小方块上表面', 'pose': pick}
    retreat = dict(above, label='保持吸气，竖直抬到方块上方')
    back = observe_step(observe)
    carry_observe = dict(back, label='保持吸气，带方块按关节角回到观察位')
    to_place = {'action': 'joint', 'label': '按示教关节角到仓库正上方', 'pose': place}

    if use_pump:
        steps = [
            above,
            descent,
            {'action': 'pump_on', 'label': '启动吸泵吸附小方块'},
            retreat,
            carry_observe,
            {'action': 'wait', 'label': '观察位保持吸气 0.5 秒', 'seconds': 0.5},
            to_place,
            {'action': 'release', 'label': '在仓库正上方停泵泄气放置'},
            back,
        ]
    else:
        steps = [
            above,
            {'action': 'wait', 'label': '方块上方停留 2 秒（不启泵测试）', 'seconds': 2.0},
            back,
            to_place,
            {'action': 'wait', 'label': '仓库正上方停留 1 秒（不启泵测试）', 'seconds': 1.0},
            back,
        ]
    check_route(cfg, [back] + steps)
    return steps


def stop_pump_manually(cfg):
    validate_pump(cfg)
    if HOLD.exists() and read_json(HOLD)['pump'] != cfg['pump']:
        raise ValueError('当前泵配置与中断时不一致，请核对接线')
    pump = Pump(cfg)
    try:
        pump.release()
        if HOLD.exists():
            HOLD.unlink()
    finally:
        pump.close()
    print('已停泵并泄气，机械臂保持当前位置。', flush=True)


def tune_pick_pose(robot, cfg, data, lift_mm=30.0):
    """上电实测微调吸附位：在带电承载状态下对准方块正中心并复测。"""
    observe, pick = data['observe'], data['pick']
    cmd_angles = list(pick['angles'])
    cmd_coords = list(pick['coords'])

    def hover_coords_for(coords):
        h = list(coords)
        h[2] = round(coords[2] + lift_mm, 2)
        while h[2] - coords[2] < 30.0:
            h[2] = round(h[2] + 0.1, 2)
        return h

    def move_to_test_pick():
        hover = hover_coords_for(cmd_coords)
        test_pose = {'angles': list(cmd_angles), 'coords': list(cmd_coords), 'frame_state': pick['frame_state']}
        steps = [
            dict(move('到小方块正上方 (+{:.0f}mm)'.format(lift_mm), hover),
                 arrival={'kind': 'clearance', 'surface_z': cmd_coords[2]}),
            {'action': 'joint', 'label': '按当前指令关节角下降到吸附位', 'pose': test_pose},
        ]
        execute_steps(robot, cfg, steps, use_pump=False)

    def lift_to_observe():
        actual = robot.snapshot()
        hover = hover_coords_for(actual['coords'])
        steps = [
            dict(move('抬起离开方块', hover), arrival={'kind': 'clearance', 'surface_z': actual['coords'][2]}),
            observe_step(observe),
        ]
        execute_steps(robot, cfg, steps, use_pump=False)

    lock_if_needed_and_go_observe(robot, cfg, data)
    move_to_test_pick()
    print('\n=== 上电实测微调模式（已停在吸附位，未启泵） ===', flush=True)
    print('输入指令微调（回车执行）：', flush=True)
    print('  x <mm> / y <mm> / z <mm>  按基座坐标微调（例：x 4 或 y 3 或 z -1）', flush=True)
    print('  j1 <度> .. j5 <度>        按关节角微调（例：j1 1.5；J1约每1°移动3.6mm）', flush=True)
    print('  t                         回观察位再重新下降复测真实落点', flush=True)
    print('  ok                        保存当前指令为吸附位并回观察位', flush=True)
    print('  q                         不保存，抬起回观察位退出', flush=True)

    try:
        while True:
            actual = robot.snapshot()
            print('\n当前指令关节角：{}'.format([round(v, 2) for v in cmd_angles]), flush=True)
            print('实际反馈关节角：{}'.format([round(v, 2) for v in actual['angles']]), flush=True)
            print('实际反馈坐标：  {}'.format([round(v, 2) for v in actual['coords']]), flush=True)
            raw = input('微调指令> ').strip().lower()
            if not raw:
                continue
            if raw == 'q':
                print('取消保存，抬起回观察位...', flush=True)
                lift_to_observe()
                return
            if raw == 'ok':
                actual = robot.snapshot()
                new_pose = {
                    'angles': [round(v, 2) for v in cmd_angles],
                    'coords': [round(v, 2) for v in actual['coords']],
                    'frame_state': actual['frame_state'],
                }
                data['pick'] = new_pose
                sync = input('是否同时把放置位(place)也更新为这个位置？(y/N) ').strip().lower()
                if sync == 'y':
                    data['place'] = dict(new_pose)
                write_json(TEACH_FILE, data)
                print('已保存到 {}！正在抬起回观察位...'.format(TEACH_FILE.relative_to(ROOT)), flush=True)
                lift_to_observe()
                return
            if raw == 't':
                print('正在抬起 -> 回观察位 -> 重新下降复测...', flush=True)
                lift_to_observe()
                move_to_test_pick()
                continue
            parts = raw.split()
            if len(parts) != 2:
                print('格式不对，示例：x 4、y 3、z -1、j1 1.5、t、ok、q', flush=True)
                continue
            axis, val_str = parts
            try:
                delta = float(val_str)
            except ValueError:
                print('数值无效：{}'.format(val_str), flush=True)
                continue
            if axis in ('x', 'y', 'z'):
                idx = ('x', 'y', 'z').index(axis)
                if abs(delta) > 30:
                    print('单步坐标微调限制在 ±30 mm 内，请分步调。', flush=True)
                    continue
                before = actual
                cmd_coords[idx] = round(cmd_coords[idx] + delta, 2)
                check_route(cfg, [move('微调校验', cmd_coords)])
                robot.mc.send_coords(cmd_coords, 10, 0)
                time.sleep(1.5)
                after = robot.snapshot()
                d_angles = [after['angles'][i] - before['angles'][i] for i in range(6)]
                cmd_angles = [round(cmd_angles[i] + d_angles[i], 2) for i in range(6)]
                moved = [round(after['coords'][i] - before['coords'][i], 2) for i in range(3)]
                print('本次实际位移 ΔXYZ = {} mm（目标指令坐标={}）'.format(moved, [round(v, 1) for v in cmd_coords[:3]]), flush=True)
            elif axis in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6'):
                idx = int(axis[1]) - 1
                if abs(delta) > 15:
                    print('单步关节微调限制在 ±15° 内，请分步调。', flush=True)
                    continue
                before = actual
                cmd_angles[idx] = round(cmd_angles[idx] + delta, 2)
                robot.mc.send_angles(cmd_angles, 10)
                time.sleep(1.5)
                after = robot.snapshot()
                d_coords = [after['coords'][i] - before['coords'][i] for i in range(3)]
                for i in range(3):
                    cmd_coords[i] = round(cmd_coords[i] + d_coords[i], 2)
                print('本次实际转角 ΔJ{} = {:+.2f}°  ΔXYZ = {} mm'.format(
                    idx + 1, after['angles'][idx] - before['angles'][idx], [round(v, 2) for v in d_coords]), flush=True)
            else:
                print('未知指令：{}'.format(axis), flush=True)
    except KeyboardInterrupt:
        print('\n微调中断。机械臂保持当前位置。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-pump', action='store_true', help='不启泵空跑一遍路径（只到方块上方和仓库上方）')
    parser.add_argument('--stop-pump', action='store_true', help='中断后手接住方块，手动停泵泄气')
    parser.add_argument('--tune-pick', action='store_true', help='上电停到吸附位，键盘微调对准正中心后保存')
    parser.add_argument('--lift', type=float, default=30.0, help='方块上方过渡/抬起高度 mm，默认 30')
    parser.add_argument('--use-coords-pick', action='store_true', help='下降吸附时改用笛卡尔坐标 send_coords（默认用示教关节角 send_angles 更准）')
    args = parser.parse_args()

    cfg = load_cfg(use_pump=not args.no_pump)
    if args.stop_pump:
        stop_pump_manually(cfg)
        return

    require_no_hold()
    data = load_teach()
    if args.tune_pick:
        robot = Robot(cfg)
        try:
            tune_pick_pose(robot, cfg, data, lift_mm=args.lift)
        finally:
            robot.close()
        return

    use_pump = not args.no_pump
    if use_pump:
        validate_pump(cfg)
    steps = build_cycle_steps(cfg, data, use_pump=use_pump, lift_mm=args.lift,
                              use_coords_pick=args.use_coords_pick)

    robot = Robot(cfg)
    try:
        robot.validate_route(steps)
        lock_if_needed_and_go_observe(robot, cfg, data)
        execute_steps(robot, cfg, steps, use_pump=use_pump,
                      pump_factory=HeldPump if use_pump else None)
        robot.require_observe(data['observe'])
        print('\n完整流程执行完成：观察位 -> 吸取 -> 观察位 -> 放置 -> 观察位！', flush=True)
    finally:
        robot.close()


if __name__ == '__main__':
    try:
        with (ROOT / '.small_sort.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('已有其他机械臂控制程序正在运行，请先退出')
            main()
    except KeyboardInterrupt:
        print('\n用户中断。', flush=True)
        if HOLD.exists():
            print('可能仍吸着方块！请先手接住方块，再运行：python3 fixed_pick_run.py --stop-pump', flush=True)
        sys.exit(130)
    except Exception as error:
        print('执行中止：{}'.format(error), file=sys.stderr, flush=True)
        if HOLD.exists():
            print('可能仍吸着方块！请先手接住方块，再运行：python3 fixed_pick_run.py --stop-pump', file=sys.stderr, flush=True)
        sys.exit(1)
