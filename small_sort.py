#!/usr/bin/env python3
"""新场地四色小方块。无参数运行会立即松电，请先扶稳机械臂。"""
import argparse
import fcntl
import math
import sys
import time

import cv2

from cube_pick.guided_routes import check_route, execute_steps
from cube_pick.button_routes import observe_step
from cube_pick.settings import ROOT, write_json
from cube_pick.small_controls import color_picker, marker_audit, preview
from cube_pick.small_session import (pump_test, release_manually, require_no_hold, robot_connection,
                                     run_motion)
from cube_pick.small_site import (CONFIG, HOLD, MODELS, TEACH, active_points, check_pose, fit_planes,
                                  group, load_site, load_teach, point_key, reference_patches,
                                  require_observe, require_site, view_key)
from cube_pick.small_vision import (COLORS, NAMES, ViewCheck, camera, frame_from, require_display,
                                    save_reference, select_rect, stable_target)


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError('须为正整数')
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='命令', required=True)

    def command(name, help_text):
        return sub.add_parser(name, help=help_text)

    command('状态', '列出新场地配置和记录状态')
    command('预览', 'USB 原画面、实际 ROI 和轮廓，不连接机械臂').add_argument('--张数', type=positive)
    command('框选', '从 USB 实时画面框选小方块实际取料区')
    command('取色', '鼠标采样、编辑 HSV 并保存').add_argument('颜色', choices=COLORS)
    command('查码', '每次放一个物块，报告指定码字典 30 帧的检测结果').add_argument('--字典', default='DICT_4X4_50')
    command('松电', '扶稳机械臂后松电，用于手扶示教').add_argument(
        '--无阻尼', action='store_true', help='通过本机 SDK 显式取消舵机阻尼')
    command('锁定', '扶稳机械臂后锁定当前姿态')
    command('观察位', '只读记录当前观察位关节角和坐标')
    command('视角基准', '从观察位选两处固定场地图样')
    command('仓口', '只读记录某色仓口释放位').add_argument('颜色', choices=COLORS)
    image = command('记录像素', '在观察位单放一块，记录标定或固定取料点像素')
    image.add_argument('点名')
    image.add_argument('--验证', action='store_true', help='自由摆放标定的独立验证点')
    image.add_argument('--重录', action='store_true', help='使用同名覆盖当前配对')
    command('记录接触', '只读记录同名取料点的实际吸附位').add_argument('点名')
    command('标定', '自由摆放：每组 6 个拟合点和 3 个验证点').add_argument(
        '--方法', choices=('projective', 'affine'), default='projective')
    command('回观察位', '按示教关节角回观察位，现场须先核对起点和路径')
    command('空载仓', '观察位到指定仓口再返回，不启泵').add_argument('颜色', choices=COLORS)
    command('空载泵测试', '机械臂不动，实测吸气和泄气并记录')
    command('停泵泄气', '中断后现场接住方块，再手动停泵泄气')
    for name, description in (
        ('定位预览', '只读显示稳定目标像素及吸附坐标'),
        ('上方试走', '到目标上方停留并回观察位，复测像素中心'),
        ('单次吸放', '只走一件完整分拣'),
        ('循环分拣', '每轮回观察位后再找下一件，Ctrl+C 停止'),
    ):
        p = command(name, description)
        p.add_argument('颜色', choices=COLORS, nargs='?', help='省略时识别任意颜色')
        p.add_argument('--窗口', action='store_true', help='显示预览，按 q 停止')
        if name == '上方试走':
            p.add_argument('--次数', type=positive, default=3)
        if name == '循环分拣':
            p.add_argument('--件数', type=positive, help='完成指定件数后停止')
    args = parser.parse_args(['松电', '--无阻尼'] if len(sys.argv) == 1 else None)
    if hasattr(args, '颜色'):
        args.颜色 = COLORS.get(args.颜色)
    if args.命令 == '单次吸放':
        args.件数 = 1
    return args


def recording(cfg, data, args):
    name = args.命令
    vision = cfg['vision']
    if name == '观察位':
        with robot_connection(cfg) as robot:
            pose = robot.snapshot(teaching=True)
        check_pose(cfg, pose, pose)
        data['observe'] = pose
    elif name == '仓口':
        observe = require_observe(data)
        with robot_connection(cfg) as robot:
            pose = robot.snapshot(teaching=True)
        check_pose(cfg, observe, pose)
        data['boxes'][args.颜色] = pose
    elif name == '视角基准':
        require_display()
        require_site(cfg)
        with robot_connection(cfg) as robot, camera(vision) as cap:
            robot.require_observe(require_observe(data))
            frame = frame_from(cap, vision)
        print('依次框选两处相隔的固定印字或台面特征。避开取料区、料盒和运动件。', flush=True)
        refs = []
        x, y, w, h = vision['roi']
        for idx in range(1, 3):
            rect = select_rect(frame, 'Fixed reference {}'.format(idx))
            a, b, u, v = rect
            if a < x+w and a+u > x and b < y+h and b+v > y:
                raise ValueError('视角基准与取料 ROI 重叠')
            if refs and math.dist(rect[:2], refs[0]['rect'][:2]) < 40:
                raise ValueError('两个视角基准应相隔至少 40 像素')
            refs.append(save_reference(frame, rect))
        data['view'] = {'key': view_key(cfg, data), 'patches': refs}
    elif name == '记录像素':
        require_site(cfg, full=True)
        if args.验证 and cfg['site']['mode'] == 'fixed':
            raise ValueError('固定取料点无需独立平面验证点')
        if args.点名 in active_points(cfg, data) and not args.重录:
            raise ValueError('同名点已存在，需要覆盖时加 --重录')
        view = ViewCheck(reference_patches(cfg, data), vision)
        with robot_connection(cfg) as robot, camera(vision) as cap:
            robot.require_observe(require_observe(data))
            target = stable_target(cap, vision, lambda items: items[0] if len(items) == 1 else None, view)
        if target is None:
            raise ValueError('请在 ROI 内只摆放一个合格且稳定的小方块')
        data['points'][args.点名] = {'key': point_key(cfg, data), 'plane': group(cfg, target['color']),
                                  'role': 'validation' if args.验证 else 'train',
                                  'scene': {k: target[k] for k in ('pixel', 'color', 'frame_shape')},
                                  'at': time.time()}
        print('已记录{}块中心 {}。保持方块不动，再示教同名接触位。'.format(
            NAMES[target['color']], target['pixel']))
    else:
        require_site(cfg, full=True)
        point = active_points(cfg, data).get(args.点名)
        if point is None or 'pose' in point or not 0 <= time.time()-point['at'] <= 1200:
            raise ValueError('点名没有待配对的像素，已配对或像素记录超过 20 分钟')
        with robot_connection(cfg) as robot:
            pose = robot.snapshot(teaching=True)
        check_pose(cfg, require_observe(data), pose)
        point['pose'] = pose
        print('吸附坐标 {}，关节角 {}'.format(pose['coords'], pose['angles']))
    write_json(TEACH, data)
    print('已保存 {} 到 {}'.format(name, TEACH.relative_to(ROOT)), flush=True)


def main(args):
    cfg, data = load_site(), load_teach()
    name, v = args.命令, cfg['vision']
    if name == '状态':
        print('取料方式={}  相机安装={}  ROI={}  HSV={}  面积={}'.format(
            cfg['site']['mode'], cfg['site']['mounting'], v['roi'],
            list(v['hsv']), list(v['area_px'])))
        print('观察位={}  视角基准={}  仓口={}  记录点={}  平面模型={}  可能持物={}'.format(
            'observe' in data, 'view' in data, list(data['boxes']), list(data['points']),
            MODELS.exists(), HOLD.exists()))
    elif name == '预览':
        preview(v, args.张数)
    elif name == '框选':
        require_display()
        with camera(v) as cap:
            frame = frame_from(cap, v)
        v['roi'] = select_rect(frame, 'Select small cube pickup ROI')
        write_json(CONFIG, cfg)
        print('取料 ROI 已保存：', v['roi'])
    elif name == '取色':
        ranges = color_picker(v, args.颜色)
        if ranges is not None:
            v['hsv'][args.颜色] = ranges
            write_json(CONFIG, cfg)
            print('{}色 HSV 已保存：{}'.format(NAMES[args.颜色], ranges))
    elif name == '查码':
        marker_audit(v, args.字典)
    elif name == '停泵泄气':
        release_manually(cfg)
    else:
        require_no_hold()
        if name in ('观察位', '视角基准', '仓口', '记录像素', '记录接触'):
            recording(cfg, data, args)
        elif name == '标定':
            require_site(cfg, full=True)
            if cfg['site']['mode'] != 'planar':
                raise ValueError('当前是固定取料点模式，使用已配对的接触位')
            write_json(MODELS, fit_planes(cfg, data, args.方法))
            print('所有组标定通过。')
        elif name in ('松电', '锁定', '回观察位', '空载仓'):
            with robot_connection(cfg) as robot:
                if name == '松电':
                    from teach_release import release_for_teaching
                    release_for_teaching(robot.mc, undamped=args.无阻尼, immediate=True)
                elif name == '锁定':
                    from teach_lock import lock_for_teaching
                    lock_for_teaching(robot)
                else:
                    obs = require_observe(data)
                    steps = [observe_step(obs)]
                    if name == '回观察位':
                        current = robot.snapshot()
                        check_pose(cfg, obs, current)
                    else:
                        robot.require_observe(obs)
                        pose = data['boxes'].get(args.颜色)
                        if pose is None:
                            raise ValueError('请先示教该颜色仓口')
                        check_pose(cfg, obs, pose)
                        steps.insert(0, {'action': 'joint', 'pose': pose, 'label': '空载到仓口'})
                    check_route(cfg, steps)
                    execute_steps(robot, cfg, steps)
        elif name == '空载泵测试':
            pump_test(cfg)
        else:
            run_motion(cfg, data, args)


if __name__ == '__main__':
    try:
        args = parse_args()
        with (ROOT / '.small_sort.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('新场地已有分拣程序运行，请先退出')
            main(args)
    except (Exception, KeyboardInterrupt) as error:
        print('操作中止：{}'.format(error or '现场停止'), file=sys.stderr, flush=True)
        if HOLD.exists():
            print('可能仍有持物。现场接住后运行「停泵泄气」。', file=sys.stderr, flush=True)
        sys.exit(1)
    finally:
        cv2.destroyAllWindows()
