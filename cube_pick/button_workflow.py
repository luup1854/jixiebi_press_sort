"""复用按钮视觉和v2候选换算，吸泵流程使用已验证接线及实际到位检查。"""
import argparse
import contextlib
import hashlib
import importlib.util
import math
import os
import sys
import time
import traceback
from datetime import datetime
import numpy as np

from .settings import ROOT, load_config, digest, vector, angle_error, read_json, write_json
from .source_config import load_source, save_source, SOURCE
from .capture import compare_scene
from .guided_preview import preview
from .live_preview import LivePreview
from .guided_routes import require_pose, execute_steps, check_route, move
from .button_routes import build, observe_step
from .frame_guard import compare_frame_state
from .hardware import observation_matches
from pick_cube import print_steps, Tee
from pick_wizard import capture_observe, record_pose
from teach_release import release_for_teaching
from teach_lock import lock_for_teaching

RECEIPTS = ROOT / 'data' / 'button_style_hover.json'
TRIAL_RECEIPTS = ROOT / 'data' / 'calibration_trial_hover.json'
LEGACY = ROOT / 'reference' / 'button_workflow_original' / 'button_standalone_auto.py'
WORKFLOW_VERSION = '2026-12-04-contact-z-v27'


def vision_signature(s):
    keys = ('CAM_ID', 'RED_LO_1', 'RED_HI_1', 'RED_LO_2', 'RED_HI_2', 'MIN_AREA', 'MARKER_REAL_DIST')
    return digest({k: s[k] for k in keys})


def signature(s, cfg):
    return digest({'source': s, 'pump': cfg['pump'], 'route_version': 'joint-observe-v5-direct-taught-place',
                   'v2_source': hashlib.sha256(LEGACY.read_bytes()).hexdigest()})


def legacy_module(s):
    spec = importlib.util.spec_from_file_location('_button_visual_reference', LEGACY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # 原脚本仅定义类/函数，不执行 __main__。
    for key in ('CAM_ID', 'MIN_AREA', 'MARKER_REAL_DIST', 'approach_COORDS'):
        setattr(module, key, s[key])
    for key in ('RED_LO_1', 'RED_HI_1', 'RED_LO_2', 'RED_HI_2'):
        setattr(module, key, np.array(s[key]))
    module.ENABLE_RED, module.ENABLE_GREEN = True, False
    return module


def configuration(s):
    cfg = load_config()  # 保留此前已验证的吸泵接线。
    cfg['robot'] = {'port': s['PORT'], 'baud': s['BAUD'], 'speed': s['SPEED'], 'legacy_joint_observe': True}
    cfg['vision'].update(camera=s['CAM_ID'], min_area=s['MIN_AREA'],
                         red_ranges=[[s['RED_LO_1'], s['RED_HI_1']], [s['RED_LO_2'], s['RED_HI_2']]])
    for lo, hi in cfg['vision']['red_ranges']:
        if not vector(lo, 3) or not vector(hi, 3) or any(not 0 <= a <= b <= m for a,b,m in zip(lo, hi, (179,255,255))):
            raise ValueError('主文件HSV无效，请重新取色并保存')
    cfg['site'].update(workspace_min_mm=s['WORKSPACE_MIN_MM'], workspace_max_mm=s['WORKSPACE_MAX_MM'])
    return cfg


def taught_data(s, cfg):
    if type(s['MARKER_REAL_DIST']) not in (int,float) or not math.isfinite(s['MARKER_REAL_DIST']) or s['MARKER_REAL_DIST'] <= 0:
        raise ValueError('尚未填写实测标签中心距，请先运行位置记录命令')
    if s['TEACH_VISION_KEY'] != vision_signature(s):
        raise ValueError('尚未记录位置，或取色/标签距离/相机已改变，请重新记录三个位置')
    def pose(name):
        a, c = s[name+'_ANGLES'], s[name+'_COORDS']
        if not vector(a, 6) or not vector(c, 6):
            raise ValueError('位置记录不完整：'+name)
        return {'angles': a, 'coords': c, 'frame_state': s['TEACH_FRAME_STATE']}
    scene = s['observion_VISION']
    compare_scene(scene, scene)
    if not vector(scene.get('pixel'), 2):
        raise ValueError('观察画面缺少方块像素')
    data = {'observe': {'pose': pose('observion'), 'scene': scene},
            'contact_reference': pose('approach'), 'place': pose('place')}
    if type(s['LIFT_MM']) not in (int,float) or not math.isfinite(s['LIFT_MM']) or s['LIFT_MM'] < 30:
        raise ValueError('LIFT_MM需至少30 mm')
    cfg['site']['safe_z_mm'] = max(s['observion_COORDS'][2], s['approach_COORDS'][2]+s['LIFT_MM'], s['place_COORDS'][2]+s['LIFT_MM'])
    cfg['site']['button_lift_mm'] = s['LIFT_MM']
    return data


def marker_geometry(scene, distance):
    points = np.asarray(scene['markers'], dtype=float)
    a, b = points[:4].mean(axis=0), points[4:].mean(axis=0)
    px_distance = float(np.linalg.norm(a-b))
    if px_distance < 1:
        raise ValueError('标签中心重合，无法换算')
    midpoint = (a+b)/2
    return midpoint[0], midpoint[1], distance/px_distance


def check_button_scene(expected, actual):
    """按钮兼容流程只校验数据/尺寸；标签像素偏移不再作为停止门槛。"""
    compare_scene(expected, expected)
    compare_scene(actual, actual)
    if expected['frame_shape'] != actual['frame_shape']:
        raise ValueError('分辨率变化，请重录观察位')
    if not vector(actual.get('pixel'), 2):
        raise ValueError('红块像素数据无效')
    marker_geometry(actual, 1.0)  # 仅校验中心不重合，不用于定位比例。


def candidate_xy(s, scene, legacy=None):
    ref = s['observion_VISION']
    check_button_scene(ref, scene)
    if s.get('_xy_model') is not None:
        from .button_calibration import predict
        return predict(s['_xy_model'], scene)[0]
    module = legacy or legacy_module(s)
    cx, cy, ratio = marker_geometry(ref, s['MARKER_REAL_DIST'])
    center = module.calculate_center(*ref['pixel'], cx, cy, ratio)
    cx, cy, ratio = marker_geometry(scene, s['MARKER_REAL_DIST'])
    return [float(x) for x in module.pixel_to_robot(*scene['pixel'], cx, cy, ratio, center)]


def capture_target(robot, cfg, data, live):
    robot.require_observe(data['observe']['pose'])
    reference = data['observe']['scene']
    scene = live.acquire(validate=lambda f: check_button_scene(reference, f))
    robot.require_observe(data['observe']['pose'])
    delta = np.linalg.norm(np.asarray(scene['markers'])-np.asarray(reference['markers']), axis=1).max()
    print('标签相对记录画面最大偏移：{:.1f}px（仅显示，不按3px拦截）。'.format(delta), flush=True)
    return scene


# 排除放置中心附近，避免循环抓回已经放好的红块；单位为候选机器人XY毫米。
PLACE_EXCLUSION_MM = 30.0


def pickup_filter(s, cfg, data):
    legacy = legacy_module(s)
    def eligible(scene):
        try:
            xy = candidate_xy(s, scene, legacy)
            places = [data['place']] + ([data['green_place']] if 'green_place' in data else [])
            if any(math.dist(xy, p['coords'][:2]) <= PLACE_EXCLUSION_MM for p in places):
                return False
            build(cfg, color_data(data, scene.get('color', 'red')), xy, s['approach_COORDS'][2])
            return True
        except (ValueError, TypeError, KeyError):
            return False
    return eligible


def color_data(data, color):
    if color == 'red':
        return data
    if color != 'green' or 'green_place' not in data:
        raise ValueError('绿色放置位尚未记录')
    return dict(data, place=data['green_place'])


def configure_color_sort(s, cfg, data):
    lo, hi = s.get('GREEN_LO'), s.get('GREEN_HI')
    if not vector(lo, 3) or not vector(hi, 3) or any(not 0 <= a <= b <= m for a,b,m in zip(lo,hi,(179,255,255))):
        raise ValueError('请先取色并保存绿色HSV：hsv_picker.py --color green')
    pose = {'angles': s.get('green_place_ANGLES'), 'coords': s.get('green_place_COORDS'),
            'frame_state': s.get('green_place_FRAME_STATE')}
    if not vector(pose['angles'], 6) or not vector(pose['coords'], 6) or not isinstance(pose['frame_state'], dict):
        raise ValueError('请先记录绿色放置位：button_teach_positions.py --green-place')
    compare_frame_state(data['observe']['pose']['frame_state'], pose['frame_state'])
    cfg['vision']['green_ranges'] = [[lo, hi]]
    cfg['site']['safe_z_mm'] = max(cfg['site']['safe_z_mm'], pose['coords'][2] + s['LIFT_MM'])
    data['green_place'] = pose


def countdown(seconds, message, live=None):
    print(message + '（无需输入，Ctrl+C取消）', flush=True)
    for remaining in range(seconds, 0, -1):
        print('{}…'.format(remaining), flush=True)
        if live is None:
            time.sleep(1)
        else:
            live.tick('Motion starts in {}s - q cancel'.format(remaining))
            live.wait(1)


def startup(robot, cfg, data, return_only=False):
    current = robot.snapshot()
    compare_frame_state(data['observe']['pose']['frame_state'], current['frame_state'])
    at_observe = observation_matches(current, data['observe']['pose'], cfg)
    known = (data['contact_reference'], data['place']) + ((data['green_place'],) if 'green_place' in data else ())
    if not return_only and not at_observe and not any(math.dist(p['coords'][:3], current['coords'][:3]) <= 3 and
               angle_error(p['coords'][3:], current['coords'][3:]) <= 3 and
               angle_error(p['angles'], current['angles']) <= 3 for p in known):
        raise ValueError('当前不在记录位置附近；若是上次动作中断，请检查关节回位路径后先运行 --return-only')
    route = [observe_step(data['observe']['pose'])]
    check_route(cfg, [move('当前点数值检查',current['coords'])]+route)
    robot.validate_route(route)
    print('当前坐标：{}'.format(current['coords']))
    print('回位与原按钮版一致：send_angles，目标关节角={}'.format(data['observe']['pose']['angles']))
    print('关节回位轨迹不是末端直线；请核对整臂、相机、气管路径，移开障碍。')
    if return_only:
        enabled = robot.mc.is_all_servo_enable()
        if type(enabled) is not int or enabled not in (0,1):
            raise RuntimeError('无法确认舵机使能状态，未发送回位指令')
        if enabled == 0:
            print('取消倒计时：锁定并确认就绪后立即回观察位。', flush=True)
            require_pose(robot, current)
            lock_for_teaching(robot)
        else:
            print('舵机已使能，无倒计时、不重复锁定；检查后直接回观察位。', flush=True)
        robot.require_ready()
        require_pose(robot, current)
        execute_steps(robot, cfg, route)
        robot.require_observe(data['observe']['pose'])
        return
    countdown(3, '即将锁定当前位置，请继续扶稳')
    require_pose(robot, current)
    lock_for_teaching(robot)
    countdown(3, '舵机已锁定并核验姿态稳定。确认能自行保持后移开双手，倒计时结束自动返回观察位')
    require_pose(robot, current)
    execute_steps(robot, cfg, route)
    robot.require_observe(data['observe']['pose'])


def target_route(cfg, data, xy, grasp_z, trial=False):
    route = build(cfg, data, xy, grasp_z)
    if trial:
        # 仅供候选模型上方试走；停留期间仍刷新预览并响应取消。
        route['hover'].insert(1, {'action':'wait', 'label':'上方停留2秒，观察吸嘴对准情况', 'seconds':2.0})
        check_route(cfg, route['hover'])
    return route


def main():
    parser = argparse.ArgumentParser(description='按钮流程吸附版；旧v2换算、稳定识别、持续预览')
    parser.add_argument('--version', action='version', version=WORKFLOW_VERSION)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--approach-only', action='store_true', help='上电返回观察位，实测候选目标上方，不启泵')
    modes.add_argument('--execute', action='store_true', help='循环识别吸取，每次放到同一位置并回观察位；无目标时等待，q退出')
    parser.add_argument('--once', action='store_true', help='配合--execute，仅搬运一件后保持预览')
    parser.add_argument('--sort-colors', action='store_true', help='红绿方块分别放到各自示教的放置位')
    localization = parser.add_mutually_exclusive_group()
    localization.add_argument('--calibrated', action='store_true',
                        help='显式使用已通过验证的多点模型；默认始终使用旧版v2')
    localization.add_argument('--trial-calibration', action='store_true',
                        help='仅配合--approach-only：使用当前多点候选模型试走，不要求精度验证通过，不保存为正式模型')
    modes.add_argument('--return-only', action='store_true', help='仅按记录关节角回观察位；允许恢复中断位置，不开相机、不启泵')
    args = parser.parse_args()
    if args.once and not args.execute:
        parser.error('--once须配合--execute')
    if args.trial_calibration and not args.approach_only:
        parser.error('--trial-calibration只能配合--approach-only，不能下降、吸气或搬运')
    s = load_source()
    cfg = configuration(s)
    from .button_calibration import load_model, fit_samples, SAMPLES
    # 返回示教观察位不使用图像模型；重新采点期间旧模型失效也必须能单独回位。
    if args.trial_calibration:
        model = fit_samples(read_json(SAMPLES), s, cfg, diagnostics_only=True)
        print('多点候选模型上方试走：{}个配对点；{}配准 + {}换算。'.format(
            len(model['point_names']), model['registration_method'], model['mapping_method']), flush=True)
        print('最大离线误差={:.2f}mm；此命令不启用正式模型，只到上方、停2秒、回观察位；不下降、不启泵。'.format(
            model['max_error_mm']), flush=True)
        for issue in model['quality_issues']:
            print('候选模型未通过项（本次仅试走）：'+issue, flush=True)
    elif args.calibrated and not args.return_only:
        model = load_model(s)
        if model is None:
            raise ValueError('没有已通过验证的多点模型；不加--calibrated则使用旧版v2')
    else:
        model = None
        s.pop('_xy_model', None)
        if not args.return_only:
            print('定位选择：旧版v2；本次不读取或拟合九点模型。', flush=True)
    if model is not None:
        s['_xy_model'] = model
    if args.execute:
        cfg['robot']['cartesian_wait_stopped'] = True
    if not args.return_only and not os.environ.get('DISPLAY'):
        raise ValueError('请使用 DISPLAY=:0 在桌面终端运行')
    if not args.approach_only and not args.execute and not args.return_only:
        while True:
            scene = preview(cfg, teaching=True)
            try:
                taught_data(s, cfg)
                print('Pixel={}，候选XY={}（{}，需实测）'.format(scene['pixel'], candidate_xy(s, scene),
                      '多点标定' if model is not None else '旧v2公式'))
            except ValueError as error:
                print('仅预览：{}'.format(error))
    data = taught_data(s, cfg)
    if args.sort_colors:
        configure_color_sort(s, cfg, data)
        print('红绿分拣：红色优先；红、绿方块各用对应放置位，抓取高度共用。', flush=True)
    key = signature(s, cfg)
    receipt_path = TRIAL_RECEIPTS if args.trial_calibration else RECEIPTS
    records = read_json(receipt_path) if args.approach_only and receipt_path.exists() else []
    if args.execute:
        from .hardware import validate_pump
        validate_pump(cfg)
        if read_json(ROOT/'data'/'pump_passed.json').get('pump_key') != digest(cfg['pump']):
            raise ValueError('吸泵配置尚未通过空载测试')
    # 校验示教位置附近完整路线，然后才连接串口。
    if not args.return_only:
        build(cfg, data, s['approach_COORDS'][:2], s['approach_COORDS'][2])
    from .hardware import Robot
    robot = Robot(cfg)
    live = None
    try:
        if args.return_only:
            startup(robot, cfg, data, return_only=True)
            print('仅回观察位测试完成；未启动相机或吸泵。')
            return
        startup(robot, cfg, data)
        live = LivePreview(cfg)
        robot.ui_tick, robot.ui_wait = live.tick, live.wait
        if args.execute:
            live.target_filter = pickup_filter(s, cfg, data)
            print('循环取料：每轮重新定位，放置位固定；排除放置中心附近30mm。无可抓红块时等待，q退出。')
        print('观察位识别中。方块及标签0、1稳定约2秒后生成目标；全过程保持预览。')
        mapping = ('多点{}换算 + {}标签配准'.format(model.get('mapping_method','projective'),
                   model.get('registration_method','projective')) if model is not None
                   else '旧v2固定系数 + 一个吸附参考点')
        if args.trial_calibration:
            mapping = '试走候选模型（未正式启用）：'+mapping
        print('当前定位：{}；标签0、1中心距{:g}mm。'.format(mapping, s['MARKER_REAL_DIST']))
        print('相机固定在末端：方块顶面与标签不共面，剩余视差和机械臂落点误差仍需实测。')
        if model is None:
            print('本次使用旧版v2：原参考点附近对准不能证明换位置准确。运行 calibrate_xy.py report 排查。')
        completed = 0
        while True:
            scene = capture_target(robot, cfg, data, live)
            xy = candidate_xy(s, scene)
            color = scene.get('color') if args.sort_colors else 'red'
            route = target_route(cfg, color_data(data, color), xy, s['approach_COORDS'][2], trial=args.trial_calibration)
            stage = 'pick' if args.execute else 'hover'
            robot.validate_route(route[stage])
            print('候选目标 颜色={} XY={}；来源：{}'.format(color, xy, mapping))
            print_steps(route, stage)
            if not args.execute:
                countdown(3, '即将执行上方测试，请离开运动范围', live)
                # 上方测试倒计时后重新取得目标；执行模式直接使用本次稳定目标。
                scene = capture_target(robot, cfg, data, live)
            xy = candidate_xy(s, scene)
            if model is not None:
                from .button_calibration import predict
                _, diagnostic = predict(model, scene)
                print('定位模型诊断：{}'.format(diagnostic), flush=True)
                if not diagnostic['inside_calibration']:
                    print('目标在采点范围外：当前为未验证的外推位置；未按区域停止。', flush=True)
            color = scene.get('color') if args.sort_colors else 'red'
            route = target_route(cfg, color_data(data, color), xy, s['approach_COORDS'][2], trial=args.trial_calibration)
            robot.validate_route(route[stage])
            print('最终稳定目标 颜色={} XY={}，执行以下已检查路径：'.format(color, xy), flush=True)
            print_steps(route, stage)
            execute_steps(robot, cfg, route[stage], use_pump=args.execute)
            robot.require_observe(data['observe']['pose'])
            if args.approach_only:
                records.append({'signature': key, 'xy': xy, 'pixel': scene['pixel'], 'checked_at': time.time(),
                                'status': 'trial_motion_completed_alignment_not_measured' if args.trial_calibration
                                          else 'motion_completed_alignment_not_measured',
                                'trial_calibration': args.trial_calibration})
                write_json(receipt_path, records[-100:])
                if args.trial_calibration:
                    print('候选模型试走完成，结果单独留档；未测量实际对准误差，未启用正式模型。')
                    print('更换红块位置后可再次运行同一试走命令；--execute不会使用本次候选模型。')
                else:
                    print('此目标的上方运动完成并自动留档；软件未测量吸嘴是否对准。')
                    print('现场看到确实对准后，再运行 --execute；无需输入确认文字。')
            else:
                print('第{}件动作完成；没有持物传感器，请现场确认吸取结果。'.format(completed+1))
            completed += 1
            if not args.execute or args.once:
                break
            print('已回观察位，重新识别下一块；没有可抓目标时保持预览等待，q退出。', flush=True)
        live.idle()
    finally:
        try:
            if live is not None:
                live.close()
        finally:
            robot.close()


def teach():
    parser = argparse.ArgumentParser(description='吸附位置记录：观察、吸附接触、红色及绿色放置位')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--three-points', action='store_true', help='记录观察、吸附及红色放置位；默认模式')
    modes.add_argument('--four-points', action='store_true', help='连续记录观察、吸附、红色放置及绿色放置位')
    modes.add_argument('--green-place', action='store_true', help='仅松电手动记录绿色放置位')
    parser.add_argument('--marker-distance', type=float, help='可选：修改实测标签中心距(mm)；默认沿用主文件中保存的距离')
    args = parser.parse_args()
    if (not args.green_place and not os.environ.get('DISPLAY')) or not sys.stdin.isatty():
        raise ValueError('请在图形桌面的交互终端运行')
    s = load_source()
    distance = args.marker_distance if args.marker_distance is not None else s['MARKER_REAL_DIST']
    if type(distance) not in (int,float) or not math.isfinite(distance) or distance <= 0:
        raise ValueError('须填写有效实测中心距')
    s['MARKER_REAL_DIST'] = distance
    print('沿用标签0、1中心距：{:g} mm；无需输入。'.format(distance), flush=True)
    cfg = configuration(s)
    from .hardware import Robot
    robot = Robot(cfg)
    records = {}
    try:
        release_for_teaching(robot.mc)
        if args.green_place:
            pose = record_pose(robot, '绿色放置位：不持物，将吸嘴摆到绿色方块放下后的顶面高度')
            compare_frame_state(s['TEACH_FRAME_STATE'], pose['frame_state'])
            backup = save_source({'green_place_ANGLES':pose['angles'], 'green_place_COORDS':pose['coords'],
                                  'green_place_FRAME_STATE':pose['frame_state']})
            print('绿色放置位已保存；原文件备份：{}'.format(backup), flush=True)
            return
        total = 4 if args.four_points else 3
        print('1/{} 观察位：红块和两个标签入镜，扶稳后在终端或画面按Enter。'.format(total))
        observe = capture_observe(robot, cfg)
        records['observion'] = observe['pose']
        print('预览已关闭；红块保持不动。')
        records['approach'] = record_pose(robot, '2/{} 吸附位：吸嘴中心轻贴同一红块顶面，不压迫'.format(total))
        records['place'] = record_pose(robot, '3/{} 红色放置位：不持物，按方块放下后的顶面高度摆好吸嘴'.format(total))
        if args.four_points:
            records['green_place'] = record_pose(robot, '4/4 绿色放置位：不持物，按方块放下后的顶面高度摆好吸嘴')
        for pose in records.values():
            compare_frame_state(observe['pose']['frame_state'], pose['frame_state'])
        changes = {'MARKER_REAL_DIST': distance, 'observion_VISION': observe['scene'],
                   'TEACH_FRAME_STATE': observe['pose']['frame_state'], 'TEACH_VISION_KEY': vision_signature(s)}
        for name, pose in records.items():
            changes[name+'_ANGLES'] = pose['angles']
            changes[name+'_COORDS'] = pose['coords']
        if args.four_points:
            changes['green_place_FRAME_STATE'] = records['green_place']['frame_state']
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        write_json(ROOT/'data'/('suction_teach_'+stamp+'.json'), changes)
        backup = save_source(changes)
        print('{}个位置和观察画面已写入：{}\n修改前备份：{}'.format(total, SOURCE, backup))
        print('下一步运行 button_standalone_auto.py --approach-only{}。'.format(' --sort-colors' if args.four_points else ''))
    finally:
        robot.close()
        print('记录程序没有重新上电；请持续扶稳。可由旁人协助启动下一条命令。', flush=True)


def run_with_log(action=main):
    logs = ROOT/'logs'
    logs.mkdir(exist_ok=True)
    path = logs/('button_style_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log')
    with path.open('x', encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                print('运行日志：{}'.format(path), flush=True)
                print('程序版本：{}；入口：{}'.format(WORKFLOW_VERSION, SOURCE), flush=True)
                action()
            except KeyboardInterrupt:
                print('用户退出。若仍处于松电状态，请持续扶稳。')
                sys.exit(130)
            except Exception:
                traceback.print_exc()
                sys.exit(1)
