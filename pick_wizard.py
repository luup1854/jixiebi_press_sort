#!/usr/bin/env python3
"""单终端：三点示教、引导多点标定、上方验证、单件吸取搬运。"""
import argparse
import contextlib
import copy
import math
import os
import sys
import time
import traceback
from datetime import datetime

from cube_pick.settings import ROOT, load_config, read_json, write_json, digest, vector, vision_key
from cube_pick.capture import compare_scene
from cube_pick.frame_guard import compare_frame_state
from cube_pick.planar import fit, target_xy, check_teach_pose
from cube_pick.guided_routes import transfer, build, require_pose, execute_steps, check_route
from cube_pick.guided_preview import preview
from teach_release import release_for_teaching
from teach_lock import lock_for_teaching
from pick_cube import require_phrase, print_steps, site_key, Tee

SESSION = ROOT / 'data' / 'guided_teach.json'


def save(session):
    write_json(SESSION, session)


def enter(message):
    answer = input(message + '（Enter 记录，q 退出）\n').strip().lower()
    if answer == 'q':
        raise KeyboardInterrupt('用户退出')
    if answer:
        print('请仅按 Enter，未记录。', flush=True)
        return False
    return True


def record_pose(robot, message, reference=None):
    while True:
        if not enter(message):
            continue
        try:
            pose = robot.snapshot(teaching=True)
            if reference is not None:
                check_teach_pose(reference, pose)
                if abs(reference['coords'][2]-pose['coords'][2]) > 2:
                    raise ValueError('接触高度相对首点变化超过 2 mm；请检查是否对准同一高度顶面')
            print('已记录：{}'.format(pose['coords']), flush=True)
            return pose
        except (ValueError, RuntimeError) as error:
            print('未记录：{}；保持支撑，调整后再按 Enter。'.format(error), flush=True)


def number_input(prompt, count):
    while True:
        text = input(prompt + '（q 退出）：\n').strip()
        if text.lower() == 'q':
            raise KeyboardInterrupt('用户退出')
        try:
            values = [float(x) for x in text.replace(',', ' ').split()]
            if vector(values, count):
                return values
        except ValueError:
            pass
        print('请输入 {} 个有限数字，用空格分隔。'.format(count))


def configure_workspace(session):
    cfg, data = session['config'], session['data']
    s = cfg['site']
    minimum = max(data['observe']['pose']['coords'][2],
                  data['contact_reference']['coords'][2]+30, data['place']['coords'][2]+30)
    print('需要现场确认的安全高度和 XYZ 范围，均为基座坐标 mm。')
    print('按已记录位置计算，安全高度至少 {:.1f} mm；这不是避障或可达性保证。'.format(minimum))
    if s.get('safe_z_mm') is None:
        s['safe_z_mm'] = number_input('填写已核对的安全转运 Z', 1)[0]
    if s.get('workspace_min_mm') is None:
        s['workspace_min_mm'] = number_input('填写允许的最小 X Y Z', 3)
    if s.get('workspace_max_mm') is None:
        s['workspace_max_mm'] = number_input('填写允许的最大 X Y Z', 3)
    print('本轮配置：{}'.format(s), flush=True)
    build(cfg, data, data['contact_reference']['coords'][:2], data['contact_reference']['coords'][2])
    save(session)


def return_from_teaching(robot, session):
    cfg, data = session['config'], session['data']
    start, observe = session['last_pose'], data['observe']['pose']
    require_pose(robot, start)
    compare_frame_state(observe['frame_state'], start['frame_state'])
    route = transfer(cfg, start['coords'], observe['coords'])
    check_route(cfg, route)
    robot.validate_route(route)
    print_steps({'return': route}, 'return')
    print('即将锁定当前位置，抬高、切换姿态、平移、下降回观察位。')
    print('请核对完整机械臂、吸嘴、相机和气管路径；数值范围检查不等于无碰撞。')
    print('锁定前继续支撑；锁定成功后程序会提示移开双手。', flush=True)
    require_phrase('确认返回观察位')
    require_pose(robot, start)
    lock_for_teaching(robot)
    require_pose(robot, start)
    # 单独的现场交接，防止操作者仍手扶时自动运动。
    require_phrase('双手已离开')
    require_pose(robot, start)
    execute_steps(robot, cfg, route)
    robot.require_observe(observe)
    session['last_pose'] = observe
    save(session)
    print('已回到观察位。', flush=True)


def capture_observe(robot, cfg):
    def record(scene):
        # 按键后、关闭相机前立即读取；保留按键时的帧，不重新开相机复核。
        pose = robot.snapshot_teaching_once()
        print('观察位已记录：当前画面 + 一组关节角/坐标反馈。', flush=True)
        return {'pose': pose, 'scene': scene}
    return preview(cfg, teaching=True, on_record=record)


def capture_target(robot, session, automatic=False, model=None):
    cfg, data = session['config'], session['data']
    observe = data['observe']
    robot.require_observe(observe['pose'])
    def valid(scene):
        compare_scene(observe['scene'], scene)
        if model is not None:
            target_xy(model, scene)
    scene = preview(cfg, automatic=automatic, validate=valid)
    robot.require_observe(observe['pose'])
    return scene


def teach_initial(robot, cfg):
    if SESSION.exists():
        old = SESSION.with_name('guided_backup_{}.json'.format(time.time_ns()))
        SESSION.replace(old)
        print('上轮向导数据已归档：', old)
    session = {'config': copy.deepcopy(cfg), 'data': {
        'vision_key': vision_key(cfg), 'site_key': site_key(cfg), 'points': {}},
        'created_at': time.time()}
    save(session)
    print('请扶稳前臂和末端；本命令检查停止后倒计时 3 秒直接松电。', flush=True)
    release_for_teaching(robot.mc)
    data = session['data']
    print('第一步：手动摆到观察位，唯一红块和标签 0、1 全部入镜。')
    data['observe'] = capture_observe(robot, cfg)
    session['last_pose'] = data['observe']['pose']
    save(session)
    print('观察位已保存，预览已关闭。红块不要移动，继续扶稳。')
    captured_at = time.time()
    pose = record_pose(robot, '第二步：吸嘴中心轻贴同一红块顶面，不压迫')
    if time.time()-captured_at > 1200:
        raise ValueError('观察画面超过20分钟，请重新示教以避免错误配对')
    compare_frame_state(data['observe']['pose']['frame_state'], pose['frame_state'])
    data['contact_reference'] = pose
    data['points']['p1'] = {'scene': data['observe']['scene'], 'pose': pose,
                            'captured_at': captured_at, 'role': 'train'}
    session['last_pose'] = pose
    save(session)
    print('第三步：摆到放置位。此时不持物；按15 mm方块放下后顶面的高度示教，不能把吸嘴贴桌面。')
    data['place'] = record_pose(robot, '吸嘴摆到放置释放高度')
    compare_frame_state(data['observe']['pose']['frame_state'], data['place']['frame_state'])
    session['last_pose'] = data['place']
    save(session)
    configure_workspace(session)
    return_from_teaching(robot, session)
    return session


def calibrate_guided(robot, session):
    cfg, data = session['config'], session['data']
    print('三点已记录。为支持方块换位置，继续采 5 个训练点和 3 个独立验证点。')
    print('训练点分散覆盖工作区四周，验证点放在训练点包围范围内；标签保持不动。')
    print('吸附姿态以首个吸附位为准：{}，允许角度差2°、高度差2 mm。'.format(data['contact_reference']['coords'][3:]))
    for name, role in [(f'p{i}', 'train') for i in range(2, 7)] + [(f'v{i}', 'validation') for i in range(1, 4)]:
        if name in data['points'] and 'pose' in data['points'][name]:
            continue
        print('\n{}：机械臂保持观察位，把红块移到新的{}位置。'.format(name, '验证' if role == 'validation' else '训练'), flush=True)
        scene = capture_target(robot, session)
        if any(math.dist(scene['pixel'], p['scene']['pixel']) < 5 for p in data['points'].values() if 'pose' in p):
            raise ValueError('与已有点过近。请重新运行 --resume，在新位置采集此点')
        captured_at = time.time()
        data['points'][name] = {'scene': scene, 'captured_at': captured_at, 'role': role}
        save(session)
        while not enter('画面已记录、相机已关闭。方块保持不动，扶稳后按 Enter 开始3秒松电倒计时'):
            pass
        release_for_teaching(robot.mc)
        pose = record_pose(robot, '{}：手动对准同一方块顶面中心'.format(name), data['contact_reference'])
        if time.time()-captured_at > 1200:
            raise ValueError('该点图像超过20分钟，需重新配对')
        data['points'][name]['pose'] = pose
        session['last_pose'] = pose
        save(session)
        return_from_teaching(robot, session)
    model = fit(data, cfg)
    session['model'] = model
    save(session)
    print('标定数值检查通过；最大拟合/验证误差 {:.2f} mm。'.format(model['max_error_mm']), flush=True)
    return model


def run_pick(robot, session, model):
    cfg, data = session['config'], session['data']
    from cube_pick.hardware import validate_pump
    validate_pump(cfg)
    if read_json(ROOT / 'data' / 'pump_passed.json').get('pump_key') != digest(cfg['pump']):
        raise ValueError('当前吸泵接线尚未通过空载测试；未启动吸取')
    print('把唯一红块放到标定区域内任意位置，手离开画面；稳定后自动生成路径。', flush=True)
    scene = capture_target(robot, session, automatic=True, model=model)
    xy = target_xy(model, scene)
    route = build(cfg, data, xy, model['grasp_z_mm'])
    robot.validate_route(route['hover']+route['pick'])
    session['plan'] = {'scene': scene, 'route': route, 'created_at': time.time()}
    save(session)
    print_steps(route, 'hover')
    print_steps(route, 'pick')
    print('请检查本次目标、完整路径及放置区域，先执行不启泵的上方测试。')
    require_phrase('确认上方测试')
    fresh = capture_target(robot, session, automatic=True, model=model)
    if math.dist(xy, target_xy(model, fresh)) > 2:
        raise ValueError('目标已移动超过2 mm；未执行上方测试')
    robot.require_observe(data['observe']['pose'])
    execute_steps(robot, cfg, route['hover'])
    robot.require_observe(data['observe']['pose'])
    print('已返回观察位。确认刚才吸嘴在红块正上方，再允许本件吸取搬运。')
    require_phrase('确认上方对准并吸取')
    fresh = capture_target(robot, session, automatic=True, model=model)
    if math.dist(xy, target_xy(model, fresh)) > 2:
        raise ValueError('目标已移动超过2 mm；未启动吸泵或抓取')
    robot.require_observe(data['observe']['pose'])
    execute_steps(robot, cfg, route['pick'], use_pump=True)
    robot.require_observe(data['observe']['pose'])
    session['completed_at'] = time.time()
    save(session)
    print('本件流程结束，已返回观察位。下面仅预览，不重复吸取；按 q 退出。', flush=True)
    preview(cfg, validate=lambda s: compare_scene(data['observe']['scene'], s))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='继续已有向导记录；先核对当前位置，不重复松电三点示教')
    parser.add_argument('--teach-only', action='store_true', help='完成标定后退出，不执行上方/吸取；返回观察位仍需实际运动')
    args = parser.parse_args()
    if not sys.stdin.isatty() or not os.environ.get('DISPLAY'):
        raise ValueError('请在树莓派图形桌面的交互终端运行 DISPLAY=:0 python3 pick_wizard.py')
    cfg = load_config()
    if cfg['site'].get('mounting') not in ('wrist_fixed_observe', 'external_fixed') or cfg['site'].get('block_height_mm') != 15:
        raise ValueError('此轮向导针对已确认的15 mm单层方块；请核对安装方式和高度')
    from cube_pick.hardware import Robot
    robot = Robot(cfg)
    try:
        if args.resume:
            session = read_json(SESSION)
            saved = session['config']
            if any(digest(saved[k]) != digest(cfg[k]) for k in ('vision', 'robot', 'pump')) or site_key(saved) != site_key(cfg):
                raise ValueError('视觉/机械臂/吸泵/安装/高度配置已改变，请重新示教')
            if 'place' not in session['data']:
                raise ValueError('三点示教尚未完成，请不加 --resume 重新运行')
            configure_workspace(session)
            try:
                robot.require_ready()
                robot.require_observe(session['data']['observe']['pose'])
            except (ValueError, RuntimeError):
                return_from_teaching(robot, session)
        else:
            session = teach_initial(robot, cfg)
        model = calibrate_guided(robot, session)
        if not args.teach_only:
            run_pick(robot, session, model)
    finally:
        robot.close()
        print('串口已关闭。不自动松电、不自动泄气；若此前处于松电示教，请继续支撑。', flush=True)


if __name__ == '__main__':
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    path = logs / ('wizard_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.log')
    with path.open('x', encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                print('运行日志：{}'.format(path), flush=True)
                main()
            except KeyboardInterrupt:
                print('用户退出。松电时请持续支撑；运动异常需现场急停，q不是急停。', flush=True)
                sys.exit(130)
            except Exception:
                traceback.print_exc()
                sys.exit(1)
