#!/usr/bin/env python3
"""普通 USB 相机红块吸取；默认仅显示帮助。运动需明确阶段确认。"""
import argparse
import contextlib
import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

from cube_pick.settings import ROOT, read_json, write_json, digest, load_config, vision_key
from cube_pick.capture import stable_capture, compare_scene
from cube_pick.frame_guard import compare_frame_state
from cube_pick.planar import fit, target_xy, check_teach_pose
from cube_pick.planner import build

DATA = ROOT / 'data' / 'teach.json'
MODEL = ROOT / 'data' / 'planar.json'
PLAN = ROOT / 'data' / 'plan.json'
HOVER = ROOT / 'data' / 'hover_passed.json'
PUMP_TEST = ROOT / 'data' / 'pump_passed.json'


def site_key(cfg):
    return digest({k: cfg['site'][k] for k in ('mounting', 'block_height_mm')})


def data_read(cfg):
    data = read_json(DATA)
    if data['vision_key'] != vision_key(cfg) or data['site_key'] != site_key(cfg):
        raise ValueError('相机/视觉/方块高度/安装方式改变，需新建标定记录')
    return data


@contextlib.contextmanager
def connect(cfg):
    from cube_pick.hardware import Robot
    robot = Robot(cfg)
    try:
        yield robot
    finally:
        robot.close()


def capture_at_observe(robot, cfg, data):
    robot.require_observe(data['observe']['pose'])
    scene = stable_capture(cfg)
    robot.require_observe(data['observe']['pose'])
    compare_scene(data['observe']['scene'], scene)
    return scene


def model_read(cfg, data):
    model = read_json(MODEL)
    if model != fit(data, cfg):
        raise ValueError('标定数据已变化或模型被修改，请重新 calibrate')
    return model


def require_phrase(phrase):
    if not sys.stdin.isatty():
        raise ValueError('真实动作必须在现场交互终端确认，不能通过管道确认')
    print('请先核对现场和本次动作；输入 {} 才执行：'.format(phrase), flush=True)
    if input().strip() != phrase:
        raise ValueError('未确认，本阶段未执行')


def print_steps(plan, stage):
    for i, step in enumerate(plan[stage], 1):
        print(i, step.get('label', step['action']), step.get('coords', step.get('angles', '')), flush=True)


def execute(cfg, stage, confirmed_hash):
    data = data_read(cfg)
    model = model_read(cfg, data)
    plan = read_json(PLAN)
    plan_hash = digest(plan)
    if confirmed_hash != plan_hash:
        raise ValueError('确认哈希与当前路径不一致，请先运行 plan 查看')
    if not 0 <= time.time()-plan['created_at'] <= 600:
        raise ValueError('路径超过 10 分钟，请重新生成和检查')
    expected = build(cfg, data, model, target_xy(model, plan['scene']))
    if plan['route'] != expected:
        raise ValueError('路径/配置/标定已变化，禁止执行')
    if cfg['site']['tool_and_paths_checked'] is not True:
        raise ValueError('尚未现场核对吸嘴工具、工作空间和全部路径')
    if stage == 'pick':
        from cube_pick.hardware import validate_pump
        validate_pump(cfg)
        if read_json(PUMP_TEST).get('pump_key') != digest(cfg['pump']):
            raise ValueError('当前接线配置尚未通过单独吸泵测试')
        if read_json(HOVER).get('plan_hash') != plan_hash:
            raise ValueError('当前路径尚未完成并确认上方测试')
    print_steps(plan['route'], stage)
    print('此阶段会{}。q 不是急停；异常使用现场急停。'.format('移动机械臂并吸取/释放物体' if stage == 'pick' else '移动机械臂，不设置吸泵 GPIO'))
    require_phrase('确认执行' + ('吸取' if stage == 'pick' else '上方'))
    if not 0 <= time.time()-plan['created_at'] <= 600:
        raise ValueError('等待确认期间路径已过期，请重新生成')
    # 确认之后才连接硬件；仍先做只读现场复核。
    with connect(cfg) as robot:
        robot.require_ready()
        robot.validate_route(plan['route'][stage])
        scene = capture_at_observe(robot, cfg, data)
        if math.dist(target_xy(model, scene), plan['route']['target_xy']) > 2:
            raise ValueError('目标相对计划已移动超过 2 mm，请重新生成路径')
        robot.require_observe(data['observe']['pose'])
        pump, sent = None, False
        try:
            if stage == 'pick':
                from cube_pick.hardware import Pump
                pump = Pump(cfg)
            for step in plan['route'][stage]:
                if step['action'] == 'move':
                    sent = True
                    robot.move(step['coords'])
                elif step['action'] == 'pump_on':
                    print('开启吸泵；没有真空传感器反馈，不能证明吸附成功', flush=True)
                    pump.on()
                elif step['action'] == 'release':
                    print('停止吸泵并泄气', flush=True)
                    pump.release()
        except BaseException:
            if sent:
                try:
                    robot.stop()
                except Exception:
                    print('停止命令失败，请使用现场急停', flush=True)
            print('后续动作已中止；吸泵电平保持，不自动泄气或返回。请先扶稳物体处理现场。', flush=True)
            raise
        finally:
            if pump is not None:
                pump.close()
        robot.require_observe(data['observe']['pose'])
    if stage == 'hover':
        require_phrase('确认上方对准')
        write_json(HOVER, {'plan_hash': plan_hash, 'checked_at': time.time()})
    print('本次阶段结束；未开启循环抓取。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('status', help='只检查配置和文件，不连接设备')
    sub.add_parser('new', help='归档旧示教数据，开始新一轮；不连接设备')
    sub.add_parser('record-observe', help='只读记录已摆好的观察位及稳定画面')
    image = sub.add_parser('record-image', help='在观察位记录一处标定方块的像素')
    image.add_argument('name')
    image.add_argument('--validation', action='store_true')
    pose = sub.add_parser('record-contact', help='只读记录同一方块的吸嘴对准接触位；不动作')
    pose.add_argument('name')
    pose.add_argument('--replace', action='store_true', help='同一未移动方块，20分钟内重录接触位；先备份旧数据')
    sub.add_parser('record-place', help='只读记录已摆好的释放位')
    sub.add_parser('calibrate', help='离线拟合并独立验证平面换算')
    sub.add_parser('plan', help='只读识别当前目标并生成路径，不运动')
    sub.add_parser('pump-test', help='真实吸泵测试；需要接线确认和现场输入确认')
    for name in ('hover', 'pick'):
        p = sub.add_parser(name, help='真实动作；需要路径哈希及现场确认')
        p.add_argument('--confirm-plan', required=True)
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    cfg = load_config()
    if args.command == 'status':
        print(json.dumps({'site': cfg['site'], 'pump': cfg['pump'],
                          'teach_exists': DATA.exists(), 'calibration_exists': MODEL.exists(),
                          'plan_exists': PLAN.exists(), 'notice': '仅检查配置，未连接任何设备'}, ensure_ascii=False, indent=2))
        return
    if args.command == 'new':
        if DATA.exists():
            archive = DATA.with_name('teach_backup_{}.json'.format(time.time_ns()))
            DATA.replace(archive)
            print('旧记录已归档：', archive)
        return
    if args.command == 'record-observe':
        if DATA.exists():
            raise ValueError('已有示教记录；需重标时先运行 new 归档')
        s = cfg['site']
        if s.get('mounting') not in ('wrist_fixed_observe', 'external_fixed') or type(s.get('block_height_mm')) not in (int, float) or not math.isfinite(s['block_height_mm']) or s['block_height_mm'] <= 0:
            raise ValueError('先在 config.json 填写相机安装方式和实测方块高度')
        with connect(cfg) as robot:
            before = robot.snapshot()
            scene = stable_capture(cfg)
            robot.require_observe(before)
        data = {'vision_key': vision_key(cfg), 'site_key': site_key(cfg),
                'observe': {'pose': before, 'scene': scene}, 'points': {}}
        write_json(DATA, data)
        print('观察位已只读记录：', before)
        return
    if args.command in ('record-image', 'record-contact', 'record-place'):
        data = data_read(cfg)
        with connect(cfg) as robot:
            if args.command == 'record-image':
                if args.name in data['points']:
                    raise ValueError('点名已存在，请使用新名字；不要覆盖已配对的点')
                scene = capture_at_observe(robot, cfg, data)
                data['points'][args.name] = {'scene': scene, 'captured_at': time.time(),
                                            'role': 'validation' if args.validation else 'train'}
            elif args.command == 'record-contact':
                point = data['points'][args.name]
                if ('pose' in point and not args.replace) or not 0 <= time.time()-point['captured_at'] <= 1200:
                    raise ValueError('该点已配对或图像记录超过20分钟；请重新安排独立采样')
                current = robot.snapshot()
                check_teach_pose(data['observe']['pose'], current)
                if 'pose' in point:
                    backup = DATA.with_name('teach_before_contact_{}.json'.format(time.time_ns()))
                    write_json(backup, data)
                    print('原记录已备份：', backup)
                point['pose'] = current
            else:
                current = robot.snapshot()
                check_teach_pose(data['observe']['pose'], current)
                data['place'] = current
        write_json(DATA, data)
        print('只读采集完成，记录文件：', DATA)
        return
    if args.command == 'calibrate':
        model = fit(data_read(cfg), cfg)
        write_json(MODEL, model)
        print('平面标定通过数值检查；最大误差 {:.2f} mm。仍需现场上方测试。'.format(model['max_error_mm']))
        return
    if args.command == 'plan':
        data = data_read(cfg)
        model = model_read(cfg, data)
        with connect(cfg) as robot:
            scene = capture_at_observe(robot, cfg, data)
        plan = {'created_at': time.time(), 'scene': scene,
                'route': build(cfg, data, model, target_xy(model, scene))}
        write_json(PLAN, plan)
        print_steps(plan['route'], 'hover')
        print_steps(plan['route'], 'pick')
        print('路径哈希：', digest(plan))
        print('仅生成路径，没有运动；请核对路径后分阶段确认。')
        return
    if args.command == 'pump-test':
        from cube_pick.hardware import Pump, validate_pump
        validate_pump(cfg)
        print('机械臂不动。空吸嘴、无持物；确认接线后开启吸泵约2秒，再停泵泄气1秒。')
        require_phrase('确认空载吸泵测试')
        pump = Pump(cfg)
        try:
            pump.on()
            time.sleep(.5)
        finally:
            try:
                pump.release()
            finally:
                pump.close()
        require_phrase('确认吸气泄气正常')
        write_json(PUMP_TEST, {'pump_key': digest(cfg['pump']), 'checked_at': time.time()})
        return
    execute(cfg, args.command, args.confirm_plan)


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


if __name__ == '__main__':
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    with (logs / ('pick_' + stamp + '.log')).open('x', encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                main()
            except (Exception, KeyboardInterrupt):
                traceback.print_exc()
                sys.exit(1)
