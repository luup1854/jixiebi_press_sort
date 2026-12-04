"""现场分阶段运行。未完成释物时跨进程保留持物状态。"""
import math
import time
from contextlib import contextmanager

import cv2

from .guided_routes import execute_steps
from .hardware import Pump, Robot, validate_pump
from .settings import read_json, write_json
from .small_site import (HOLD, PUMP_TEST, TRIAL, candidates, contact_target, positioning,
                         pump_key, reference_patches, require_observe, require_site, route, stage_key)
from .small_vision import NAMES, ViewCheck, camera, draw, frame_from, require_display, stable_target


@contextmanager
def robot_connection(cfg):
    robot = Robot(cfg)
    try:
        yield robot
    finally:
        robot.close()


def require_no_hold():
    if HOLD.exists():
        raise ValueError('上次可能仍持物。请先在现场接住方块，再运行「停泵泄气」')


class HeldPump(Pump):
    def __init__(self, cfg):
        require_no_hold()
        super().__init__(cfg)

    def on(self):
        write_json(HOLD, {'since': time.time(), 'pump': self.p})
        super().on()

    def release(self):
        super().release()
        HOLD.unlink()


def require_pump_test(cfg):
    validate_pump(cfg)
    record = read_json(PUMP_TEST) if PUMP_TEST.exists() else {}
    if record.get('scene') != 'small_sort' or record.get('pump_key') != pump_key(cfg):
        raise ValueError('请先为新场地完成「空载泵测试」')


def pump_test(cfg):
    require_no_hold()
    validate_pump(cfg)
    if input('请确保吸嘴悬空、无人持物。输入「空载」启动测试：').strip() != '空载':
        raise ValueError('未开始吸泵测试')
    if PUMP_TEST.exists():
        PUMP_TEST.unlink()
    pump = HeldPump(cfg)
    try:
        try:
            pump.on()
        finally:
            if HOLD.exists():
                pump.release()
    finally:
        pump.close()
    if input('现场确认吸气和泄气均正常后输入「正常」：').strip() != '正常':
        raise ValueError('未保存空载通过记录')
    write_json(PUMP_TEST, {'scene': 'small_sort', 'pump_key': pump_key(cfg), 'checked_at': time.time()})
    print('空载泵通过记录已保存。')


def release_manually(cfg):
    validate_pump(cfg)
    if HOLD.exists() and read_json(HOLD)['pump'] != cfg['pump']:
        raise ValueError('当前泵配置与中断时不一致，请核对接线并恢复原泵配置')
    if input('请在现场接住可能吸着的方块。输入「已接住」后停泵泄气：').strip() != '已接住':
        raise ValueError('未操作吸泵')
    pump = Pump(cfg)
    try:
        pump.release()
        if HOLD.exists():
            HOLD.unlink()
    finally:
        pump.close()
    print('已发送停泵和泄气，机械臂保持当前位置。')


class SortingSession:
    def __init__(self, cfg, data, args, robot, cap, localization, view):
        self.cfg, self.data, self.args = cfg, data, args
        self.robot, self.cap, self.localization = robot, cap, localization
        self.vision = cfg['vision']
        self.view = view
        self.observe = require_observe(data)
        self.gui = args.窗口
        if self.gui:
            robot.ui_wait = self.wait_with_preview

    def wait_with_preview(self, seconds):
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            frame = frame_from(self.cap, self.vision)
            cv2.imshow('Small cube sort (q to stop)', draw(frame, self.vision, []))
            if cv2.waitKey(1) & 255 in (ord('q'), 27):
                raise KeyboardInterrupt

    def capture(self, color=None, anchor=None, timeout=12):
        for _ in range(4):
            frame_from(self.cap, self.vision)

        def choose(items):
            options = candidates(self.cfg, self.localization, items)
            if color is not None:
                options = [item for item in options if item['color'] == color]
            if not options:
                return None
            if anchor is not None:
                match = min(options, key=lambda item: math.dist(item['pixel'], anchor['pixel']))
                return match if math.dist(match['pixel'], anchor['pixel']) <= max(10, anchor['size']/2) else None
            return min(options, key=lambda item: (list(NAMES).index(item['color']), *item['pixel']))

        return stable_target(self.cap, self.vision, choose, self.view, timeout=timeout, gui=self.gui)

    def show_target(self, target):
        contact = contact_target(self.cfg, self.data, self.localization, target)
        print('{}块  像素 {}  吸附位 {}{}'.format(
            NAMES[target['color']], target['pixel'], [round(x, 2) for x in contact],
            '  固定点 '+target['slot'] if 'slot' in target else ''), flush=True)
        return contact

    def hover(self):
        target = self.capture(color=self.args.颜色)
        if target is None:
            raise ValueError('没有识别到稳定的小方块')
        start = target
        rows = []
        for run in range(1, self.args.次数+1):
            contact = self.show_target(target)
            execute_steps(self.robot, self.cfg, route(self.cfg, self.data, contact))
            self.robot.require_observe(self.observe)
            target = self.capture(color=start['color'], anchor=start)
            if target is None:
                raise ValueError('回观察位后找不到用于复测的同一方块，请保持方块不动')
            shift = math.dist(start['pixel'], target['pixel'])
            rows.append({'pixel': target['pixel'], 'shift_px': shift})
            print('第 {} 次回观察位：中心 {}，相对初始偏移 {:.2f}px'.format(run, target['pixel'], shift), flush=True)
            if shift > self.vision['view_shift_px']:
                raise ValueError('回位后的方块中心偏移超过视角门槛')
        write_json(TRIAL, {'key': stage_key(self.cfg, self.data, self.localization),
                           'start_pixel': start['pixel'], 'rows': rows, 'checked_at': time.time()})
        print('上方试走完成。请以现场观察的吸嘴对准情况验收落点。')

    def pick(self):
        boxes = self.data['boxes']
        if set(boxes) != set(NAMES):
            raise ValueError('请先分别示教红、绿、蓝、黄四个仓口')
        key = stage_key(self.cfg, self.data, self.localization)
        trial = read_json(TRIAL) if TRIAL.exists() else {}
        need = 3 if self.cfg['site']['mounting'] == 'wrist_fixed_observe' else 1
        if trial.get('key') != key or len(trial.get('rows', [])) < need:
            raise ValueError('当前配置请先完成「上方试走 --次数 {}」并实测落点'.format(need))
        count = 0
        while self.args.件数 is None or count < self.args.件数:
            target = self.capture(color=self.args.颜色)
            if target is None:
                if self.args.命令 == '单次吸放':
                    raise ValueError('没有识别到稳定的小方块')
                print('暂时没有可抓小方块，等待下一轮。Ctrl+C 停止。', flush=True)
                continue
            contact = self.show_target(target)
            steps = route(self.cfg, self.data, contact, target['color'])
            execute_steps(self.robot, self.cfg, steps, use_pump=True, pump_factory=HeldPump)
            self.robot.require_observe(self.observe)
            count += 1
            print('第 {} 件动作完成，请现场确认吸住并落入{}仓。'.format(count, NAMES[target['color']]), flush=True)
            # 无真空反馈时尝试发现重复抓同一点的错误，只检查取料点，无法确认已经入仓。
            if self.capture(color=target['color'], anchor=target, timeout=3.5) is not None:
                raise ValueError('原取料点仍识别到同色块，检查吸附和落点后再继续')


def run_motion(cfg, data, args):
    require_no_hold()
    require_site(cfg, full=True)
    localization = positioning(cfg, data)
    view = ViewCheck(reference_patches(cfg, data), cfg['vision'])
    if args.窗口:
        require_display()
    if args.命令 in ('单次吸放', '循环分拣'):
        require_pump_test(cfg)
    with robot_connection(cfg) as robot, camera(cfg['vision']) as cap:
        robot.require_observe(require_observe(data))
        session = SortingSession(cfg, data, args, robot, cap, localization, view)
        if args.命令 == '上方试走':
            session.hover()
        elif args.命令 == '定位预览':
            target = session.capture(color=args.颜色)
            if target is None:
                raise ValueError('没有识别到稳定的小方块')
            session.show_target(target)
        else:
            session.pick()
