"""串口与吸泵适配；导入本模块不连接硬件，不设置 GPIO。"""
import fcntl
import math
import time
from .settings import ROOT, vector, angle_error
from .frame_guard import read_frame_state, compare_frame_state
from .stability import TEACH_POSITION_MM, TEACH_ANGLE_DEG


def observation_matches(actual, target, cfg):
    """按钮兼容模式按原版5度关节容差；多点标定流程保留原有严格姿态检查。"""
    if not all(vector(p.get(k), 6) for p in (actual, target) for k in ('angles', 'coords')):
        return False
    if cfg['robot'].get('legacy_joint_observe', False):
        return angle_error(actual['angles'], target['angles']) <= 5.0
    return (angle_error(actual['angles'], target['angles']) <= 1.0 and
            math.dist(actual['coords'][:3], target['coords'][:3]) <= 2.0 and
            angle_error(actual['coords'][3:], target['coords'][3:]) <= 1.0)


def coordinate_arrival(actual, target, arrival=None):
    """上方点检查高度余量；吸附接触点独立限制XY、高度及姿态。"""
    if not vector(actual, 6) or not vector(target, 6):
        return False
    if arrival is not None and arrival.get('kind') == 'stopped':
        return True  # 调用者另行核验 is_moving；偏差仅用于诊断。
    if arrival is None:
        return math.dist(actual[:3], target[:3]) <= 3 and angle_error(actual[3:], target[3:]) <= 3
    if arrival.get('kind') in ('suction_contact', 'place_position'):
        xy_limit = 6 if arrival.get('kind') == 'suction_contact' else 5
        upper_z = 2 if arrival.get('kind') == 'suction_contact' else 1
        return (math.dist(actual[:2], target[:2]) <= xy_limit and -1 <= actual[2]-target[2] <= upper_z and
                angle_error(actual[3:], target[3:]) <= 3)
    surface = arrival.get('surface_z')
    if arrival.get('kind') == 'transfer_clearance':
        if not vector([surface], 1) or target[2] < surface+40:
            raise ValueError('转运点计划高度须高于接触面至少40mm')
        return (math.dist(actual[:3], target[:3]) <= 12 and
                math.dist(actual[:2], target[:2]) <= 5 and
                angle_error(actual[3:], target[3:]) <= 5 and actual[2] >= surface+20)
    if arrival.get('kind') != 'clearance' or not vector([surface], 1) or target[2]-surface < 30:
        raise ValueError('上方点到位策略无效')
    # 首个上方点是过渡点：限制整体偏差，不再另外以5mm的XY阈值拦截。
    # 接触位使用单独的高度容差，不使用本策略。
    return (math.dist(actual[:3], target[:3]) <= 10 and
            angle_error(actual[3:], target[3:]) <= 5 and actual[2] >= surface+20)


def arrival_detail(actual, target, moving, arrival=None):
    """只描述反馈，不改变验收条件，也不读取设备。"""
    if not vector(actual, 6):
        return '坐标反馈无效；运动状态={}'.format(moving)
    xy = math.dist(actual[:2], target[:2])
    dz = actual[2]-target[2]
    xyz = math.dist(actual[:3], target[:3])
    attitude = angle_error(actual[3:], target[3:])
    kind = (arrival or {}).get('kind')
    limits = {'stopped': (None,None,None,None),
              'suction_contact': (None,6,None,3),
              'place_position': (None,5,1,3),
              'clearance': (10,None,None,5),
              'transfer_clearance': (12,5,None,5)}
    xyz_max, xy_max, z_max, a_max = limits.get(kind, (3,None,None,3))
    failures = []
    if type(moving) is not int or moving not in (0,1):
        failures.append('运动状态反馈无效')
    elif moving == 1:
        failures.append('控制器仍报告运动中')
    for name,value,limit in (('XYZ',xyz,xyz_max),('XY',xy,xy_max),('Z差',abs(dz),z_max),('姿态',attitude,a_max)):
        if limit is not None and value > limit:
            failures.append('{}超限({:.2f}>{:g})'.format(name,value,limit))
    if kind == 'suction_contact' and not -1 <= dz <= 2:
        failures.append('Z差超限({:+.2f}，允许-1～+2mm)'.format(dz))
    if kind in ('clearance','transfer_clearance') and actual[2] < arrival['surface_z']+20:
        failures.append('实际高度不足接触面+20mm')
    return ('反馈={}，运动状态={}；XY差={:.2f}mm，Z差={:+.2f}mm，XYZ距离={:.2f}mm，姿态差={:.2f}°；{}'.format(
        actual,moving,xy,dz,xyz,attitude,'、'.join(failures) if failures else
        ('控制器报告停止；坐标偏差仅显示，不代表吸嘴接触已验证' if kind == 'stopped' else '本次反馈符合到位条件')))


class StoppedFeedbackGuard:
    """静止反馈持续2秒不变且不到位，尽早报错，不把错误当作到位。"""
    def __init__(self, joints=False):
        self.joints = joints
        self.anchor = None
        self.since = None

    def update(self, values, moving, accepted, now):
        if accepted or type(moving) is not int or moving != 0 or not vector(values,6):
            self.anchor, self.since = None, None
            return False
        same = self.anchor is not None and (
            angle_error(values,self.anchor) <= .5 if self.joints else
            math.dist(values[:3],self.anchor[:3]) <= .5 and angle_error(values[3:],self.anchor[3:]) <= .5)
        if not same:
            self.anchor, self.since = list(values), now
        return now-self.since >= 2.0


class Robot:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = (ROOT / '.robot.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from pymycobot.mycobot280 import MyCobot280
            self.mc = MyCobot280(cfg['robot']['port'], cfg['robot']['baud'])
        except BaseException:
            self.lock.close()
            raise

    def close(self):
        try:
            self.mc.close()
        finally:
            self.lock.close()

    def wait(self, seconds):
        callback = getattr(self, 'ui_wait', None)
        if callback is not None:
            callback(seconds)
        else:
            time.sleep(seconds)

    def snapshot_teaching_once(self):
        """松电手扶观察位按键记录：只读一组有效反馈，不等待稳定。"""
        angles, coords = self.mc.get_angles(), self.mc.get_coords()
        if not vector(angles, 6) or not vector(coords, 6):
            raise RuntimeError('当前关节角或坐标反馈无效，请重新按 Enter')
        frame = read_frame_state(self.mc)
        if frame['reference_frame'] != 0:
            raise ValueError('当前不是基座参考系，未修改设置；请核对后再记录')
        return {'angles': angles, 'coords': coords, 'frame_state': frame}

    def snapshot(self, teaching=False):
        """只读；连续三次静止且坐标和角度稳定才记录。"""
        last, count = None, 0
        position_tol = TEACH_POSITION_MM if teaching else 1.0
        angle_tol = TEACH_ANGLE_DEG if teaching else 1.0
        for _ in range(15):
            angles, coords, moving = self.mc.get_angles(), self.mc.get_coords(), self.mc.is_moving()
            stopped = (type(moving) is int and moving == 0)
            # 松电示教时允许运动标志暂时无反馈，仍要求有效且连续稳定的角度/坐标。
            if teaching and (moving is None or (type(moving) is int and moving == -1)):
                stopped = True
            if vector(angles, 6) and vector(coords, 6) and stopped:
                now = {'angles': angles, 'coords': coords}
                if (last is not None and angle_error(angles, last['angles']) <= angle_tol
                        and angle_error(coords[3:], last['coords'][3:]) <= angle_tol
                        and math.dist(coords[:3], last['coords'][:3]) <= position_tol):
                    count += 1
                else:
                    count = 1
                if not teaching or count == 1:
                    last = now
                if count >= 3:
                    now['frame_state'] = read_frame_state(self.mc)
                    if now['frame_state']['reference_frame'] != 0:
                        raise ValueError('当前不是基座参考系，未修改设置；请核对后再记录')
                    return now
            else:
                last, count = None, 0
            time.sleep(.15)
        raise RuntimeError('无法读到静止、稳定的机械臂反馈；未发送运动命令')

    def require_observe(self, observe):
        actual = self.snapshot()
        compare_frame_state(observe['frame_state'], actual['frame_state'])
        if not observation_matches(actual, observe, self.cfg):
            raise ValueError('当前不在已记录观察位；程序不会自动从未知位置返回')
        return actual

    def require_ready(self):
        power = self.mc.is_power_on()
        servos = self.mc.is_all_servo_enable()
        if type(power) is not int or power != 1 or type(servos) is not int or servos != 1:
            raise ValueError('机械臂上电/舵机反馈未就绪：power={}，servos={}；程序不会自动上电'.format(power, servos))

    def validate_route(self, steps):
        """调用本机 SDK 的纯参数校验；在第一段运动前检查全部目标。"""
        for step in steps:
            if step['action'] == 'move':
                self.mc.calibration_parameters(class_name=self.mc.__class__.__name__,
                                               coords=step['coords'], speed=self.cfg['robot']['speed'])
            elif step['action'] in ('observe', 'joint'):
                self.mc.calibration_parameters(class_name=self.mc.__class__.__name__,
                                               angles=step['pose']['angles'], speed=self.cfg['robot']['speed'])
                self.mc.calibration_parameters(class_name=self.mc.__class__.__name__,
                                               coords=step['pose']['coords'], speed=self.cfg['robot']['speed'])

    def go_observe(self, pose):
        """与原按钮版相同：按记录的六关节角回观察位，不生成侧方高Z中间点。"""
        return self._go_joint_pose(pose, '观察位')

    def go_taught_pose(self, pose):
        """放置位复现示教关节角；到位才允许调用者泄气。"""
        return self._go_joint_pose(pose, '放置位')

    def joint_fault_detail(self):
        """失败时只读控制器错误；不清错、重发运动或操作吸泵。错误可能是历史记录。"""
        try:
            code = self.mc.get_error_information()
        except Exception as error:
            return '控制器错误码读取失败：{}'.format(error)
        meanings = {0: '无错误记录', 32: '逆运动学无解',
                    33: '直线运动无相邻解', 34: '直线运动无相邻解'}
        if type(code) is int and 1 <= code <= 6:
            meaning = '第{}关节超过限位'.format(code)
        elif type(code) is int and 16 <= code <= 19:
            meaning = '碰撞保护'
        else:
            meaning = meanings.get(code, '未知或无效反馈') if type(code) is int else '无效反馈'
        return '控制器错误码={}（{}；可能为历史记录，未自动清除）'.format(code, meaning)

    def _go_joint_pose(self, pose, label):
        compare_frame_state(pose['frame_state'], read_frame_state(self.mc))
        target, coords = pose['angles'], pose['coords']
        if not vector(target, 6) or not vector(coords, 6):
            raise ValueError(label+'记录无效')
        print('按记录关节角到{}：{}'.format(label,target), flush=True)
        reply = self.mc.send_angles(target, self.cfg['robot']['speed'])
        print('关节指令SDK返回：{}（返回值不作为到位依据）'.format(reply), flush=True)
        self.wait(.3)
        deadline, count = time.monotonic()+25, 0
        actual_angles, actual_coords, moving = None, None, None
        stopped_guard = StoppedFeedbackGuard(joints=True)
        next_report = 0
        while time.monotonic() < deadline:
            actual_angles = self.mc.get_angles()
            actual_coords = self.mc.get_coords()
            moving = self.mc.is_moving()
            ok = (type(moving) is int and moving == 0 and observation_matches(
                {'angles': actual_angles, 'coords': actual_coords}, pose, self.cfg))
            count = count+1 if ok else 0
            now = time.monotonic()
            if now >= next_report:
                delta = ('最大关节差={:.2f}°'.format(angle_error(actual_angles,target))
                         if vector(actual_angles,6) else '关节反馈无效')
                print('{}回位反馈：角度={}，运动状态={}，{}，连续通过={}/3'.format(
                    label, actual_angles, moving, delta, count), flush=True)
                next_report = now+1
            if stopped_guard.update(actual_angles,moving,ok,now):
                raise RuntimeError('{}已停止且关节反馈持续2秒不变，但未到位；目标角度={}，实际角度={}；目标坐标={}，实际坐标={}，运动状态={}；{}；不再空等25秒'.format(
                    label,target,actual_angles,coords,actual_coords,moving,self.joint_fault_detail()))
            if count >= 3:
                print('{}关节到位检查通过：关节角={}，坐标={}'.format(label,actual_angles, actual_coords), flush=True)
                print('最大关节差={:.2f}°，XYZ距离={:.2f}mm，姿态差={:.2f}°。{}'.format(
                    angle_error(actual_angles,target), math.dist(actual_coords[:3],coords[:3]),
                    angle_error(actual_coords[3:],coords[3:]),
                    '按原按钮版5°关节容差确认；坐标偏差仅记录，画面定位参考仍单独检查。'
                    if self.cfg['robot'].get('legacy_joint_observe',False) else '已核验关节、坐标和姿态。'),flush=True)
                return
            self.wait(.2)
        raise RuntimeError('关节回{}超时：目标角度={}，实际角度={}；目标坐标={}，实际坐标={}，运动状态={}；{}'.format(
            label, target, actual_angles, coords, actual_coords, moving,self.joint_fault_detail()))

    def move(self, coords, arrival=None):
        """执行模式可仅等待有效的停止反馈；其他入口保留原验收策略。"""
        if (self.cfg['robot'].get('cartesian_wait_stopped', False) and
                (arrival or {}).get('kind') not in ('suction_contact', 'place_position')):
            arrival = {'kind': 'stopped'}
        print('移动目标：', coords, flush=True)
        arrival_text = 'XYZ≤3mm、姿态≤3°'
        if arrival is not None:
            coordinate_arrival(coords, coords, arrival)  # 发送前校验策略。
            arrival_text = {
                'stopped': '等待控制器停止；XYZ、XY、Z及姿态差仅显示，不按误差中断',
                'suction_contact': '吸附接触：XY≤6mm、Z差-1～+2mm、姿态≤3°',
                'place_position': '放置路径：XY≤5mm、Z差≤1mm、姿态≤3°',
                'clearance': '上方过渡：XYZ距离≤10mm、姿态≤5°，反馈Z须高于接触面至少20mm',
                'transfer_clearance': '提起/转运：XYZ≤12mm、XY≤5mm、姿态≤5°，反馈Z须高于接触面至少20mm',
            }[arrival['kind']]
        print('到位门槛：{}'.format(arrival_text), flush=True)
        # 沿用现场按钮项目：上方点用直线模式，下降接触用角度插补模式。
        # 角度插补的末端轨迹未必为直线，现场须检查整段路径。
        mode = 0 if arrival is not None and arrival.get('kind') == 'suction_contact' else 1
        speed = min(self.cfg['robot']['speed'], 3) if (arrival or {}).get('kind') == 'suction_contact' else self.cfg['robot']['speed']
        reply = self.mc.send_coords(coords, speed, mode)
        print('坐标运动模式={}；速度={}；SDK返回：{}（不能据此确认实际运动或到位）'.format(mode, speed, reply), flush=True)
        started = time.monotonic()
        deadline, count, last_report = started+25, 0, -float('inf')
        actual, moving, phase = None, None, '首次预览等待'
        stopped_guard = StoppedFeedbackGuard()
        try:
            self.wait(.3)
            while time.monotonic() < deadline:
                phase = '读取坐标反馈'
                actual = self.mc.get_coords()
                phase = '读取运动状态'
                moving = self.mc.is_moving()
                ok = (type(moving) is int and moving == 0 and coordinate_arrival(actual, coords, arrival))
                count = count+1 if ok else 0
                now = time.monotonic()
                if stopped_guard.update(actual,moving,ok,now):
                    raise RuntimeError('已停止且坐标反馈持续2秒不变，但未到位；{}；坐标指令SDK返回={}；{}；不再空等25秒'.format(
                        arrival_detail(actual,coords,moving,arrival), reply, self.joint_fault_detail()))
                if now-last_report >= 1 or count >= 3:
                    print('到位等待 {:.1f}s/25s：{}；连续通过={}/3'.format(
                        now-started, arrival_detail(actual,coords,moving,arrival),count), flush=True)
                    last_report = now
                if count >= 3:
                    print('到位反馈：', actual, flush=True)
                    return
                phase = '刷新预览/等待下一次反馈'
                self.wait(.2)
        except BaseException:
            print('运动等待被中断：{}；最后已读{}；连续通过={}/3（不追加读取设备）'.format(
                phase,arrival_detail(actual,coords,moving,arrival),count),flush=True)
            raise
        raise RuntimeError('到位超时：目标={}；{}；验收={}'.format(
            coords,arrival_detail(actual,coords,moving,arrival),arrival_text))

    def stop(self):
        self.mc.stop()


def validate_pump(cfg):
    p = cfg['pump']
    if (p.get('wiring_verified') is not True or p.get('profile') != 'pump_valve_active_low'
            or type(p.get('pump_bcm')) is not int or type(p.get('valve_bcm')) is not int
            or p['pump_bcm'] != 20 or p['valve_bcm'] != 21):
        raise ValueError('仅实现待接线确认的 BCM20 吸泵 / BCM21 泄气阀低电平方案；当前不可启动')


class Pump:
    """参考 convenient_aikit 的泵/泄气阀顺序；只适用于确认过的驱动板。"""
    def __init__(self, cfg):
        validate_pump(cfg)
        self.p = cfg['pump']
        self.lock = (ROOT / '.pump.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            import RPi.GPIO as GPIO
            self.gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            # 单次 setup 指定非激活初值，避免先设输出再翻转的窗口。
            GPIO.setup(self.p['valve_bcm'], GPIO.OUT, initial=GPIO.HIGH)
            GPIO.setup(self.p['pump_bcm'], GPIO.OUT, initial=GPIO.HIGH)
        except BaseException:
            self.lock.close()
            raise

    def wait(self, seconds):
        callback = getattr(self, 'ui_wait', None)
        if callback is not None:
            callback(seconds)
        else:
            time.sleep(seconds)

    def on(self):
        self.gpio.output(self.p['valve_bcm'], self.gpio.HIGH)
        self.gpio.output(self.p['pump_bcm'], self.gpio.LOW)
        self.wait(1.5)

    def release(self):
        self.gpio.output(self.p['pump_bcm'], self.gpio.HIGH)
        self.wait(.05)
        self.gpio.output(self.p['valve_bcm'], self.gpio.LOW)
        self.wait(1)
        self.gpio.output(self.p['valve_bcm'], self.gpio.HIGH)

    def close(self):
        # 不 cleanup、不切换电平；异常持物时不能擅自泄气。
        self.lock.close()
