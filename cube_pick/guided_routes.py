"""单终端示教路径：不同观察/吸附/放置姿态只在安全高度切换。"""
import math
from .settings import vector, angle_error
from .frame_guard import compare_frame_state


def move(label, coords):
    return {'action': 'move', 'label': label, 'coords': list(coords)}


def check_route(cfg, steps):
    s = cfg['site']
    lo, hi = s['workspace_min_mm'], s['workspace_max_mm']
    if not vector(lo, 3) or not vector(hi, 3) or any(a >= b for a, b in zip(lo, hi)):
        raise ValueError('请填写有效的现场 XYZ 工作范围')
    if type(cfg['robot']['speed']) is not int or not 1 <= cfg['robot']['speed'] <= 20:
        raise ValueError('初期速度须为 1～20')
    for step in steps:
        if step['action'] not in ('move', 'observe', 'pump_on', 'release', 'wait', 'joint'):
            raise ValueError('未知路径动作')
        if step['action'] == 'wait':
            duration = step.get('seconds')
            if type(duration) not in (int,float) or not math.isfinite(duration) or not 0 < duration <= 5:
                raise ValueError('停留时间须大于0且不超过5秒')
            continue
        if step['action'] in ('observe', 'joint'):
            if not vector(step['pose'].get('angles'), 6):
                raise ValueError('观察位关节角无效')
            p = step['pose']['coords']
        elif step['action'] == 'move':
            p = step['coords']
        else:
            continue
        if not vector(p, 6) or any(not a <= x <= b for x, a, b in zip(p[:3], lo, hi)):
            raise ValueError('路径点超出工作范围：{}'.format(p))
        if 'arrival' in step:
            arrival = step['arrival']
            surface = arrival.get('surface_z')
            if step['action'] != 'move':
                raise ValueError('到位策略只能用于坐标运动')
            if arrival.get('kind') == 'clearance':
                if not vector([surface], 1) or p[2]-surface < 30:
                    raise ValueError('上方点到位策略无效或离接触面不足30mm')
            elif arrival.get('kind') == 'transfer_clearance':
                if not vector([surface], 1) or p[2] < surface+40:
                    raise ValueError('转运点计划高度须高于接触面至少40mm')
            elif arrival.get('kind') not in ('suction_contact', 'place_position'):
                raise ValueError('未知到位策略')
    return steps


def transfer(cfg, start, end):
    """先竖直抬高，在原 XY 切换末端姿态，再平移和下降。"""
    if not vector(start, 6) or not vector(end, 6):
        raise ValueError('路径坐标无效')
    z = cfg['site']['safe_z_mm']
    if type(z) not in (int, float) or not math.isfinite(z) or z < max(start[2], end[2]):
        raise ValueError('安全高度不能低于路径起终点')
    steps = [move('起点（检查用）', start),
             move('按当前姿态竖直抬升', start[:2]+[z]+start[3:]),
             move('安全高度原 XY 切换姿态', start[:2]+[z]+end[3:]),
             move('安全高度平移', end[:2]+[z]+end[3:]),
             move('竖直下降', end)]
    check_route(cfg, steps)
    return steps[1:]


def build(cfg, data, xy, grasp_z):
    o, c, p = (data['observe']['pose'], data['contact_reference'], data['place'])
    compare_frame_state(o['frame_state'], c['frame_state'])
    compare_frame_state(o['frame_state'], p['frame_state'])
    if not vector(xy, 2) or type(grasp_z) not in (int, float) or not math.isfinite(grasp_z):
        raise ValueError('目标坐标无效')
    z = cfg['site']['safe_z_mm']
    if type(z) not in (int, float) or not math.isfinite(z) or z < max(o['coords'][2], grasp_z+30, p['coords'][2]+30):
        raise ValueError('安全高度须≥观察位 Z，且比吸附/放置位高至少30 mm')
    contact = list(xy)+[grasp_z]+c['coords'][3:]
    above = list(xy)+[grasp_z+30]+c['coords'][3:]
    beginning = transfer(cfg, o['coords'], above)
    hover = beginning + transfer(cfg, above, o['coords'])
    pick = (beginning + [move('下降到吸附位', contact), {'action': 'pump_on'}] +
            transfer(cfg, contact, p['coords']) + [{'action': 'release'}] +
            transfer(cfg, p['coords'], o['coords']))
    check_route(cfg, pick)
    return {'hover': hover, 'pick': pick, 'target_xy': list(xy)}


def require_pose(robot, target):
    current = robot.snapshot()
    compare_frame_state(target['frame_state'], current['frame_state'])
    if (math.dist(current['coords'][:3], target['coords'][:3]) > 2 or
            angle_error(current['coords'][3:], target['coords'][3:]) > 1 or
            angle_error(current['angles'], target['angles']) > 1):
        raise ValueError('当前姿态相对记录发生变化；未开始后续运动，请重新核对路径')
    return current


def execute_steps(robot, cfg, steps, use_pump=False, pump_factory=None):
    """调用者须完成具体路径确认；全部目标校验在 GPIO 初始化及运动之前。"""
    check_route(cfg, steps)
    robot.require_ready()
    robot.validate_route(steps)
    if not use_pump and any(s['action'] not in ('move', 'observe', 'wait', 'joint') for s in steps):
        raise ValueError('本阶段不允许操作吸泵')
    pump = None
    sent = False
    label = '路径准备'
    index = 0
    try:
        for index, step in enumerate(steps, 1):
            label = step.get('label', {'pump_on':'启动吸泵', 'release':'停泵泄气'}.get(step['action'], step['action']))
            print('执行 {}/{}：{}'.format(index, len(steps), label), flush=True)
            if getattr(robot, 'ui_tick', None) is not None:
                robot.ui_tick('Step {}/{}: {}'.format(index, len(steps), step['action']))
            if step['action'] == 'move':
                sent = True
                if 'arrival' in step:
                    robot.move(step['coords'], arrival=step['arrival'])
                else:
                    robot.move(step['coords'])
            elif step['action'] == 'observe':
                sent = True
                robot.go_observe(step['pose'])
            elif step['action'] == 'joint':
                sent = True
                robot.go_taught_pose(step['pose'])
            elif step['action'] == 'wait':
                robot.wait(step['seconds'])  # 复用实时预览等待；不切换吸泵、不重新识别。
            elif step['action'] == 'pump_on':
                if pump is None:
                    from .hardware import Pump
                    pump = (pump_factory or Pump)(cfg)
                    pump.ui_wait = getattr(robot, 'ui_wait', None)
                pump.on()
            elif step['action'] == 'release':
                if pump is None:
                    raise ValueError('尚未启动吸泵，不能执行本路线的释放步骤')
                pump.release()
            else:
                raise ValueError('未知路径动作')
    except BaseException:
        print('中断阶段：{}/{} {}。{}'.format(index, len(steps), label,
              '本轮尚未初始化吸泵，未执行本轮吸气动作。' if pump is None else
              '本轮已初始化吸泵，请依据已执行步骤及现场状态判断是否持物。'), flush=True)
        if sent:
            try:
                robot.stop()
            except Exception:
                print('停止命令失败，请使用现场急停', flush=True)
        print('后续动作停止；不自动返回或泄气，请核对是否持物。', flush=True)
        raise
    finally:
        if pump is not None:
            pump.close()
