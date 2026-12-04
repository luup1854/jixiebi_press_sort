"""生成有限工作区内的单件路径；数值检查不代替碰撞/可达性验证。"""
import math
from .settings import angle_error, digest, vector
from .frame_guard import compare_frame_state


def build(cfg, data, model, xy):
    site = cfg['site']
    if site.get('mounting') not in ('wrist_fixed_observe', 'external_fixed'):
        raise ValueError('site.mounting 须填写 wrist_fixed_observe 或 external_fixed')
    if type(site.get('block_height_mm')) not in (int, float) or not math.isfinite(site['block_height_mm']) or site['block_height_mm'] <= 0:
        raise ValueError('请记录实测方块高度 block_height_mm；本版不识别堆叠')
    if not vector(site.get('workspace_min_mm'), 3) or not vector(site.get('workspace_max_mm'), 3):
        raise ValueError('请填写现场允许的 XYZ 工作范围')
    if any(a >= b for a, b in zip(site['workspace_min_mm'], site['workspace_max_mm'])):
        raise ValueError('工作范围下限必须小于上限')
    if type(cfg['robot']['speed']) is not int or not 1 <= cfg['robot']['speed'] <= 20:
        raise ValueError('初期运动速度须在 1～20')
    if not vector(xy, 2):
        raise ValueError('目标 XY 无效')
    observe = data['observe']['pose']
    if 'place' not in data:
        raise ValueError('尚未记录放置位')
    place = data['place']
    compare_frame_state(observe['frame_state'], place['frame_state'])
    if not vector(observe['coords'], 6) or not vector(place['coords'], 6):
        raise ValueError('观察位或放置位无效')
    if angle_error(observe['coords'][3:], place['coords'][3:]) > 2:
        raise ValueError('放置姿态须与观察/吸附姿态一致')
    safe_z = site.get('safe_z_mm')
    if type(safe_z) not in (int, float) or not math.isfinite(safe_z):
        raise ValueError('请填写已检查路径的安全转运高度 safe_z_mm')
    grasp_z = model['grasp_z_mm']
    if safe_z < max(grasp_z+30, place['coords'][2]+30, observe['coords'][2]):
        raise ValueError('安全高度应≥观察位 Z，且比吸附/释放位至少高 30 mm')
    attitude = observe['coords'][3:]
    def pose(x, y, z):
        return [float(x), float(y), float(z)] + attitude
    obs = list(observe['coords'])
    obs_up = pose(obs[0], obs[1], safe_z)
    pick_up = pose(xy[0], xy[1], safe_z)
    hover = pose(xy[0], xy[1], grasp_z+30)
    contact = pose(xy[0], xy[1], grasp_z)
    drop = pose(*place['coords'][:3])
    drop_up = pose(drop[0], drop[1], safe_z)
    def move(label, coords):
        return {'action': 'move', 'label': label, 'coords': coords}
    beginning = [move('从观察位垂直到安全高度', obs_up), move('平移到目标上空', pick_up), move('到方块上方 30 mm', hover)]
    ending = [move('安全高度返回观察位上空', obs_up), move('下降回观察位', obs)]
    hover_steps = beginning + [move('抬至安全高度', pick_up)] + ending
    pick_steps = beginning + [move('下降到示教吸附位', contact), {'action': 'pump_on'},
                             move('垂直提起', pick_up), move('安全高度搬运到放置点', drop_up),
                             move('下降到释放位', drop), {'action': 'release'},
                             move('退出放置位', drop_up)] + ending
    # 固定姿态下的每段末端直线路径位于矩形工作区内；不推断连杆避障或可达。
    for point in [obs] + [s['coords'] for s in pick_steps if s['action'] == 'move']:
        if not vector(point, 6):
            raise ValueError('路径含无效坐标')
        if any(not lo <= x <= hi for x, lo, hi in zip(point[:3], site['workspace_min_mm'], site['workspace_max_mm'])):
            raise ValueError('路径点超出已配置工作区：{}'.format(point))
    return {'target_xy': list(xy), 'hover': hover_steps, 'pick': pick_steps,
            'config_key': digest(cfg), 'data_key': digest(data), 'model_key': digest(model)}
