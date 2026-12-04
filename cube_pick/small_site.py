"""小方块示教记录、平面标定和路径生成。"""
import math

from . import planar
from .button_routes import observe_step
from .frame_guard import compare_frame_state
from .guided_routes import check_route, move
from .settings import ROOT, digest, read_json, vector, vision_key
from .small_vision import NAMES, rectangle

CONFIG = ROOT / 'small_sort.json'
DATA = ROOT / 'data' / 'small_sort'
TEACH = DATA / 'teach.json'
MODELS = DATA / 'planes.json'
TRIAL = DATA / 'hover.json'
HOLD = DATA / 'possibly_holding.json'
PUMP_TEST = ROOT / 'data' / 'pump_passed.json'


def load_site():
    cfg = read_json(CONFIG)
    v = cfg['vision']
    if (v['require_tags'] is not False or not isinstance(v['camera'], (str, int)) or
            any(type(v[k]) is not int or v[k] <= 0 for k in ('width', 'height'))):
        raise ValueError('请填写有效的相机配置，且 require_tags 必须为 false')
    if v['roi'] is not None:
        rectangle(v['roi'], (v['height'], v['width']))
    if not vector([v[k] for k in ('max_aspect', 'min_fill', 'view_shift_px', 'slot_radius_px')], 4):
        raise ValueError('视觉阈值无效')
    if not (1 <= v['max_aspect'] < 2 and .5 <= v['min_fill'] <= 1 and
            0 < v['view_shift_px'] <= 5 and 2 <= v['slot_radius_px'] <= 25 and
            type(v['close_px']) is int and v['close_px'] in (1, 3, 5, 7)):
        raise ValueError('顶面形状或视角阈值超出允许范围')
    for color, ranges in v['hsv'].items():
        if color not in NAMES or not ranges or any(
                not vector(lo, 3) or not vector(hi, 3) or
                any(type(a) is not int or type(b) is not int or not 0 <= a <= b <= limit
                    for a, b, limit in zip(lo, hi, (179, 255, 255)))
                for lo, hi in ranges):
            raise ValueError('HSV 配置无效：'+color)
    for color, area in v['area_px'].items():
        if color not in NAMES or not vector(area, 2) or not 20 <= area[0] < area[1]:
            raise ValueError('小方块轮廓面积范围无效：'+color)
    return cfg


def require_site(cfg, full=False):
    s, v = cfg['site'], cfg['vision']
    if s['mode'] not in ('fixed', 'planar') or s['mounting'] not in ('wrist_fixed_observe', 'external_fixed'):
        raise ValueError('请在 small_sort.json 记录取料方式 mode 和相机安装方式 mounting')
    rectangle(v['roi'], (v['height'], v['width']))
    if full and (set(v['hsv']) != set(NAMES) or set(v['area_px']) != set(NAMES)):
        raise ValueError('请先完成四色 HSV 及面积范围')
    if full:
        if set(s['blocks_mm']) != set(NAMES):
            raise ValueError('请测量四色小方块尺寸并在 site.blocks_mm 填入平面分组')
        heights_by_plane = {}
        for color, block in s['blocks_mm'].items():
            size, plane = block['size'], block['plane']
            if not vector(size, 3) or min(size) <= 0 or not isinstance(plane, str) or not plane.strip():
                raise ValueError('小方块尺寸或标定组无效：'+color)
            heights_by_plane.setdefault(plane, []).append(size[2])
        if any(max(values)-min(values) > .5 for values in heights_by_plane.values()):
            raise ValueError('同组实测块高差超过 0.5 mm，请分别验证和标定')


def load_teach():
    return read_json(TEACH) if TEACH.exists() else {'boxes': {}, 'points': {}}


def require_observe(data):
    if 'observe' not in data:
        raise ValueError('请先示教观察位')
    return data['observe']


def view_key(cfg, data):
    v = cfg['vision']
    return digest({'camera': [v[k] for k in ('camera', 'width', 'height', 'roi')],
                   'mounting': cfg['site']['mounting'], 'observe': require_observe(data)})


def reference_patches(cfg, data):
    view = data.get('view', {})
    if view.get('key') != view_key(cfg, data):
        raise ValueError('请按当前观察位、相机和 ROI 记录视角基准')
    return view['patches']


def point_key(cfg, data):
    return digest([vision_key(cfg), cfg['site']['mode'], cfg['site']['blocks_mm'],
                   view_key(cfg, data), reference_patches(cfg, data)])


def active_points(cfg, data):
    key = point_key(cfg, data)
    return {name: p for name, p in data['points'].items() if p['key'] == key}


def group(cfg, color):
    return cfg['site']['blocks_mm'][color]['plane']


def matching_points(cfg, data, plane):
    return {name: p for name, p in active_points(cfg, data).items() if p['plane'] == plane}


def calibration_data(cfg, data, plane):
    points = matching_points(cfg, data, plane)
    train = [p for p in points.values() if p['role'] == 'train']
    if not train or any('pose' not in p for p in points.values()):
        raise ValueError('组 {} 缺少已完成的像素与接触位配对'.format(plane))
    return {'vision_key': vision_key(cfg), 'observe': {'pose': require_observe(data),
            'scene': {'frame_shape': [cfg['vision']['height'], cfg['vision']['width']]}},
            'contact_reference': train[0]['pose'], 'points': points}


def fit_planes(cfg, data, method):
    models = {}
    for plane in sorted({group(cfg, color) for color in NAMES}):
        samples = calibration_data(cfg, data, plane)
        model = planar.fit(samples, cfg, diagnostics_only=True, mapping_method=method)
        print('组 {}，吸附 Z={:.2f} mm，采点 Z 极差 {:.2f} mm'.format(
            plane, model['grasp_z_mm'], model['height_range_mm']))
        for (name, p), error in zip(samples['points'].items(), model['errors_mm']):
            print('  {} {} {:.2f} mm'.format(name, '拟合' if p['role'] == 'train' else '独立验证', error))
        for issue in model['quality_issues']:
            print('  未通过：'+issue)
        models[plane] = model
    if any(m['quality_issues'] for m in models.values()):
        raise ValueError('有标定组未通过，未保存新模型')
    return models


def positioning(cfg, data):
    if cfg['site']['mode'] == 'fixed':
        slots = {name: p for name, p in active_points(cfg, data).items() if 'pose' in p}
        for plane in {group(cfg, color) for color in NAMES}:
            if not any(p['plane'] == plane for p in slots.values()):
                raise ValueError('组 {} 缺少已配对的固定取料点'.format(plane))
        entries = list(slots.values())
        radius = cfg['vision']['slot_radius_px']
        for i, p in enumerate(entries):
            for other in entries[:i]:
                if p['plane'] == other['plane'] and math.dist(p['scene']['pixel'], other['scene']['pixel']) <= 2*radius:
                    raise ValueError('同组固定取料点的识别范围重叠，请调整取料点或匹配半径')
        return slots
    if not MODELS.exists():
        raise ValueError('请先完成多点标定')
    models = read_json(MODELS)
    for plane in {group(cfg, color) for color in NAMES}:
        model = models.get(plane, {})
        if model.get('data_key') != digest(calibration_data(cfg, data, plane)) or model.get('quality_issues') != []:
            raise ValueError('组 {} 的平面模型已失效，请重新拟合'.format(plane))
    return models


def candidates(cfg, localization, items):
    if cfg['site']['mode'] == 'planar':
        return items
    radius = cfg['vision']['slot_radius_px']
    # 同一固定点出现两个候选时跳过，避免在配对不唯一时下降。
    assigned = {}
    for item in items:
        plane = group(cfg, item['color'])
        hits = [name for name, p in localization.items() if p['plane'] == plane and
                math.dist(item['pixel'], p['scene']['pixel']) <= radius]
        if len(hits) == 1:
            assigned.setdefault(hits[0], []).append(dict(item, slot=hits[0]))
    return [objs[0] for objs in assigned.values() if len(objs) == 1]


def contact_target(cfg, data, localization, target):
    if cfg['site']['mode'] == 'fixed':
        point = localization[target['slot']]
        if math.dist(target['pixel'], point['scene']['pixel']) > cfg['vision']['slot_radius_px']:
            raise ValueError('目标中心离开固定取料点')
        return list(point['pose']['coords'])
    plane = group(cfg, target['color'])
    model = localization[plane]
    params = calibration_data(cfg, data, plane)
    planar.check_pixel_scene(params['observe']['scene'], target)
    xy = planar.target_xy(model, target)
    return xy+[model['grasp_z_mm']]+params['contact_reference']['coords'][3:]


def route(cfg, data, contact, color=None):
    observe = require_observe(data)
    if not vector(contact, 6):
        raise ValueError('吸附目标坐标无效')
    hover = list(contact)
    hover[2] += 30
    above = dict(move('到小方块上方', hover), arrival={'kind': 'clearance', 'surface_z': contact[2]})
    back = observe_step(observe)
    if color is None:
        steps = [above, {'action': 'wait', 'label': '在方块上方停留 2 秒', 'seconds': 2}, back]
    else:
        place = data['boxes'][color]
        compare_frame_state(observe['frame_state'], place['frame_state'])
        descent = dict(move('低速下降到吸附位', contact), arrival={'kind': 'suction_contact'})
        retreat = dict(above, label='保持吸气，抬到方块上方')
        steps = [above, descent, {'action': 'pump_on'}, retreat, back,
                 {'action': 'wait', 'label': '在观察位保持吸气 0.5 秒', 'seconds': .5},
                 {'action': 'joint', 'label': '按示教关节角到{}仓盒口'.format(NAMES[color]), 'pose': place},
                 {'action': 'release', 'label': '在{}仓停泵泄气'.format(NAMES[color])}, back]
    check_route(cfg, [back]+steps)
    return steps


def check_pose(cfg, observe, pose):
    compare_frame_state(observe['frame_state'], pose['frame_state'])
    if not vector(pose.get('coords'), 6) or not vector(pose.get('angles'), 6):
        raise ValueError('示教关节角或坐标无效')
    site = cfg['site']
    if site['workspace_min_mm'] is not None or site['workspace_max_mm'] is not None:
        check_route(cfg, [observe_step(pose)])


def stage_key(cfg, data, localization):
    return digest([cfg['vision'], cfg['site'], cfg['robot'], require_observe(data),
                   reference_patches(cfg, data), localization])


def pump_key(cfg):
    return digest(cfg['pump'])
