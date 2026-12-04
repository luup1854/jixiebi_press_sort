"""按钮式吸附路线：观察/放置用记录关节角；移动红块的吸附XY用视觉换算。"""
from .settings import vector
from .frame_guard import compare_frame_state
from .guided_routes import move, check_route


def observe_step(pose):
    return {'action': 'observe', 'label': '按记录六关节角回观察位',
            'pose': pose, 'angles': list(pose['angles'])}


def build(cfg, data, xy, grasp_z):
    observe, contact, place = data['observe']['pose'], data['contact_reference'], data['place']
    compare_frame_state(observe['frame_state'], contact['frame_state'])
    compare_frame_state(observe['frame_state'], place['frame_state'])
    if not vector(place['angles'], 6):
        raise ValueError('放置位关节角无效')
    if not vector(xy, 2) or not vector([grasp_z], 1):
        raise ValueError('目标坐标无效')
    # 吸附/放置间只需抬起到各自接触面以上的转运高度；不能把观察位Z强加到侧方XY。
    lift = cfg['site'].get('button_lift_mm', 30.0)
    if not vector([lift], 1) or lift < 30:
        raise ValueError('抬起高度至少30mm')
    z = grasp_z+lift
    pick = list(xy)+[grasp_z]+contact['coords'][3:]
    up = list(xy)+[z]+contact['coords'][3:]
    drop = list(place['coords'])
    back = observe_step(observe)
    approach = move('到方块上方', up)
    approach['arrival'] = {'kind': 'clearance', 'surface_z': grasp_z}
    hover = [approach, back]
    contact_step = move('下降吸附', pick)
    contact_step['arrival'] = {'kind': 'suction_contact'}
    carrying_observe = observe_step(observe)
    carrying_observe['label'] = '保持吸气，带物按记录关节角回观察位'
    placement = {'action':'joint', 'label':'带物按记录关节角到放置释放位',
                 'pose':place, 'angles':list(place['angles'])}
    steps = [approach, contact_step, {'action':'pump_on'}, carrying_observe,
             {'action':'wait', 'label':'观察位保持吸气，停留0.5秒', 'seconds':0.5},
             placement, {'action':'release', 'label':'记录放置位停泵泄气，让方块落入盒子'}, back]
    check_route(cfg, [move('观察位数值检查', observe['coords'])]+steps)
    return {'hover':hover, 'pick':steps, 'target_xy':list(xy)}
