import copy
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from cube_pick import small_session, small_site, small_vision
from cube_pick.settings import write_json

FRAME = {'reference_frame': 0, 'end_type': 0, 'tool_reference': [0]*6, 'world_reference': [0]*6}
BGR = {'red': (12, 12, 230), 'green': (12, 210, 12),
       'blue': (230, 12, 12), 'yellow': (12, 230, 230)}


def pose(x, y, z, angle=0):
    return {'coords': [x, y, z, 180, 0, 0], 'angles': [angle, 0, 0, 0, 0, 0],
            'frame_state': copy.deepcopy(FRAME)}


@pytest.fixture
def site():
    cfg = small_site.load_site()
    v = cfg['vision']
    v['roi'] = [60, 60, 520, 350]
    v['area_px'] = {c: [560, 1150] for c in BGR}
    hues = {'red': (174, 5), 'green': (53, 67), 'blue': (114, 126), 'yellow': (24, 36)}
    v['hsv'] = {c: small_vision.hue_ranges([lo, 120, 50], [hi, 255, 255])
                for c, (lo, hi) in hues.items()}
    cfg['site'].update(mode='planar', mounting='wrist_fixed_observe',
                       workspace_min_mm=[-250, -200, 10], workspace_max_mm=[250, 250, 300],
                       blocks_mm={c: {'size': [20, 20, 20], 'plane': 'A'} for c in BGR})
    data = {'observe': pose(0, 170, 160), 'points': {},
            'boxes': {c: pose(25+i*30, 180, 110, i*10) for i, c in enumerate(BGR)}}
    return cfg, data


def frame():
    return np.full((480, 640, 3), 220, np.uint8)


def test_four_colors_with_tag_hole_and_excludes_other_sizes(site):
    cfg, _ = site
    image = frame()
    for i, color in enumerate(BGR):
        x = 90+i*31
        cv2.rectangle(image, (x, 130), (x+30, 160), BGR[color], -1)
    cv2.rectangle(image, (95, 135), (114, 154), (0, 0, 0), -1)
    cv2.rectangle(image, (400, 80), (480, 160), BGR['green'], -1)
    cv2.rectangle(image, (390, 200), (447, 216), BGR['blue'], -1)
    cv2.rectangle(image, (60, 175), (90, 205), BGR['red'], -1)
    cv2.rectangle(image, (10, 230), (45, 265), BGR['yellow'], -1)
    cv2.putText(image, 'Small cubes', (240, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (5, 5, 5), 2)
    with patch.object(cv2, 'aruco', None):
        objects = [p for p in small_vision.contours(image, cfg['vision']) if p['usable']]
    assert [p['color'] for p in objects] == list(BGR)
    assert objects[0]['pixel'] == [105, 145]


def test_ambiguous_color_overlap_is_rejected(site):
    cfg, _ = site
    cfg['vision']['hsv']['green'] = cfg['vision']['hsv']['red']
    image = frame()
    cv2.rectangle(image, (90, 130), (120, 160), BGR['red'], -1)
    assert not any(p['usable'] for p in small_vision.contours(image, cfg['vision']))


def test_stable_reference_rejects_camera_shift(site):
    cfg, _ = site
    v = cfg['vision']
    image = frame()
    rng = np.random.RandomState(1)
    image[10:42, 20:58] = rng.randint(0, 255, (32, 38, 3), dtype=np.uint8)
    image[425:460, 440:490] = rng.randint(0, 255, (35, 50, 3), dtype=np.uint8)
    refs = [small_vision.save_reference(image, r) for r in ([20, 10, 38, 32], [440, 425, 50, 35])]
    view = small_vision.ViewCheck(refs, v)
    view(image)
    with pytest.raises(ValueError, match='基准变化'):
        view(np.roll(image, 8, axis=1))


def add_points(cfg, data):
    data['view'] = {'key': small_site.view_key(cfg, data), 'patches': []}
    key = small_site.point_key(cfg, data)
    pixels = [(100, 100), (530, 100), (510, 370), (100, 370), (300, 107), (320, 365),
              (220, 180), (345, 220), (420, 298)]
    for i, (x,y) in enumerate(pixels):
        data['points'][str(i)] = {'key': key, 'plane': 'A', 'role': 'train' if i < 6 else 'validation',
                                 'scene': {'pixel': [x, y], 'frame_shape': [480, 640]},
                                 'pose': pose(.32*x-80, .31*y+20, 80)}


def test_no_tag_planar_targets_and_four_taught_bins(site):
    cfg, data = site
    add_points(cfg, data)
    with patch.object(cv2, 'aruco', None):
        models = small_site.fit_planes(cfg, data, 'projective')
    for color in BGR:
        target = {'color': color, 'pixel': [350, 245], 'frame_shape': [480, 640]}
        contact = small_site.contact_target(cfg, data, models, target)
        assert contact[:3] == pytest.approx([32, 95.95, 80])
        steps = small_site.route(cfg, data, contact, color)
        assert [s['action'] for s in steps] == [
            'move', 'move', 'pump_on', 'move', 'observe', 'wait', 'joint', 'release', 'observe']
        assert steps[0]['coords'][2] == 110
        assert steps[1]['arrival']['kind'] == 'suction_contact'
        assert steps[6]['pose']['angles'] == data['boxes'][color]['angles']
    target['pixel'] = [82, 260]
    with pytest.raises(ValueError, match='禁止外推'):
        small_site.contact_target(cfg, data, models, target)
    with pytest.raises(ValueError, match='超出工作范围'):
        small_site.route(cfg, data, [280, 100, 80, 180, 0, 0])


def test_stale_model_and_independent_validation_rejected(site, tmp_path):
    cfg, data = site
    add_points(cfg, data)
    models = small_site.fit_planes(cfg, data, 'affine')
    path = tmp_path/'planes.json'
    write_json(path, models)
    data['points']['8']['pose']['coords'][0] += 6
    with patch.object(small_site, 'MODELS', path), pytest.raises(ValueError, match='模型已失效'):
        small_site.positioning(cfg, data)
    with pytest.raises(ValueError, match='未通过'):
        small_site.fit_planes(cfg, data, 'affine')


def test_fixed_positions_require_unique_match_and_use_taught_pose(site):
    cfg, data = site
    cfg['site']['mode'] = 'fixed'
    add_points(cfg, data)
    data['points'] = {k: data['points'][k] for k in ('0', '1')}
    slots = small_site.positioning(cfg, data)
    first = {'color': 'yellow', 'pixel': [105, 102]}
    second = {'color': 'blue', 'pixel': [500, 100]}
    target, = small_site.candidates(cfg, slots, [first, second])
    assert target['slot'] == '0'
    assert small_site.contact_target(cfg, data, slots, target) == data['points']['0']['pose']['coords']
    assert not small_site.candidates(cfg, slots, [first, dict(first, color='green')])


def test_interrupted_release_retains_possible_hold(site, tmp_path):
    cfg, _ = site
    hold = tmp_path/'possibly_holding.json'
    pump = small_session.HeldPump.__new__(small_session.HeldPump)
    pump.p = cfg['pump']
    with patch.object(small_session, 'HOLD', hold), patch.object(small_session.Pump, 'on') as gpio_on:
        gpio_on.side_effect = lambda: hold.is_file() or pytest.fail('应先落盘再开泵')
        pump.on()
        with pytest.raises(ValueError, match='仍持物'):
            small_session.require_no_hold()
        with patch.object(small_session.Pump, 'release', side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                pump.release()
        assert hold.is_file()
        with patch.object(small_session.Pump, 'release'):
            pump.release()
        assert not hold.exists()


def test_descend_failure_never_initializes_pump(site):
    cfg, data = site
    steps = small_site.route(cfg, data, pose(30, 180, 80)['coords'], 'red')
    robot, factory = Mock(), Mock()
    robot.move.side_effect = [None, RuntimeError('停在吸附点上方 27 mm')]
    with pytest.raises(RuntimeError, match='27 mm'):
        small_session.execute_steps(robot, cfg, steps, use_pump=True, pump_factory=factory)
    factory.assert_not_called()
    robot.stop.assert_called_once()
