"""向导验证全部使用模拟机器人；不实例化真实串口或 GPIO。"""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pick_wizard as wizard
from cube_pick.guided_routes import build, transfer, execute_steps, require_pose
from cube_pick.planar import fit
from cube_pick.settings import read_json
from test_planar_pick import fixture


def guided_fixture():
    cfg, data, model, scene = fixture()
    data['contact_reference'] = copy.deepcopy(data['points']['0']['pose'])
    data['observe']['pose']['coords'][5] = 45
    data['place']['coords'][5] = -60
    return cfg, data, scene


class GuidedTests(unittest.TestCase):
    def test_different_observe_attitude_with_consistent_contact_is_valid(self):
        cfg, data, scene = guided_fixture()
        model = fit(data, cfg)
        self.assertLess(model['max_error_mm'], .001)
        data['points']['3']['pose']['coords'][5] = 7
        with self.assertRaisesRegex(ValueError, '姿态最大差'):
            fit(data, cfg)

    def test_routes_keep_taught_contact_and_place_attitudes(self):
        cfg, data, scene = guided_fixture()
        route = build(cfg, data, [90, 100], 50)
        pick = route['pick']
        on = next(i for i, s in enumerate(pick) if s['action'] == 'pump_on')
        off = next(i for i, s in enumerate(pick) if s['action'] == 'release')
        self.assertEqual(pick[on-1]['coords'], [90, 100, 50, 180, 0, 0])
        self.assertEqual(pick[off-1]['coords'], data['place']['coords'])
        self.assertEqual(pick[-1]['coords'], data['observe']['pose']['coords'])
        self.assertTrue(all(s['action'] == 'move' for s in route['hover']))
        previous = data['observe']['pose']['coords']
        for step in pick:
            if step['action'] != 'move':
                continue
            current = step['coords']
            if previous[3:] != current[3:]:
                self.assertEqual(previous[2], cfg['site']['safe_z_mm'])
                self.assertEqual(current[2], cfg['site']['safe_z_mm'])
                self.assertEqual(previous[:2], current[:2])
            previous = current

    def test_bounds_and_clearance_reject_bad_path(self):
        cfg, data, scene = guided_fixture()
        with self.assertRaisesRegex(ValueError, '超出'):
            build(cfg, data, [999, 100], 50)
        cfg['site']['safe_z_mm'] = 60
        with self.assertRaisesRegex(ValueError, '安全高度'):
            build(cfg, data, [90, 100], 50)

    def test_moved_robot_rejects_start(self):
        cfg, data, scene = guided_fixture()
        target = data['observe']['pose']
        robot = mock.Mock()
        robot.snapshot.return_value = copy.deepcopy(target)
        robot.snapshot.return_value['coords'][0] += 5
        with self.assertRaisesRegex(ValueError, '当前姿态'):
            require_pose(robot, target)
        robot.move.assert_not_called()

    def test_return_requires_approval_before_enable_or_move(self):
        cfg, data, scene = guided_fixture()
        session = {'config': cfg, 'data': data, 'last_pose': data['place']}
        robot = mock.Mock()
        robot.snapshot.return_value = data['place']
        with mock.patch.object(wizard, 'require_phrase', side_effect=ValueError('未确认')), mock.patch.object(wizard, 'lock_for_teaching') as lock:
            with self.assertRaisesRegex(ValueError, '未确认'):
                wizard.return_from_teaching(robot, session)
        lock.assert_not_called()
        robot.move.assert_not_called()

    def test_return_waits_for_hands_clear_after_lock(self):
        cfg, data, scene = guided_fixture()
        session = {'config': cfg, 'data': data, 'last_pose': data['place']}
        robot = mock.Mock()
        robot.snapshot.return_value = data['place']
        with mock.patch.object(wizard, 'require_phrase', side_effect=[None, ValueError('仍手扶')]), mock.patch.object(wizard, 'lock_for_teaching') as lock:
            with self.assertRaisesRegex(ValueError, '仍手扶'):
                wizard.return_from_teaching(robot, session)
        lock.assert_called_once()
        robot.move.assert_not_called()

    def test_sdk_rejects_before_gpio_and_move(self):
        cfg, data, scene = guided_fixture()
        robot = mock.Mock()
        robot.validate_route.side_effect = ValueError('SDK范围')
        route = build(cfg, data, [90, 100], 50)
        with mock.patch('cube_pick.hardware.Pump') as pump:
            with self.assertRaises(ValueError):
                execute_steps(robot, cfg, route['pick'], use_pump=True)
        pump.assert_not_called()
        robot.move.assert_not_called()

    def test_motion_failure_holds_pump_and_stops(self):
        cfg, data, scene = guided_fixture()
        robot = mock.Mock()
        route = build(cfg, data, [90, 100], 50)
        pump_on = next(i for i, s in enumerate(route['pick']) if s['action'] == 'pump_on')
        robot.move.side_effect = [None]*pump_on + [RuntimeError('到位超时')]
        with mock.patch('cube_pick.hardware.Pump') as pump:
            with self.assertRaisesRegex(RuntimeError, '到位超时'):
                execute_steps(robot, cfg, route['pick'], use_pump=True)
        pump.return_value.on.assert_called_once()
        pump.return_value.release.assert_not_called()
        robot.stop.assert_called_once()

    def test_initial_teaching_records_three_enter_positions(self):
        cfg, data, scene = guided_fixture()
        robot = mock.Mock()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(wizard, 'SESSION', Path(folder)/'guided.json'), mock.patch.object(wizard, 'release_for_teaching') as release, mock.patch.object(wizard, 'capture_observe', return_value=data['observe']), mock.patch.object(wizard, 'record_pose', side_effect=[data['contact_reference'], data['place']]), mock.patch.object(wizard, 'configure_workspace'), mock.patch.object(wizard, 'return_from_teaching') as back:
            session = wizard.teach_initial(robot, cfg)
            saved = read_json(wizard.SESSION)
        release.assert_called_once_with(robot.mc)
        back.assert_called_once_with(robot, session)
        self.assertEqual(saved['data']['points']['p1']['pose'], data['contact_reference'])
        self.assertEqual(saved['data']['place'], data['place'])

    def test_guided_calibration_records_remaining_points(self):
        cfg, data, scene = guided_fixture()
        original = list(data['points'].values())
        data['points'] = {'p1': original[0]}
        session = {'config': cfg, 'data': data, 'last_pose': data['observe']['pose']}
        robot = mock.Mock()
        with mock.patch.object(wizard, 'save'), mock.patch.object(wizard, 'capture_target', side_effect=[p['scene'] for p in original[1:]]), mock.patch.object(wizard, 'record_pose', side_effect=[p['pose'] for p in original[1:]]), mock.patch.object(wizard, 'release_for_teaching') as release, mock.patch.object(wizard, 'return_from_teaching') as back, mock.patch('builtins.input', return_value=''):
            model = wizard.calibrate_guided(robot, session)
        self.assertLess(model['max_error_mm'], .001)
        self.assertEqual(len(session['data']['points']), 9)
        self.assertEqual(release.call_count, 8)
        self.assertEqual(back.call_count, 8)

    def test_end_to_end_hover_then_pick(self):
        cfg, data, scene = guided_fixture()
        session = {'config': cfg, 'data': data}
        robot = mock.Mock()
        from cube_pick.settings import digest
        with mock.patch.object(wizard, 'read_json', return_value={'pump_key': digest(cfg['pump'])}), mock.patch.object(wizard, 'save'), mock.patch.object(wizard, 'capture_target', return_value=scene), mock.patch.object(wizard, 'require_phrase') as phrase, mock.patch.object(wizard, 'preview'), mock.patch('cube_pick.hardware.Pump') as pump:
            wizard.run_pick(robot, session, fit(data, cfg))
        self.assertEqual([c.args[0] for c in phrase.call_args_list], ['确认上方测试', '确认上方对准并吸取'])
        pump.return_value.on.assert_called_once()
        pump.return_value.release.assert_called_once()
        self.assertEqual(robot.move.call_args.args[0], data['observe']['pose']['coords'])

    def test_changed_target_blocks_pick_after_hover(self):
        cfg, data, scene = guided_fixture()
        session = {'config': cfg, 'data': data}
        moved = copy.deepcopy(scene)
        moved['pixel'][0] += 15
        robot = mock.Mock()
        from cube_pick.settings import digest
        with mock.patch.object(wizard, 'read_json', return_value={'pump_key': digest(cfg['pump'])}), mock.patch.object(wizard, 'save'), mock.patch.object(wizard, 'capture_target', side_effect=[scene, scene, moved]), mock.patch.object(wizard, 'require_phrase'), mock.patch('cube_pick.hardware.Pump') as pump:
            with self.assertRaisesRegex(ValueError, '目标已移动'):
                wizard.run_pick(robot, session, fit(data, cfg))
        pump.assert_not_called()


if __name__ == '__main__':
    unittest.main()
