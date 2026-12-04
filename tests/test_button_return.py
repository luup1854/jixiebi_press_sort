"""回位故障回归：恢复关节角，禁止重新引入侧方观察高度的坐标中间点。"""
import copy
import unittest
from unittest import mock
from cube_pick import button_workflow as flow
from cube_pick.hardware import Robot, observation_matches
from cube_pick.guided_routes import execute_steps
from cube_pick.button_routes import build, observe_step
from test_button_workflow import source_fixture


class ReturnTests(unittest.TestCase):
    def test_startup_uses_only_taught_joint_pose(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        robot=mock.Mock()
        robot.snapshot.return_value=data['place']
        with mock.patch.object(flow,'countdown'), mock.patch.object(flow,'lock_for_teaching'), mock.patch.object(flow,'execute_steps') as run:
            flow.startup(robot,cfg,data)
        self.assertEqual(run.call_args.args[2],[observe_step(data['observe']['pose'])])

    def test_return_only_allows_interrupted_in_bounds_pose(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        current=copy.deepcopy(data['place'])
        current['coords']=[155.8,156.5,231.4,173.56,6.07,36.71]
        robot=mock.Mock()
        robot.snapshot.return_value=current
        robot.mc.is_all_servo_enable.return_value=1
        with mock.patch.object(flow,'countdown'), mock.patch.object(flow,'lock_for_teaching'), mock.patch.object(flow,'execute_steps') as run:
            flow.startup(robot,cfg,data,return_only=True)
        run.assert_called_once()

    def test_return_only_enabled_skips_both_countdowns_and_lock(self):
        s,cfg,_=source_fixture(); data=flow.taught_data(s,cfg)
        robot=mock.Mock(); robot.snapshot.return_value=data['place']
        robot.mc.is_all_servo_enable.return_value=1
        with mock.patch.object(flow,'countdown') as countdown, mock.patch.object(flow,'lock_for_teaching') as lock, mock.patch.object(flow,'execute_steps') as run:
            flow.startup(robot,cfg,data,return_only=True)
        countdown.assert_not_called(); lock.assert_not_called()
        robot.require_ready.assert_called_once(); run.assert_called_once()

    def test_return_only_released_locks_then_moves_without_countdown(self):
        s,cfg,_=source_fixture(); data=flow.taught_data(s,cfg)
        robot=mock.Mock(); robot.snapshot.return_value=data['place']
        robot.mc.is_all_servo_enable.return_value=0
        events=[]
        robot.require_ready.side_effect=lambda:events.append('ready')
        with mock.patch.object(flow,'countdown') as countdown, mock.patch.object(flow,'lock_for_teaching',side_effect=lambda r:events.append('lock')), mock.patch.object(flow,'execute_steps',side_effect=lambda *a:events.append('move')):
            flow.startup(robot,cfg,data,return_only=True)
        self.assertEqual(events,['lock','ready','move']); countdown.assert_not_called()

    def test_return_only_unknown_state_or_failed_lock_does_not_move(self):
        s,cfg,_=source_fixture(); data=flow.taught_data(s,cfg)
        for state in (-1,None,True,0):
            robot=mock.Mock(); robot.snapshot.return_value=data['place']
            robot.mc.is_all_servo_enable.return_value=state
            with mock.patch.object(flow,'lock_for_teaching',side_effect=RuntimeError('锁定失败')), mock.patch.object(flow,'execute_steps') as run:
                with self.assertRaises(RuntimeError):
                    flow.startup(robot,cfg,data,return_only=True)
                run.assert_not_called()

    def test_sdk_joint_limits_checked_before_lock(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        robot=mock.Mock()
        robot.snapshot.return_value=data['place']
        robot.validate_route.side_effect=ValueError('关节超界')
        with mock.patch.object(flow,'lock_for_teaching') as lock:
            with self.assertRaisesRegex(ValueError,'关节超界'):
                flow.startup(robot,cfg,data)
        lock.assert_not_called()

    def test_both_routes_return_by_joint_angles_after_retracting(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        route=build(cfg,data,[90,100],50)
        for stage in ('hover','pick'):
            self.assertEqual(route[stage][-1]['action'],'observe')
            self.assertEqual(route[stage][-1]['pose'],data['observe']['pose'])
        self.assertEqual(route['pick'][-3]['pose'],data['place'])
        self.assertEqual(route['pick'][-2]['action'],'release')

    def test_go_observe_sends_angles_not_coords(self):
        s,cfg,_=source_fixture()
        pose=flow.taught_data(s,cfg)['observe']['pose']
        robot=Robot.__new__(Robot)
        robot.cfg=cfg
        robot.mc=mock.Mock()
        robot.mc.get_angles.return_value=pose['angles']
        robot.mc.get_coords.return_value=pose['coords']
        robot.mc.is_moving.return_value=0
        with mock.patch('cube_pick.hardware.read_frame_state',return_value=pose['frame_state']), mock.patch('cube_pick.hardware.time.sleep'):
            robot.go_observe(pose)
        robot.mc.send_angles.assert_called_once_with(pose['angles'],cfg['robot']['speed'])
        robot.mc.send_coords.assert_not_called()

    def test_stopped_at_wrong_joint_angles_is_not_success(self):
        s,cfg,_=source_fixture()
        pose=flow.taught_data(s,cfg)['observe']['pose']
        robot=Robot.__new__(Robot)
        robot.cfg=cfg
        robot.mc=mock.Mock()
        robot.mc.get_angles.return_value=[x+6 for x in pose['angles']]
        robot.mc.get_coords.return_value=[0]*6
        robot.mc.is_moving.return_value=0
        with mock.patch('cube_pick.hardware.read_frame_state',return_value=pose['frame_state']), mock.patch('cube_pick.hardware.time.sleep'), mock.patch('cube_pick.hardware.time.monotonic',side_effect=[0,1,1,26]):
            with self.assertRaisesRegex(RuntimeError,'关节回观察位超时'):
                robot.go_observe(pose)

    def test_joint_limit_failure_reports_controller_error_without_retry_or_clear(self):
        s,cfg,_=source_fixture()
        pose=flow.taught_data(s,cfg)['observe']['pose']
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock()
        robot.mc.get_angles.return_value=[108.45,-30.14,-151.52,89.73,-.17,-47.63]
        robot.mc.get_coords.return_value=[20.2,139.8,91,178.69,1.19,66.69]
        robot.mc.is_moving.return_value=0
        robot.mc.get_error_information.return_value=3
        clock=[0.]
        robot.ui_wait=lambda seconds: clock.__setitem__(0,clock[0]+seconds)
        with mock.patch('cube_pick.hardware.read_frame_state',return_value=pose['frame_state']), mock.patch('cube_pick.hardware.time.monotonic',side_effect=lambda:clock[0]):
            with self.assertRaisesRegex(RuntimeError,'第3关节超过限位'):
                robot.go_observe(pose)
        robot.mc.send_angles.assert_called_once()
        robot.mc.clear_error_information.assert_not_called()
        robot.mc.get_error_information.assert_called_once()

    def test_failed_error_query_is_diagnostic_only(self):
        robot=Robot.__new__(Robot); robot.mc=mock.Mock()
        robot.mc.get_error_information.side_effect=OSError('串口无响应')
        self.assertIn('读取失败', robot.joint_fault_detail())
        robot.mc.clear_error_information.assert_not_called()

    def test_reported_return_error_passes_legacy_joint_check(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        target={'angles':[83.14,-30.84,-27.07,-31.46,4.57,-51.76],
                'coords':[84.8,204.8,240.5,-176.02,2.34,45.01],
                'frame_state':data['observe']['pose']['frame_state']}
        actual={'angles':[82.35,-32.69,-26.98,-32.87,3.86,-52.38],
                'coords':[88.4,205.5,232.0,-178.49,4.37,44.7],
                'frame_state':target['frame_state']}
        self.assertTrue(observation_matches(actual,target,cfg))
        strict=copy.deepcopy(cfg)
        strict['robot'].pop('legacy_joint_observe')
        self.assertFalse(observation_matches(actual,target,strict))
        robot=Robot.__new__(Robot)
        robot.cfg=cfg
        robot.mc=mock.Mock()
        robot.mc.get_angles.return_value=actual['angles']
        robot.mc.get_coords.return_value=actual['coords']
        robot.mc.is_moving.return_value=0
        with mock.patch('cube_pick.hardware.read_frame_state',return_value=target['frame_state']), mock.patch('cube_pick.hardware.time.sleep'):
            robot.go_observe(target)
        with mock.patch.object(robot,'snapshot',return_value=actual):
            robot.require_observe(target)
        data['observe']['pose']=target
        with mock.patch.object(robot,'snapshot',return_value=actual), mock.patch.object(robot,'validate_route'), mock.patch.object(robot,'require_observe'), mock.patch.object(flow,'countdown'), mock.patch.object(flow,'lock_for_teaching'), mock.patch.object(flow,'execute_steps') as run:
            flow.startup(robot,cfg,data)
        run.assert_called_once()

    def test_invalid_feedback_never_passes_joint_check(self):
        s,cfg,_=source_fixture()
        pose=flow.taught_data(s,cfg)['observe']['pose']
        self.assertFalse(observation_matches({'angles':pose['angles'],'coords':None},pose,cfg))

    def test_return_fault_stops_without_pump(self):
        s,cfg,_=source_fixture()
        pose=flow.taught_data(s,cfg)['observe']['pose']
        robot=mock.Mock()
        robot.go_observe.side_effect=RuntimeError('回位失败')
        with mock.patch('cube_pick.hardware.Pump') as pump:
            with self.assertRaisesRegex(RuntimeError,'回位失败'):
                execute_steps(robot,cfg,[observe_step(pose)])
        robot.stop.assert_called_once()
        pump.assert_not_called()

    def test_return_only_cli_never_captures_camera_or_pump(self):
        s,cfg,_=source_fixture()
        with mock.patch.object(flow,'load_source',return_value=s), mock.patch('sys.argv',['button_standalone_auto.py','--return-only']), mock.patch('cube_pick.hardware.Robot'), mock.patch.object(flow,'startup') as start, mock.patch.object(flow,'capture_target') as camera, mock.patch('cube_pick.hardware.Pump') as pump:
            flow.main()
        self.assertTrue(start.call_args.kwargs['return_only'])
        camera.assert_not_called()
        pump.assert_not_called()


if __name__ == '__main__':
    unittest.main()
