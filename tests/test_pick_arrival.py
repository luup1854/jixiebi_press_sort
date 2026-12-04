"""现场上方反馈回归：只放宽有余量的上方点，接触不到位不启泵。"""
import unittest
import io
import contextlib
from unittest import mock
from cube_pick.hardware import Robot, coordinate_arrival, arrival_detail, StoppedFeedbackGuard
from cube_pick.guided_routes import execute_steps, check_route
from cube_pick.button_routes import build
from cube_pick import button_workflow as flow
from test_button_workflow import source_fixture


class ArrivalTests(unittest.TestCase):
    target=[57.51029922507907,218.76499687650053,132.9,179.73,.94,50.7]
    actual=[54.2,215.8,124.9,177.41,3.46,50.88]
    policy={'kind':'clearance','surface_z':102.9}

    def test_taught_place_sends_joint_angles_not_inverse_kinematics_coords(self):
        s,cfg,_=source_fixture(); pose=flow.taught_data(s,cfg)['place']
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock(); robot.ui_wait=mock.Mock()
        robot.mc.get_angles.return_value=[x+1 for x in pose['angles']]
        robot.mc.get_coords.return_value=[pose['coords'][0]+8]+pose['coords'][1:]
        robot.mc.is_moving.return_value=0
        with mock.patch('cube_pick.hardware.read_frame_state',return_value=pose['frame_state']):
            robot.go_taught_pose(pose)
        robot.mc.send_angles.assert_called_once_with(pose['angles'],cfg['robot']['speed'])
        robot.mc.send_coords.assert_not_called()
        self.assertEqual(robot.mc.get_angles.call_count,3)

    def test_failed_taught_placement_keeps_pump_on_and_stops(self):
        s,cfg,_=source_fixture()
        route=build(cfg,flow.taught_data(s,cfg),[24.6,198.9],94.4)['pick']
        robot=mock.Mock(); pump=mock.Mock(); robot.go_taught_pose.side_effect=RuntimeError('放置不到位')
        with mock.patch('cube_pick.hardware.Pump',return_value=pump), self.assertRaisesRegex(RuntimeError,'放置不到位'):
            execute_steps(robot,cfg,route,use_pump=True)
        pump.on.assert_called_once(); pump.release.assert_not_called()
        robot.go_observe.assert_called_once(); robot.stop.assert_called_once()

    def test_stopped_feedback_guard_resets_on_motion_progress_and_invalid_feedback(self):
        guard=StoppedFeedbackGuard(); p=[0,0,100,180,0,0]
        self.assertFalse(guard.update(p,0,False,0))
        self.assertFalse(guard.update(p,0,False,1.9))
        self.assertTrue(guard.update(p,0,False,2))
        self.assertFalse(guard.update(p,1,False,3))
        self.assertFalse(guard.update(p,0,False,4))
        self.assertFalse(guard.update([1]+p[1:],0,False,6))
        self.assertFalse(guard.update(None,0,False,9))
        self.assertFalse(guard.update(p,0,True,10))

    def test_stopped_off_target_reports_early_instead_of_waiting_25_seconds(self):
        _,cfg,_=source_fixture()
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock()
        robot.mc.get_coords.return_value=self.actual; robot.mc.is_moving.return_value=0
        clock=[0.]
        robot.ui_wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds)
        with mock.patch('cube_pick.hardware.time.monotonic',side_effect=lambda:clock[0]):
            with self.assertRaisesRegex(RuntimeError,'不再空等25秒'):
                robot.move(self.target)
        self.assertLess(clock[0],4)
        robot.mc.send_coords.assert_called_once()

    def test_execute_still_checks_contact_before_pump(self):
        s,cfg,_=source_fixture()
        cfg['robot']['cartesian_wait_stopped']=True
        data=flow.taught_data(s,cfg)
        data['contact_reference']['coords']=[55.88,180.34,102.9,178.7,-.36,150.2]
        data['place']['coords'][2]=102.9
        route=build(cfg,data,[55.88,180.34],102.9)['pick'][:3]
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock()
        robot.mc.is_power_on.return_value=1; robot.mc.is_all_servo_enable.return_value=1
        robot.mc.is_moving.return_value=0
        robot.mc.get_coords.return_value=[53.8,180.2,129.9,179.89,1.29,150.47]
        clock=[0.]; robot.ui_wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds)
        with mock.patch('cube_pick.hardware.time.monotonic',side_effect=lambda:clock[0]), \
             mock.patch('cube_pick.hardware.Pump') as pump:
            with self.assertRaisesRegex(RuntimeError,'未到位'):
                execute_steps(robot,cfg,route,use_pump=True)
        pump.assert_not_called()
        self.assertEqual(robot.mc.send_coords.call_count,2)
        robot.mc.stop.assert_called_once()

    def test_carry_via_observe_wait_then_place_with_pump_held(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        route=build(cfg,data,[24.6,198.9],94.4)['pick']
        self.assertEqual([x['action'] for x in route],
                         ['move','move','pump_on','observe','wait','joint','release','observe'])
        robot=mock.Mock(); pump=mock.Mock(); events=[]
        robot.move.side_effect=lambda p,**kw:events.append(('move',p))
        robot.go_observe.side_effect=lambda p:events.append(('observe',p))
        robot.wait.side_effect=lambda seconds:events.append(('wait',seconds))
        robot.go_taught_pose.side_effect=lambda p:events.append(('place',p))
        pump.on.side_effect=lambda:events.append(('on',None))
        pump.release.side_effect=lambda:events.append(('release',None))
        with mock.patch('cube_pick.hardware.Pump',return_value=pump):
            execute_steps(robot,cfg,route,use_pump=True)
        self.assertEqual(events[3:5],[('observe',data['observe']['pose']),('wait',0.5)])
        self.assertEqual(events[5],('place',data['place']))
        self.assertEqual(events[6],('release',None))
        pump.on.assert_called_once(); pump.release.assert_called_once()

    def test_cancel_half_second_wait_does_not_release_or_go_to_place(self):
        s,cfg,_=source_fixture()
        route=build(cfg,flow.taught_data(s,cfg),[24.6,198.9],94.4)['pick']
        robot=mock.Mock(); pump=mock.Mock()
        robot.wait.side_effect=KeyboardInterrupt('q')
        with mock.patch('cube_pick.hardware.Pump',return_value=pump), self.assertRaises(KeyboardInterrupt):
            execute_steps(robot,cfg,route,use_pump=True)
        self.assertEqual(robot.move.call_count,2)
        robot.go_observe.assert_called_once(); robot.stop.assert_called_once()
        pump.on.assert_called_once(); pump.release.assert_not_called()

    def test_invalid_wait_or_low_carry_observe_rejected_before_execution(self):
        s,cfg,_=source_fixture()
        for seconds in (None,True,float('nan'),-1,0,6):
            with self.assertRaises(ValueError):
                check_route(cfg,[{'action':'wait','seconds':seconds}])
        data=flow.taught_data(s,cfg)
        data['place']['angles']=[0]*5
        with self.assertRaisesRegex(ValueError,'关节角无效'):
            build(cfg,data,[24.6,198.9],94.4)

    def test_current_readonly_lift_feedback_passes_existing_gate(self):
        _,cfg,_=source_fixture()
        target=[21.09417024751042,199.3236051738458,134.4,179.21,2.12,45.22]
        actual=[23.4,195.5,123.9,175.88,4.43,45.2]
        policy={'kind':'transfer_clearance','surface_z':94.4}
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock()
        robot.mc.get_coords.return_value=actual; robot.mc.is_moving.return_value=0
        robot.ui_wait=mock.Mock()
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            robot.move(target,policy)
        self.assertEqual(robot.mc.get_coords.call_count,3)
        self.assertIn('连续通过=3/3',output.getvalue())
        self.assertIn('本次反馈符合到位条件',output.getvalue())

    def test_cancel_during_preview_reports_cached_feedback_without_extra_reads(self):
        _,cfg,_=source_fixture()
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock()
        robot.mc.get_coords.return_value=self.actual; robot.mc.is_moving.return_value=0
        robot.ui_wait=mock.Mock(side_effect=[None,KeyboardInterrupt('q')])
        output=io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(KeyboardInterrupt):
            robot.move(self.target,self.policy)
        robot.mc.get_coords.assert_called_once()
        robot.mc.is_moving.assert_called_once()
        self.assertIn('刷新预览/等待下一次反馈',output.getvalue())
        self.assertIn('连续通过=1/3',output.getvalue())

    def test_diagnostics_distinguish_height_error_and_motion_status(self):
        detail=arrival_detail(self.actual,self.target,0)
        self.assertIn('XYZ超限',detail)
        self.assertIn('控制器仍报告运动中',arrival_detail(self.actual,self.target,1,self.policy))
        self.assertIn('坐标反馈无效',arrival_detail(None,self.target,0))

    def test_direct_route_has_no_generated_lift_or_place_cartesian_point(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        route=build(cfg,data,[24.6,198.9],94.4)['pick']
        self.assertEqual(route[1]['coords'][2],94.4)
        self.assertEqual(route[5]['pose'],data['place'])
        self.assertEqual(route[6]['action'],'release')
        self.assertFalse(any(step.get('arrival',{}).get('kind')=='transfer_clearance' for step in route))

    def test_old_lift_feedback_is_not_permission_to_transfer(self):
        target=[24.607,198.9299,134.4,179.21,2.12,45.22]
        policy={'kind':'transfer_clearance','surface_z':94.4}
        old=[23.5,195.1,114.2,175.9,4.43,46.17]
        self.assertFalse(coordinate_arrival(old,target,policy))
        # Synthetic higher feedback: same error at a 10mm higher command.
        higher=old[:]; higher[2]+=10
        self.assertTrue(coordinate_arrival(higher,target,policy))
        for index,value in [(0,target[0]+5.1),(2,114.3),(2,target[2]+12.1),
                            (3,target[3]+5.1),(2,float('nan'))]:
            bad=higher[:]; bad[index]=value
            self.assertFalse(coordinate_arrival(bad,target,policy))
        with self.assertRaises(ValueError):
            coordinate_arrival(old,target[:2]+[124.4]+target[3:],policy)

    def test_full_route_with_simulated_transfer_feedback_releases_after_placement(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        route=build(cfg,data,[24.6,198.9],94.4)['pick']
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock()
        robot.ui_wait=mock.Mock(); robot.require_ready=mock.Mock()
        robot.validate_route=mock.Mock(); robot.go_observe=mock.Mock(); robot.go_taught_pose=mock.Mock()
        robot.mc.is_moving.return_value=0
        feedback=[]; events=[]
        for step in route:
            if step['action']=='move':
                actual=step['coords'][:]
                if step.get('arrival',{}).get('kind')=='transfer_clearance':
                    actual[0]+=3; actual[2]-=10; actual[3]-=3.3
                feedback.extend([actual]*3)
        robot.mc.get_coords.side_effect=feedback
        robot.mc.send_coords.side_effect=lambda coords,*a: events.append(('move',coords))
        robot.go_taught_pose.side_effect=lambda pose:events.append(('place',pose))
        pump=mock.Mock(); pump.on.side_effect=lambda:events.append(('on',None))
        pump.release.side_effect=lambda:events.append(('release',None))
        with mock.patch('cube_pick.hardware.Pump',return_value=pump):
            execute_steps(robot,cfg,route,use_pump=True)
        release_index=next(i for i,e in enumerate(events) if e[0]=='release')
        self.assertEqual(events[release_index-1],('place',data['place']))
        pump.on.assert_called_once(); pump.release.assert_called_once()
        self.assertEqual(robot.go_observe.call_count,2)

    def test_failed_carry_return_stops_without_placement_or_release(self):
        s,cfg,_=source_fixture()
        route=build(cfg,flow.taught_data(s,cfg),[24.6,198.9],94.4)['pick']
        robot=mock.Mock(); robot.go_observe.side_effect=RuntimeError('带物回观察位失败')
        pump=mock.Mock()
        with mock.patch('cube_pick.hardware.Pump',return_value=pump):
            with self.assertRaisesRegex(RuntimeError,'带物回观察位失败'):
                execute_steps(robot,cfg,route,use_pump=True)
        self.assertEqual(robot.move.call_count,2)
        pump.on.assert_called_once(); pump.release.assert_not_called()
        robot.go_taught_pose.assert_not_called(); robot.stop.assert_called_once()

    def test_confirmed_touch_414mm_feedback_reaches_pump(self):
        s,cfg,_=source_fixture(); data=flow.taught_data(s,cfg)
        target=[37.095494388389035,186.908125448783,94.4,179.21,2.12,45.22]
        data['contact_reference']['coords']=target
        data['place']['coords'][2]=92.7
        route=build(cfg,data,target[:2],target[2])['pick'][:3]
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock()
        robot.ui_wait=mock.Mock(); robot.require_ready=mock.Mock(); robot.validate_route=mock.Mock()
        robot.mc.is_moving.return_value=0
        actual=[33.1,188.0,94.9,178.62,1.82,46.54]
        robot.mc.get_coords.side_effect=[[33.3,187.0,121.8,177.64,2.56,46.51]]*3+[actual]*3
        pump=mock.Mock()
        with mock.patch('cube_pick.hardware.Pump',return_value=pump):
            execute_steps(robot,cfg,route,use_pump=True)
        pump.on.assert_called_once(); pump.release.assert_not_called()
        self.assertEqual(robot.mc.get_coords.call_count,6)
        self.assertNotIn('超限',arrival_detail(actual,target,0,{'kind':'suction_contact'}))

    def test_latest_contact_feedback_passes_separate_xy_and_height_checks(self):
        target=[15.286179363022367,205.37384128184289,94.2,177.82,2.05,39.24]
        actual=[18.5,205.1,94.1,177.2,1.88,39.05]
        self.assertFalse(coordinate_arrival(actual,target))
        self.assertTrue(coordinate_arrival(actual,target,{'kind':'suction_contact'}))
        for index,value in [(0,target[0]+6.1),(2,target[2]+2.1),
                            (2,target[2]-1.1),(3,target[3]+3.1),(1,float('nan'))]:
            bad=list(actual)
            bad[index]=value
            self.assertFalse(coordinate_arrival(bad,target,{'kind':'suction_contact'}))

    def test_user_confirmed_contact_528mm(self):
        target=[96.5070356784,178.8441835924,101.9,-173.13,2.45,158.24]
        actual=[91.6,180.8,102.2,-172.39,1.41,159.51]
        self.assertTrue(coordinate_arrival(actual,target,{'kind':'suction_contact'}))
        above=actual[:]; above[2]+=27
        self.assertFalse(coordinate_arrival(above,target,{'kind':'suction_contact'}))

    def test_user_confirmed_contact_130mm_above_target(self):
        target=[108.9749967665,173.451452899,103.6,-179.22,-.96,136.31]
        actual=[106.5,175.3,104.9,-179.03,-1.16,136.74]
        policy={'kind':'suction_contact'}
        self.assertTrue(coordinate_arrival(actual,target,policy))
        self.assertNotIn('超限',arrival_detail(actual,target,0,policy))
        for z in (target[2]+2.1,target[2]-1.1,target[2]+27):
            bad=actual[:]; bad[2]=z
            self.assertFalse(coordinate_arrival(bad,target,policy))
            self.assertIn('Z差超限',arrival_detail(bad,target,0,policy))

    def test_previous_three_mm_height_error_still_cannot_start_suction(self):
        target=[16.652534561713534,190.6850664246461,102.4,179.73,.94,50.7]
        actual=[20.4,189.3,99.4,178.23,1.88,50.32]
        self.assertFalse(coordinate_arrival(actual,target,{'kind':'suction_contact'}))

    def test_contact_policy_is_not_applied_to_lift_or_place(self):
        s,cfg,_=source_fixture()
        route=build(cfg,flow.taught_data(s,cfg),s['approach_COORDS'][:2],s['approach_COORDS'][2])['pick']
        indices=[i for i,step in enumerate(route) if step.get('arrival',{}).get('kind')=='suction_contact']
        self.assertEqual(indices,[1])
        self.assertEqual(route[2]['action'],'pump_on')
        self.assertEqual(route[5]['action'],'joint')

    def test_latest_field_feedback_reaches_pump_with_real_arrival_logic(self):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        target=[15.286179363022367,205.37384128184289,94.2,177.82,2.05,39.24]
        data['contact_reference']['coords']=target
        data['place']['coords'][2]=94.1
        route=build(cfg,data,target[:2],94.2)['pick'][:3]
        robot=Robot.__new__(Robot)
        robot.cfg=cfg
        robot.mc=mock.Mock()
        robot.ui_wait=mock.Mock()
        robot.mc.is_power_on.return_value=1
        robot.mc.is_all_servo_enable.return_value=1
        robot.mc.is_moving.return_value=0
        robot.mc.get_coords.side_effect=([[19.1,202.8,119.0,175.27,2.73,38.98]]*3+
                                        [[18.5,205.1,94.1,177.2,1.88,39.05]]*3)
        events=[]
        robot.mc.send_coords.side_effect=lambda coords,*args:events.append(('move',coords[2]))
        pump=mock.Mock()
        pump.on.side_effect=lambda:events.append(('pump_on',None))
        with mock.patch('cube_pick.hardware.Pump',return_value=pump):
            execute_steps(robot,cfg,route,use_pump=True)
        self.assertEqual(events,[('move',124.2),('move',94.2),('pump_on',None)])
        self.assertEqual(robot.mc.send_coords.call_args_list[0].args[2], 1)
        self.assertEqual(robot.mc.send_coords.call_args_list[1].args[2], 0)
        self.assertEqual(robot.mc.get_coords.call_count,6)
        pump.release.assert_not_called()

    def test_second_field_feedback_passes_only_as_hover_not_contact(self):
        target=[31.01652604385806,204.8865404240702,132.9,179.73,.94,50.7]
        actual=[35.4,200.4,125.8,177.36,3.1,50.18]
        self.assertTrue(coordinate_arrival(actual,target,self.policy))
        self.assertFalse(coordinate_arrival(actual,target))
        self.assertFalse(coordinate_arrival(actual,target[:2]+[102.4]+target[3:]))
        # 即使单独XY和Z差都不足10mm，合计超出10mm仍不能放行。
        outside=[target[0]+8,target[1],target[2]-8]+target[3:]
        self.assertFalse(coordinate_arrival(outside,target,self.policy))

    def test_reported_feedback_passes_above_but_not_contact_policy(self):
        self.assertTrue(coordinate_arrival(self.actual,self.target,self.policy))
        self.assertFalse(coordinate_arrival(self.actual,self.target))
        self.assertFalse(coordinate_arrival(self.actual,self.target[:2]+[102.4]+self.target[3:]))

    def test_clearance_and_xy_are_still_checked(self):
        for changes in ({2:122.8},{0:50.},{2:float('nan')},{3:160.}):
            actual=list(self.actual)
            for i,v in changes.items(): actual[i]=v
            self.assertFalse(coordinate_arrival(actual,self.target,self.policy))
        with self.assertRaises(ValueError):
            coordinate_arrival(self.actual,self.target,{'kind':'clearance','surface_z':120.})

    def test_actual_feedback_reaches_next_step_without_timeout(self):
        _,cfg,_=source_fixture()
        robot=Robot.__new__(Robot)
        robot.cfg=cfg
        robot.mc=mock.Mock()
        robot.mc.get_coords.return_value=self.actual
        robot.mc.is_moving.return_value=0
        robot.ui_wait=mock.Mock()
        robot.move(self.target,arrival=self.policy)
        self.assertGreaterEqual(robot.ui_wait.call_count,3)
        robot.mc.send_coords.assert_called_once_with(self.target,cfg['robot']['speed'],1)

    def test_failed_contact_never_initializes_or_starts_pump(self):
        s,cfg,_=source_fixture()
        route=build(cfg,flow.taught_data(s,cfg),s['approach_COORDS'][:2],s['approach_COORDS'][2])['pick']
        robot=mock.Mock()
        robot.move.side_effect=[None,RuntimeError('接触位不到位')]
        with mock.patch('cube_pick.hardware.Pump') as pump:
            with self.assertRaisesRegex(RuntimeError,'接触位'):
                execute_steps(robot,cfg,route,use_pump=True)
        pump.assert_not_called()
        robot.stop.assert_called_once()
        self.assertIn('arrival',robot.move.call_args_list[0].kwargs)
        self.assertEqual(robot.move.call_args_list[1].kwargs['arrival'],{'kind':'suction_contact'})

    def test_field_hover_feedback_continues_to_contact_then_pump(self):
        cases=[(self.target,self.actual),
               ([31.01652604385806,204.8865404240702,132.9,179.73,.94,50.7],
                [35.4,200.4,125.8,177.36,3.1,50.18])]
        for target,actual in cases:
            with self.subTest(target=target):
                self.check_hover_to_contact(target,actual)

    def check_hover_to_contact(self,target,actual):
        s,cfg,_=source_fixture()
        data=flow.taught_data(s,cfg)
        contact=target[:2]+[102.4]+target[3:]
        data['contact_reference']['coords']=contact
        data['place']['coords'][2]=102.9
        route=build(cfg,data,target[:2],102.4)['pick'][:3]
        robot=Robot.__new__(Robot)
        robot.cfg=cfg
        robot.mc=mock.Mock()
        robot.ui_wait=mock.Mock()
        robot.mc.is_power_on.return_value=1
        robot.mc.is_all_servo_enable.return_value=1
        robot.mc.is_moving.return_value=0
        robot.mc.get_coords.side_effect=[actual]*3+[contact]*3
        events=[]
        robot.mc.send_coords.side_effect=lambda coords,*args:events.append(('move',coords[2]))
        pump=mock.Mock()
        pump.on.side_effect=lambda:events.append(('pump_on',None))
        with mock.patch('cube_pick.hardware.Pump',return_value=pump):
            execute_steps(robot,cfg,route,use_pump=True)
        self.assertEqual(events,[('move',132.4),('move',102.4),('pump_on',None)])
        pump.release.assert_not_called()

    def test_pump_is_created_only_after_contact_and_before_lifting(self):
        s,cfg,_=source_fixture()
        route=build(cfg,flow.taught_data(s,cfg),s['approach_COORDS'][:2],s['approach_COORDS'][2])['pick']
        robot=mock.Mock()
        events=[]
        robot.move.side_effect=lambda *a,**kw:events.append('move')
        robot.go_observe.side_effect=lambda *a:events.append('observe')
        pump=mock.Mock()
        pump.on.side_effect=lambda:events.append('pump_on')
        with mock.patch('cube_pick.hardware.Pump',side_effect=lambda cfg:events.append('init') or pump):
            execute_steps(robot,cfg,route,use_pump=True)
        self.assertEqual(events[:5],['move','move','init','pump_on','observe'])
        pump.release.assert_called_once()

    def test_cancel_preview_during_movement_stops_route_before_pump(self):
        s,cfg,_=source_fixture()
        route=build(cfg,flow.taught_data(s,cfg),s['approach_COORDS'][:2],s['approach_COORDS'][2])['pick']
        robot=mock.Mock()
        robot.move.side_effect=KeyboardInterrupt('q')
        with mock.patch('cube_pick.hardware.Pump') as pump:
            with self.assertRaises(KeyboardInterrupt):
                execute_steps(robot,cfg,route,use_pump=True)
        pump.assert_not_called()
        robot.stop.assert_called_once()

if __name__=='__main__':
    unittest.main()
