"""按钮式吸附入口：文件保存、旧公式候选、单帧目标处理；无真实硬件。"""
import ast
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from cube_pick import button_workflow as flow
from cube_pick.source_config import SOURCE, load_source, save_source, hsv_changes
from cube_pick.settings import digest
from test_planar_pick import fixture


def source_fixture():
    cfg, data, model, scene = fixture()
    s = load_source()
    s.update(MARKER_REAL_DIST=235.0, observion_VISION=copy.deepcopy(scene),
             TEACH_FRAME_STATE=data['observe']['pose']['frame_state'])
    for prefix, pose in (('observion',data['observe']['pose']),('approach',data['points']['0']['pose']),('place',data['place'])):
        s[prefix+'_ANGLES'] = pose['angles']
        s[prefix+'_COORDS'] = pose['coords']
    s['TEACH_VISION_KEY'] = flow.vision_signature(s)
    return s, flow.configuration(s), scene


class SourceTests(unittest.TestCase):
    def test_atomic_save_preserves_program_and_backup(self):
        root_before = SOURCE.read_text()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'button_standalone_auto.py'
            original = SOURCE.read_text()
            path.write_text(original)
            backup = save_source({'MARKER_REAL_DIST': 235.0}, path)
            self.assertEqual(backup.read_text(), original)
            self.assertEqual(load_source(path)['MARKER_REAL_DIST'], 235)
            self.assertEqual(path.read_text().split('# END SAVED CONFIG')[1], original.split('# END SAVED CONFIG')[1])
            self.assertEqual(SOURCE.read_text(), root_before)

    def test_rejects_code_in_config_without_execution(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'bad.py'
            path.write_text('# BEGIN SAVED CONFIG\nx = print("bad")\n# END SAVED CONFIG\n')
            with self.assertRaises(ValueError):
                load_source(path)

    def test_picker_wraparound_preserves_selected_mask(self):
        x = hsv_changes([164,100,60], [10,255,255])
        self.assertEqual(x['RED_LO_1'], [0,100,60])
        self.assertEqual(x['RED_HI_2'], [179,255,255])
        x = hsv_changes([0,100,60], [10,255,255])
        self.assertEqual(x['RED_LO_1'], x['RED_LO_2'])
        with self.assertRaises(ValueError):
            hsv_changes([0,255,60],[10,100,255])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        patcher=mock.patch.object(flow,'LivePreview')
        self.live_factory=patcher.start()
        self.addCleanup(patcher.stop)

    def test_reused_v2_functions_match_named_button_project(self):
        old = SOURCE.parent.parent/'机械臂识别按压按钮'/'button_standalone_auto.py'
        names = {'calculate_center','pixel_to_robot'}
        def functions(path):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse(path.read_text(encoding='utf-8')).body
                    if isinstance(node, ast.FunctionDef) and node.name in names}
        self.assertEqual(functions(old), functions(flow.LEGACY))

    def test_old_formula_anchor_and_displacement(self):
        s, cfg, scene = source_fixture()
        np.testing.assert_allclose(flow.candidate_xy(s,scene), s['approach_COORDS'][:2])
        other = copy.deepcopy(scene)
        other['pixel'][0] += 10
        ratio = flow.marker_geometry(scene,235)[2]
        expected = [s['approach_COORDS'][0]-.0271451712*10*ratio,
                    s['approach_COORDS'][1]-.699501847*10*ratio]
        np.testing.assert_allclose(flow.candidate_xy(s,other), expected)
        other['pixel'] = [scene['pixel'][0], scene['pixel'][1]+10]
        expected = [s['approach_COORDS'][0]-1.25546503*10*ratio,
                    s['approach_COORDS'][1]+.121627331*10*ratio]
        np.testing.assert_allclose(flow.candidate_xy(s,other), expected)

    def test_marker_shift_uses_current_geometry_without_three_pixel_gate(self):
        s,cfg,scene = source_fixture()
        changed = copy.deepcopy(scene)
        changed['markers'] = (np.asarray(scene['markers'])+[8,5]).tolist()
        changed['pixel'] = (np.asarray(scene['pixel'])+[8,5]).tolist()
        np.testing.assert_allclose(flow.candidate_xy(s,changed),s['approach_COORDS'][:2])

    def test_bad_geometry_and_resolution_still_rejected(self):
        s,cfg,scene=source_fixture()
        for field,value in [('frame_shape',[240,320]),('markers',[[float('nan'),0]]*8),
                            ('markers',[[10,10]]*8),('pixel',[float('nan'),0])]:
            changed=copy.deepcopy(scene)
            changed[field]=value
            with self.assertRaises(ValueError):
                flow.candidate_xy(s,changed)

    def test_capture_reuses_live_session_and_reports_marker_shift(self):
        s,cfg,scene=source_fixture()
        data=flow.taught_data(s,cfg)
        changed=copy.deepcopy(scene)
        changed['markers']=(np.asarray(scene['markers'])+12).tolist()
        robot=mock.Mock()
        live=mock.Mock()
        def detected(validate):
            validate(changed)
            return changed
        live.acquire.side_effect=detected
        self.assertIs(flow.capture_target(robot,cfg,data,live),changed)
        live.acquire.assert_called_once()
        self.assertEqual(robot.require_observe.call_count,2)

    def test_color_change_invalidates_teaching(self):
        s,cfg,scene = source_fixture()
        s['RED_LO_1'][1] += 1
        with self.assertRaisesRegex(ValueError, '取色'):
            flow.taught_data(s,cfg)

    def test_execute_without_hover_uses_latest_target_and_validates_before_motion(self):
        s,cfg,scene = source_fixture()
        latest=copy.deepcopy(scene)
        latest['pixel'][0]+=12
        robot=mock.Mock()
        events=[]
        robot.validate_route.side_effect=lambda route: events.append(('validate',route))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(flow,'RECEIPTS',Path(d)/'none.json'), mock.patch.object(flow,'load_source',return_value=s), mock.patch.object(flow,'read_json',return_value={'pump_key':digest(cfg['pump'])}), mock.patch.dict('os.environ',{'DISPLAY':':0'}), mock.patch('sys.argv',['button_standalone_auto.py','--execute','--once']), mock.patch('cube_pick.hardware.Robot',return_value=robot), mock.patch.object(flow,'startup'), mock.patch.object(flow,'capture_target',return_value=latest) as capture, mock.patch.object(flow,'countdown') as timer, mock.patch.object(flow,'execute_steps',side_effect=lambda *args,**kwargs:events.append(('execute',args[2],kwargs))) as execute:
            flow.main()
        timer.assert_not_called(); capture.assert_called_once()
        self.assertEqual([event[0] for event in events],['validate','validate','execute'])
        final_route=execute.call_args.args[2]
        self.assertEqual(final_route,events[1][1])
        np.testing.assert_allclose(final_route[0]['coords'][:2],flow.candidate_xy(s,latest))
        self.assertTrue(execute.call_args.kwargs['use_pump'])
        self.live_factory.assert_called_once()
        self.live_factory.return_value.idle.assert_called_once()
        self.live_factory.return_value.close.assert_called_once()

    def test_loop_recaptures_new_xy_keeps_place_and_one_camera(self):
        s,cfg,scene=source_fixture()
        second=copy.deepcopy(scene); second['pixel'][0]+=15
        robot=mock.Mock()
        with mock.patch.object(flow,'load_source',return_value=s), mock.patch.object(flow,'read_json',return_value={'pump_key':digest(cfg['pump'])}), mock.patch.dict('os.environ',{'DISPLAY':':0'}), mock.patch('sys.argv',['button_standalone_auto.py','--execute']), mock.patch('cube_pick.hardware.Robot',return_value=robot), mock.patch.object(flow,'startup') as startup, mock.patch.object(flow,'capture_target',side_effect=[scene,second,KeyboardInterrupt('q')]) as capture, mock.patch.object(flow,'countdown'), mock.patch.object(flow,'execute_steps') as execute:
            with self.assertRaises(KeyboardInterrupt):
                flow.main()
        self.assertEqual(execute.call_count,2)
        first,second_route=[call.args[2] for call in execute.call_args_list]
        self.assertNotEqual(first[0]['coords'][:2],second_route[0]['coords'][:2])
        self.assertEqual(first[5],second_route[5])
        self.assertEqual(first[-1],second_route[-1])
        self.assertEqual(capture.call_count,3)
        self.assertEqual(robot.require_observe.call_count,2)
        startup.assert_called_once(); self.live_factory.assert_called_once()
        self.live_factory.return_value.idle.assert_not_called()
        self.live_factory.return_value.close.assert_called_once(); robot.close.assert_called_once()

    def test_loop_motion_failure_does_not_start_another_cycle(self):
        s,cfg,scene=source_fixture()
        with mock.patch.object(flow,'load_source',return_value=s), mock.patch.object(flow,'read_json',return_value={'pump_key':digest(cfg['pump'])}), mock.patch.dict('os.environ',{'DISPLAY':':0'}), mock.patch('sys.argv',['button_standalone_auto.py','--execute']), mock.patch('cube_pick.hardware.Robot'), mock.patch.object(flow,'startup'), mock.patch.object(flow,'capture_target',return_value=scene) as capture, mock.patch.object(flow,'countdown'), mock.patch.object(flow,'execute_steps',side_effect=RuntimeError('运动失败')) as execute:
            with self.assertRaisesRegex(RuntimeError,'运动失败'):
                flow.main()
        execute.assert_called_once(); self.assertEqual(capture.call_count,1)

    def test_pickup_filter_ignores_place_region_and_invalid_targets(self):
        s,cfg,scene=source_fixture(); data=flow.taught_data(s,cfg)
        choose=flow.pickup_filter(s,cfg,data)
        place=data['place']['coords'][:2]
        with mock.patch.object(flow,'candidate_xy',return_value=place):
            self.assertFalse(choose(scene))
        with mock.patch.object(flow,'candidate_xy',return_value=[place[0]+30,place[1]]):
            self.assertFalse(choose(scene))
        with mock.patch.object(flow,'candidate_xy',return_value=[10000,10000]):
            self.assertFalse(choose(scene))
        with mock.patch.object(flow,'candidate_xy',return_value=[place[0]-40,place[1]]):
            self.assertTrue(choose(scene))

    def test_missing_pump_verification_still_blocks_connection(self):
        s,cfg,scene=source_fixture()
        with mock.patch.object(flow,'load_source',return_value=s), mock.patch.object(flow,'read_json',return_value={}), mock.patch.dict('os.environ',{'DISPLAY':':0'}), mock.patch('sys.argv',['button_standalone_auto.py','--execute','--once']), mock.patch('cube_pick.hardware.Robot') as robot:
            with self.assertRaisesRegex(ValueError,'空载测试'):
                flow.main()
        robot.assert_not_called()

    def test_final_capture_cancel_or_out_of_workspace_never_executes_pick(self):
        s,cfg,scene=source_fixture()
        outside=copy.deepcopy(scene)
        outside['pixel'][1]+=10000
        for final,error in [(KeyboardInterrupt(),KeyboardInterrupt),(outside,ValueError)]:
            with self.subTest(final=type(final).__name__), mock.patch.object(flow,'load_source',return_value=s), mock.patch.object(flow,'read_json',return_value={'pump_key':digest(cfg['pump'])}), mock.patch.dict('os.environ',{'DISPLAY':':0'}), mock.patch('sys.argv',['button_standalone_auto.py','--execute','--once']), mock.patch('cube_pick.hardware.Robot'), mock.patch.object(flow,'startup'), mock.patch.object(flow,'capture_target',side_effect=[final]), mock.patch.object(flow,'countdown'), mock.patch.object(flow,'execute_steps') as execute:
                with self.assertRaises(error):
                    flow.main()
            execute.assert_not_called()

    def test_unknown_start_does_not_enable(self):
        s,cfg,scene = source_fixture()
        data=flow.taught_data(s,cfg)
        robot=mock.Mock()
        robot.snapshot.return_value=copy.deepcopy(data['place'])
        robot.snapshot.return_value['coords'][0]+=20
        robot.snapshot.return_value['angles'][0]+=30
        with mock.patch.object(flow,'lock_for_teaching') as lock:
            with self.assertRaisesRegex(ValueError,'当前不在记录位置'):
                flow.startup(robot,cfg,data)
        lock.assert_not_called()
        robot.move.assert_not_called()

    def test_startup_locks_then_waits_for_hands_before_motion(self):
        s,cfg,scene=source_fixture()
        data=flow.taught_data(s,cfg)
        robot=mock.Mock()
        robot.snapshot.return_value=data['place']
        events=[]
        with mock.patch('builtins.input',side_effect=AssertionError('不应询问确认')), mock.patch.object(flow,'countdown',side_effect=lambda seconds,message: events.append(('countdown',seconds))), mock.patch.object(flow,'lock_for_teaching',side_effect=lambda r: events.append(('lock',None))), mock.patch.object(flow,'execute_steps',side_effect=lambda *a: events.append(('move',None))):
            flow.startup(robot,cfg,data)
        self.assertEqual(events,[('countdown',3),('lock',None),('countdown',3),('move',None)])

    def test_cancel_hands_countdown_does_not_move(self):
        s,cfg,scene=source_fixture()
        data=flow.taught_data(s,cfg)
        robot=mock.Mock()
        robot.snapshot.return_value=data['place']
        with mock.patch.object(flow,'countdown',side_effect=[None,KeyboardInterrupt()]), mock.patch.object(flow,'lock_for_teaching') as lock, mock.patch.object(flow,'execute_steps') as move:
            with self.assertRaises(KeyboardInterrupt):
                flow.startup(robot,cfg,data)
        lock.assert_called_once()
        move.assert_not_called()

    def test_hover_records_motion_without_input(self):
        s,cfg,scene = source_fixture()
        robot=mock.Mock()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(flow,'RECEIPTS',Path(d)/'receipt.json'), mock.patch.object(flow,'load_source',return_value=s), mock.patch.dict('os.environ',{'DISPLAY':':0'}), mock.patch('sys.argv',['button_standalone_auto.py','--approach-only']), mock.patch('cube_pick.hardware.Robot',return_value=robot), mock.patch.object(flow,'startup'), mock.patch.object(flow,'capture_target',return_value=scene), mock.patch.object(flow,'countdown') as timer, mock.patch('builtins.input', side_effect=AssertionError('不应要求确认')), mock.patch.object(flow,'execute_steps') as execute:
            with mock.patch('cube_pick.button_calibration.load_model', side_effect=AssertionError('默认旧v2不得读取多点模型')), mock.patch('cube_pick.button_calibration.fit_samples', side_effect=AssertionError('默认旧v2不得拟合九点')):
                flow.main()
            np.testing.assert_allclose(execute.call_args.args[2][0]['coords'][:2], flow.candidate_xy(s, scene))
            self.assertTrue(flow.RECEIPTS.exists())
            record=flow.read_json(flow.RECEIPTS)[0]
            self.assertEqual(record['status'],'motion_completed_alignment_not_measured')
        self.assertEqual(timer.call_count, 1)
        self.assertFalse(execute.call_args.kwargs['use_pump'])

    def test_three_positions_saved_to_main_without_powering_on(self):
        s,cfg,scene = source_fixture()
        data=flow.taught_data(s,cfg)
        robot=mock.Mock()
        with mock.patch.object(flow,'load_source',return_value=s), mock.patch.dict('os.environ',{'DISPLAY':':0'}), mock.patch('sys.stdin.isatty',return_value=True), mock.patch('sys.argv',['button_teach_positions.py','--three-points']), mock.patch('builtins.input',side_effect=AssertionError('不得询问标签距离')), mock.patch('cube_pick.hardware.Robot',return_value=robot), mock.patch.object(flow,'release_for_teaching') as release, mock.patch.object(flow,'capture_observe',return_value=data['observe']), mock.patch.object(flow,'record_pose',side_effect=[data['contact_reference'],data['place']]), mock.patch.object(flow,'write_json'), mock.patch.object(flow,'save_source') as save:
            flow.teach()
        changes=save.call_args.args[0]
        self.assertEqual(changes['place_COORDS'],s['place_COORDS'])
        self.assertEqual(changes['observion_VISION'],scene)
        release.assert_called_once_with(robot.mc)
        robot.mc.focus_all_servos.assert_not_called()
        robot.move.assert_not_called()

    def test_four_positions_saved_together_and_cancel_does_not_save(self):
        s,cfg,scene = source_fixture()
        data=flow.taught_data(s,cfg)
        green=copy.deepcopy(data['place']); green['coords'][0]+=20
        robot=mock.Mock()
        for poses, should_save in [([data['contact_reference'],data['place'],green], True),
                                   ([data['contact_reference'],data['place'],KeyboardInterrupt()], False)]:
            with self.subTest(should_save=should_save), \
                 mock.patch.object(flow,'load_source',return_value=copy.deepcopy(s)), \
                 mock.patch.dict('os.environ',{'DISPLAY':':0'}), \
                 mock.patch('sys.stdin.isatty',return_value=True), \
                 mock.patch('sys.argv',['button_teach_positions.py','--four-points']), \
                 mock.patch('cube_pick.hardware.Robot',return_value=robot), \
                 mock.patch.object(flow,'release_for_teaching'), \
                 mock.patch.object(flow,'capture_observe',return_value=data['observe']), \
                 mock.patch.object(flow,'record_pose',side_effect=poses), \
                 mock.patch.object(flow,'write_json') as write, mock.patch.object(flow,'save_source') as save:
                if should_save:
                    flow.teach()
                    changes=save.call_args.args[0]
                    self.assertEqual(changes['green_place_COORDS'],green['coords'])
                    self.assertEqual(changes['green_place_FRAME_STATE'],green['frame_state'])
                    self.assertEqual(changes['place_COORDS'],data['place']['coords'])
                else:
                    with self.assertRaises(KeyboardInterrupt): flow.teach()
                    save.assert_not_called(); write.assert_not_called()
        robot.move.assert_not_called()
        robot.mc.focus_all_servos.assert_not_called()


if __name__ == '__main__':
    unittest.main()
