"""多点定位、配准及执行反馈回归；不连接任何设备。"""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from cube_pick import button_calibration as calibration
from cube_pick.button_workflow import candidate_xy
from cube_pick import button_workflow as flow
from cube_pick.planar import project, check_teach_pose
from cube_pick.settings import write_json, read_json
from cube_pick.hardware import Robot, coordinate_arrival
from test_button_workflow import source_fixture
from test_planar_pick import fixture


def samples_fixture():
    source, cfg, _ = source_fixture()
    _, old, _, _ = fixture()
    samples = {'source_key': calibration.source_key(source), 'points': old['points'],
               'observe_pose': old['observe']['pose'], 'contact_reference': old['points']['0']['pose']}
    return source, cfg, samples


class CalibrationTests(unittest.TestCase):
    def test_contact_saves_reported_622_degree_difference_without_moving(self):
        import calibrate_xy as cli
        s,cfg,scene=source_fixture()
        s['approach_COORDS'][3:]=[179.32,.48,49.74]
        data=flow.taught_data(s,cfg)
        samples={'source_key':calibration.source_key(s), 'points':{'p1':{'scene':scene,'role':'train'}},
                 'observe_pose':data['observe']['pose'],'contact_reference':data['contact_reference']}
        pose=copy.deepcopy(data['contact_reference'])
        pose['coords']=[112.8,237.1,91.9,178.09,-1.85,43.52]
        robot=mock.Mock(); robot.snapshot_teaching_once.return_value=pose
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'samples.json'; write_json(path,samples)
            with mock.patch.object(cli,'SAMPLES',path), mock.patch.object(cli,'load_source',return_value=s), \
                 mock.patch('cube_pick.hardware.Robot',return_value=robot), \
                 mock.patch('sys.argv',['calibrate_xy.py','contact','p1']):
                cli.main()
            saved=read_json(path)['points']['p1']
            self.assertEqual(saved['pose'],pose)
            self.assertAlmostEqual(saved['contact_attitude_error_deg'],6.22)
            self.assertEqual(len(list(Path(d).glob('*.bak'))),1)
        self.assertEqual([c[0] for c in robot.method_calls],['snapshot_teaching_once','close'])

    def test_fit_does_not_reject_saved_handheld_attitude_difference(self):
        s,cfg,samples=samples_fixture()
        samples['contact_reference']=copy.deepcopy(samples['contact_reference'])
        for p in samples['points'].values():
            p['pose']['coords'][5]+=8.24
        model=calibration.fit_samples(samples,s,cfg)
        self.assertLess(model['max_error_mm'],.001)
        self.assertAlmostEqual(model['contact_attitude_errors_deg']['8'],8.24)

    def test_relaxed_attitude_still_checks_coordinates_and_frame(self):
        _,_,samples=samples_fixture()
        ref=samples['contact_reference']
        bad=copy.deepcopy(ref); bad['coords'][3]=float('nan')
        with self.assertRaises(ValueError): check_teach_pose(ref,bad,max_angle_deg=None)
        bad=copy.deepcopy(ref); bad['frame_state']['reference_frame']=1
        with self.assertRaises(ValueError): check_teach_pose(ref,bad,max_angle_deg=None)
        bad=copy.deepcopy(ref); bad['coords'][5]+=6.22
        with self.assertRaisesRegex(ValueError,'姿态最大差'): check_teach_pose(ref,bad)

    def test_return_only_does_not_load_stale_image_model(self):
        s,_,_=source_fixture()
        with mock.patch('sys.argv',['button_standalone_auto.py','--return-only']), \
             mock.patch.object(flow,'load_source',return_value=s), \
             mock.patch.object(flow,'startup') as startup, \
             mock.patch('cube_pick.hardware.Robot'), \
             mock.patch.object(calibration,'load_model',side_effect=ValueError('旧模型')) as load:
            flow.main()
        load.assert_not_called()
        self.assertTrue(startup.call_args.kwargs['return_only'])

    def test_registration_handles_rotation_scale_and_perspective_not_just_midpoint(self):
        s, cfg, samples = samples_fixture()
        model = calibration.fit_samples(samples, s, cfg, registration_method='projective')
        scene = copy.deepcopy(samples['points']['7']['scene'])
        expected = samples['points']['7']['pose']['coords'][:2]
        transform = [[.95,-.15,25],[.1,1.05,-12],[.0001,-.0002,1]]
        scene['pixel'] = project(transform, scene['pixel'])
        scene['markers'] = [project(transform, p) for p in scene['markers']]
        result, diagnostic = calibration.predict(model, scene)
        np.testing.assert_allclose(result, expected, atol=.001)
        self.assertTrue(diagnostic['inside_calibration'])
        self.assertLess(diagnostic['registration_error_px'], .001)
        s['_xy_model'] = model
        np.testing.assert_allclose(candidate_xy(s, scene), expected, atol=.001)

    def test_fit_registers_training_images_from_different_returns(self):
        s, cfg, samples = samples_fixture()
        for i, p in enumerate(samples['points'].values()):
            h = [[1,.005*i,2*i],[-.003*i,1,-i],[0,0,1]]
            p['scene']['pixel'] = project(h, p['scene']['pixel'])
            p['scene']['markers'] = [project(h,q) for q in p['scene']['markers']]
        model = calibration.fit_samples(samples,s,cfg,registration_method='affine')
        self.assertLess(model['max_error_mm'], .001)

    def test_similarity_model_uses_same_registration_at_runtime(self):
        s,cfg,samples=samples_fixture()
        for i,p in enumerate(samples['points'].values()):
            h=[[1,-.01*i,2*i],[.01*i,1,-i],[0,0,1]]
            p['scene']['pixel']=project(h,p['scene']['pixel'])
            p['scene']['markers']=[project(h,q) for q in p['scene']['markers']]
        model=calibration.fit_samples(samples,s,cfg)
        self.assertEqual(model['format_version'],2)
        self.assertEqual(model['registration_method'],'similarity')
        self.assertEqual(model['mapping_method'],'affine')
        for p in samples['points'].values():
            xy,_=calibration.predict(model,p['scene'])
            np.testing.assert_allclose(xy,p['pose']['coords'][:2],atol=.001)

    def test_validation_coordinates_and_insertion_order_do_not_choose_model(self):
        s,cfg,samples=samples_fixture()
        original=calibration.fit_samples(samples,s,cfg)
        changed=copy.deepcopy(samples)
        changed['points']={**{n:p for n,p in changed['points'].items() if p['role']=='validation'},
                           **{n:p for n,p in changed['points'].items() if p['role']=='train'}}
        changed['points']['8']['pose']['coords'][0]+=30
        changed['points']['8']['scene']['markers'][0][0]+=1
        candidate=calibration.fit_samples(changed,s,cfg,diagnostics_only=True)
        self.assertEqual(original['mapping_method'],candidate['mapping_method'])
        self.assertEqual(original['reference_scene'],candidate['reference_scene'])
        self.assertEqual(original['training_cross_validation'],candidate['training_cross_validation'])
        np.testing.assert_allclose(original['matrix'],candidate['matrix'],atol=1e-10)
        self.assertTrue(candidate['quality_issues'])

    def test_legacy_v1_keeps_projective_registration(self):
        s,cfg,samples=samples_fixture()
        model=calibration.fit_samples(samples,s,cfg,registration_method='projective')
        model['format_version']=1
        model.pop('registration_method')
        scene=copy.deepcopy(samples['points']['7']['scene'])
        expected=samples['points']['7']['pose']['coords'][:2]
        h=[[1,.1,20],[.03,.9,5],[.0001,.0002,1]]
        scene['pixel']=project(h,scene['pixel'])
        scene['markers']=[project(h,q) for q in scene['markers']]
        np.testing.assert_allclose(calibration.predict(model,scene)[0],expected,atol=.001)

    def test_compare_is_offline_and_keeps_samples_and_active_model(self):
        import calibrate_xy as cli
        s,cfg,samples=samples_fixture()
        with tempfile.TemporaryDirectory() as directory:
            sp=Path(directory)/'samples.json'; mp=Path(directory)/'model.json'
            write_json(sp,samples); write_json(mp,{'keep':True})
            before_sp=sp.read_bytes(); before_mp=mp.read_bytes()
            with mock.patch.object(cli,'SAMPLES',sp), mock.patch.object(cli,'MODEL',mp), \
                 mock.patch.object(cli,'load_source',return_value=s), \
                 mock.patch('cube_pick.hardware.Robot') as robot, \
                 mock.patch.object(cli.cv2,'VideoCapture') as camera, \
                 mock.patch('sys.argv',['calibrate_xy.py','compare']):
                cli.main()
                robot.assert_not_called(); camera.assert_not_called()
            report=read_json(Path(directory)/'button_xy_method_comparison.json')
            self.assertEqual(len(report['candidates']),8)
            self.assertEqual(sp.read_bytes(),before_sp); self.assertEqual(mp.read_bytes(),before_mp)

    def test_successful_fit_saves_matching_runtime_model(self):
        import calibrate_xy as cli
        s,cfg,samples=samples_fixture()
        with tempfile.TemporaryDirectory() as directory:
            sp=Path(directory)/'samples.json'; mp=Path(directory)/'model.json'
            write_json(sp,samples)
            with mock.patch.object(cli,'SAMPLES',sp), mock.patch.object(cli,'MODEL',mp), \
                 mock.patch.object(cli,'load_source',return_value=s), \
                 mock.patch('cube_pick.hardware.Robot') as robot, \
                 mock.patch('sys.argv',['calibrate_xy.py','fit']):
                cli.main(); robot.assert_not_called()
            model=calibration.load_model(s,mp,sp)
            self.assertEqual(model['format_version'],2)
            self.assertFalse(model['quality_issues'])
            p=samples['points']['8']
            np.testing.assert_allclose(calibration.predict(model,p['scene'])[0],p['pose']['coords'][:2],atol=.001)

    def test_invalid_new_model_metadata_and_failed_candidate_cannot_load(self):
        s,cfg,samples=samples_fixture()
        model=calibration.fit_samples(samples,s,cfg)
        with tempfile.TemporaryDirectory() as directory:
            sp=Path(directory)/'samples.json'; mp=Path(directory)/'model.json'
            write_json(sp,samples)
            for change in ({'registration_method':'unknown'},{'mapping_method':'unknown'},
                           {'quality_issues':['未通过']}):
                candidate=dict(model,**change); write_json(mp,candidate)
                with self.assertRaises(ValueError): calibration.load_model(s,mp,sp)

    def test_holdout_error_prevents_saving_false_precision(self):
        s, cfg, samples = samples_fixture()
        samples['points']['8']['pose']['coords'][0] += 12
        with self.assertRaisesRegex(ValueError, '误差'):
            calibration.fit_samples(samples,s,cfg)

    def test_failed_fit_reports_all_points_without_overwriting_model_or_samples(self):
        import calibrate_xy as cli
        s,cfg,samples=samples_fixture()
        samples['points']['8']['pose']['coords'][0]+=14
        samples['points']['8']['pose']['coords'][2]+=4
        with tempfile.TemporaryDirectory() as directory:
            sp=Path(directory)/'samples.json'; mp=Path(directory)/'model.json'
            write_json(sp,samples); write_json(mp,{'previous_model':True})
            before_sp=sp.read_bytes(); before_mp=mp.read_bytes()
            for command in ('diagnose','fit'):
                with mock.patch.object(cli,'SAMPLES',sp), mock.patch.object(cli,'MODEL',mp), \
                     mock.patch.object(cli,'load_source',return_value=s), \
                     mock.patch('cube_pick.hardware.Robot') as robot, \
                     mock.patch('sys.argv',['calibrate_xy.py',command]):
                    if command=='fit':
                        with self.assertRaisesRegex(ValueError,'未启用或覆盖模型'): cli.main()
                    else:
                        cli.main()
                    robot.assert_not_called()
                report=read_json(Path(directory)/'button_xy_fit_report.json')
                self.assertEqual(len(report['points']),9)
                self.assertEqual(len(report['quality_issues']),2)
                self.assertEqual(sp.read_bytes(),before_sp)
                self.assertEqual(mp.read_bytes(),before_mp)

    def test_one_point_is_insufficient_and_incomplete_pair_rejected(self):
        s,cfg,samples = samples_fixture()
        samples['points'] = {'p1':samples['points']['0']}
        with self.assertRaisesRegex(ValueError,'至少 6'):
            calibration.fit_samples(samples,s,cfg)
        del samples['points']['p1']['pose']
        with self.assertRaisesRegex(ValueError,'配对'):
            calibration.fit_samples(samples,s,cfg)

    def test_model_invalidated_by_reteach_or_changed_samples(self):
        s,cfg,samples = samples_fixture()
        model = calibration.fit_samples(samples,s,cfg)
        with tempfile.TemporaryDirectory() as d:
            mp,sp = Path(d)/'model.json',Path(d)/'samples.json'
            write_json(mp,model); write_json(sp,samples)
            self.assertIsNotNone(calibration.load_model(s,mp,sp))
            changed=copy.deepcopy(s); changed['observion_ANGLES'][0]+=1
            with self.assertRaisesRegex(ValueError,'不匹配'):
                calibration.load_model(changed,mp,sp)
            samples['points']['0']['pose']['coords'][0]+=1
            write_json(sp,samples)
            with self.assertRaisesRegex(ValueError,'采样已变化'):
                calibration.load_model(s,mp,sp)

    def test_extrapolation_is_reported_without_new_motion_gate(self):
        s,cfg,samples = samples_fixture()
        model = calibration.fit_samples(samples,s,cfg)
        scene=copy.deepcopy(samples['points']['0']['scene']); scene['pixel']=[10,10]
        xy, diagnostic=calibration.predict(model,scene)
        self.assertFalse(diagnostic['inside_calibration'])
        np.testing.assert_allclose(xy,[14,-15],atol=.001)


class ExecuteFeedbackTests(unittest.TestCase):
    def test_latest_1122mm_feedback_passes_only_explicit_execute_mode(self):
        s,cfg,_=source_fixture()
        target=[32.653355870131605,240.017559242179,122,-175.83,1.01,44.05]
        actual=[37.5,235.2,113.1,-179.16,2.91,43.85]
        arrival={'kind':'clearance','surface_z':92}
        self.assertFalse(coordinate_arrival(actual,target,arrival))
        cfg['robot']['cartesian_wait_stopped']=True
        robot=Robot.__new__(Robot); robot.cfg=cfg; robot.mc=mock.Mock(); robot.ui_wait=mock.Mock()
        robot.mc.get_coords.return_value=actual
        # Still moving / invalid status must not count towards completion.
        robot.mc.is_moving.side_effect=[1,-1,False,0,0,0]
        robot.move(target,arrival)
        self.assertEqual(robot.mc.get_coords.call_count,6)
        robot.mc.send_coords.assert_called_once()

    def test_invalid_coords_not_accepted_in_stopped_mode(self):
        for bad in (None,[],[0]*5,[float('nan')]*6):
            self.assertFalse(coordinate_arrival(bad,[0]*6,{'kind':'stopped'}))


if __name__=='__main__':
    unittest.main()
