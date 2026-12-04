"""完全离线：几何、路径、授权与故障拦截。禁止真实硬件连接。"""
import contextlib
import copy
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
import pick_cube as cli
from cube_pick.settings import load_config, digest, vision_key, write_json, read_json
from cube_pick.planar import fit, target_xy
from cube_pick.planner import build
from cube_pick.capture import compare_scene
from cube_pick.vision import detect_red
from cube_pick.hardware import validate_pump


def fixture():
    cfg = copy.deepcopy(load_config())
    cfg['site'] = {'mounting': 'wrist_fixed_observe', 'block_height_mm': 20,
                   'safe_z_mm': 200, 'workspace_min_mm': [-50, -50, 30],
                   'workspace_max_mm': [260, 260, 260], 'tool_and_paths_checked': True}
    cfg['pump']['wiring_verified'] = True
    frame = {'reference_frame': 0, 'end_type': 0, 'tool_reference': [0]*6, 'world_reference': [0]*6}
    def pose(x, y, z):
        return {'coords': [x, y, z, 180, 0, 0], 'angles': [0]*6, 'frame_state': copy.deepcopy(frame)}
    scene = {'pixel': [220, 180], 'markers': [[100,100],[120,100],[120,120],[100,120],
                                              [400,300],[420,300],[420,320],[400,320]], 'frame_shape': [480,640], 'frames': 15}
    data = {'vision_key': vision_key(cfg), 'site_key': cli.site_key(cfg),
            'observe': {'pose': pose(110,100,180), 'scene': copy.deepcopy(scene)},
            'place': pose(180, 170, 60), 'points': {}}
    samples = [(100,100),(400,100),(400,300),(100,300),(250,100),(250,300),
               (180,150),(300,200),(220,240)]
    for i, (u,v) in enumerate(samples):
        s = copy.deepcopy(scene)
        s['pixel'] = [u,v]
        data['points'][str(i)] = {'scene': s, 'pose': pose(.4*u+10, .5*v-20, 50),
                                  'role': 'train' if i < 6 else 'validation'}
    model = fit(data,cfg)
    return cfg,data,model,scene


class Geometry(unittest.TestCase):
    def test_mapping_and_independent_validation(self):
        cfg,d,m,s = fixture()
        np.testing.assert_allclose(target_xy(m,s), [98,70], atol=1e-4)
        self.assertLess(m['max_error_mm'], .001)

    def test_bad_holdout_rejected(self):
        c,d,m,s=fixture()
        d['points']['8']['pose']['coords'][0] += 10
        with self.assertRaisesRegex(ValueError,'误差'):
            fit(d,c)

    def test_no_extrapolation(self):
        c,d,m,s=fixture()
        s['pixel']=[10,10]
        with self.assertRaisesRegex(ValueError,'外推'):
            target_xy(m,s)

    def test_changed_marker_rejected(self):
        c,d,m,s=fixture()
        s['markers'][0][0]+=10
        with self.assertRaisesRegex(ValueError,'标签画面变化'):
            compare_scene(d['observe']['scene'],s)

    def test_multiple_red_objects_rejected(self):
        img=np.zeros((100,100,3),np.uint8)
        img[10:35,10:35]=[0,0,255]
        img[60:85,60:85]=[0,0,255]
        self.assertIsNone(detect_red(img,single=True)[0])

    def test_route_raises_before_pump_and_retracts_before_return(self):
        c,d,m,s=fixture()
        r=build(c,d,m,target_xy(m,s))
        self.assertTrue(all(x['action']=='move' for x in r['hover']))
        p=r['pick']; on=next(i for i,x in enumerate(p) if x['action']=='pump_on')
        off=next(i for i,x in enumerate(p) if x['action']=='release')
        self.assertEqual(p[on-1]['coords'][2],50)
        self.assertEqual(p[on+1]['coords'][2],200)
        self.assertEqual(p[off-1]['coords'][2],60)
        self.assertEqual(p[off+1]['coords'][2],200)
        self.assertEqual(p[-1]['coords'],d['observe']['pose']['coords'])

    def test_limits_and_height_are_enforced(self):
        c,d,m,s=fixture()
        c['site']['workspace_max_mm'][0]=120
        with self.assertRaisesRegex(ValueError,'超出'):
            build(c,d,m,[98,70])
        c,d,m,s=fixture();c['site']['safe_z_mm']=70
        with self.assertRaisesRegex(ValueError,'安全高度'):
            build(c,d,m,[98,70])

    def test_unverified_wiring_rejected(self):
        c,d,m,s=fixture();c['pump']['wiring_verified']=False
        with self.assertRaises(ValueError): validate_pump(c)


class Execution(unittest.TestCase):

    def test_contact_replace_checks_pose_and_preserves_backup(self):
        cfg, data, model, scene = fixture()
        data['points']['0']['captured_at'] = time.time()
        before = copy.deepcopy(data)
        robot = mock.Mock()
        pose = copy.deepcopy(data['points']['0']['pose'])
        pose['coords'][0] += 1
        robot.snapshot.return_value = pose
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'teach.json'
            write_json(path, data)
            with mock.patch.object(cli, 'DATA', path), mock.patch.object(cli, 'load_config', return_value=cfg), mock.patch.object(cli, 'connect') as conn, mock.patch('sys.argv', ['pick_cube.py', 'record-contact', '0', '--replace']):
                conn.return_value.__enter__.return_value = robot
                cli.main()
                self.assertEqual(read_json(path)['points']['0']['pose'], pose)
                backup = list(Path(folder).glob('teach_before_contact_*.json'))
                self.assertEqual(read_json(backup[0]), before)
                pose['coords'][5] += 7
                with self.assertRaisesRegex(ValueError, '姿态最大差'):
                    cli.main()
                self.assertEqual(read_json(path)['points']['0']['pose']['coords'][5], 0)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for name in ('DATA','MODEL','PLAN','HOVER','PUMP_TEST'):
            patch=mock.patch.object(cli,name,Path(self.temp.name)/(name+'.json'))
            patch.start();self.addCleanup(patch.stop)
        self.cfg,self.data,self.model,self.scene=fixture()
        self.plan={'created_at':time.time(),'scene':self.scene,
                   'route':build(self.cfg,self.data,self.model,target_xy(self.model,self.scene))}
        for path,value in ((cli.DATA,self.data),(cli.MODEL,self.model),(cli.PLAN,self.plan),
                           (cli.HOVER,{'plan_hash':digest(self.plan)}),
                           (cli.PUMP_TEST,{'pump_key':digest(self.cfg['pump'])})):
            write_json(path,value)
        self.robot=mock.Mock()
        @contextlib.contextmanager
        def connect(_): yield self.robot
        self.connect_patch=mock.patch.object(cli,'connect',side_effect=connect)
        self.connect_mock=self.connect_patch.start();self.addCleanup(self.connect_patch.stop)
        patch=mock.patch.object(cli,'capture_at_observe',return_value=self.scene)
        patch.start();self.addCleanup(patch.stop)
        patch=mock.patch.object(cli,'require_phrase')
        patch.start();self.addCleanup(patch.stop)
        self.pump_patch=mock.patch('cube_pick.hardware.Pump')
        self.pump=self.pump_patch.start();self.addCleanup(self.pump_patch.stop)

    def test_hash_rejects_before_hardware(self):
        with self.assertRaisesRegex(ValueError,'哈希'):
            cli.execute(self.cfg,'hover','bad')
        self.connect_mock.assert_not_called();self.pump.assert_not_called()

    def test_tampered_route_rejected_even_with_new_hash(self):
        self.plan['route']['pick'][0]['coords'][0]=999
        write_json(cli.PLAN,self.plan)
        with self.assertRaisesRegex(ValueError,'路径/配置'):
            cli.execute(self.cfg,'hover',digest(self.plan))
        self.connect_mock.assert_not_called()

    def test_hover_never_initializes_pump(self):
        cli.execute(self.cfg,'hover',digest(self.plan))
        self.pump.assert_not_called()
        self.assertEqual(self.robot.move.call_count,len(self.plan['route']['hover']))

    def test_move_failure_before_contact_never_sucks(self):
        self.robot.move.side_effect=RuntimeError('未到位')
        with self.assertRaises(RuntimeError): cli.execute(self.cfg,'pick',digest(self.plan))
        self.pump.return_value.on.assert_not_called()
        self.robot.stop.assert_called_once()

    def test_lift_failure_does_not_drop_object(self):
        self.robot.move.side_effect=[None,None,None,None,RuntimeError('提起失败')]
        with self.assertRaises(RuntimeError): cli.execute(self.cfg,'pick',digest(self.plan))
        self.pump.return_value.on.assert_called_once()
        self.pump.return_value.release.assert_not_called()
        self.robot.stop.assert_called_once()

    def test_moved_target_rejected_before_any_output(self):
        moved=copy.deepcopy(self.scene);moved['pixel'][0]+=15
        with mock.patch.object(cli,'capture_at_observe',return_value=moved):
            with self.assertRaisesRegex(ValueError,'已移动'):
                cli.execute(self.cfg,'pick',digest(self.plan))
        self.robot.move.assert_not_called();self.pump.assert_not_called()

    def test_pick_requires_hover_receipt(self):
        write_json(cli.HOVER,{'plan_hash':'old'})
        with self.assertRaisesRegex(ValueError,'上方测试'):
            cli.execute(self.cfg,'pick',digest(self.plan))
        self.connect_mock.assert_not_called()

    def test_unready_robot_rejected_before_gpio_or_motion(self):
        self.robot.require_ready.side_effect=ValueError('舵机反馈未就绪')
        with self.assertRaisesRegex(ValueError,'未就绪'):
            cli.execute(self.cfg,'pick',digest(self.plan))
        self.robot.move.assert_not_called();self.pump.assert_not_called()

    def test_sdk_rejects_later_waypoint_before_first_movement(self):
        self.robot.validate_route.side_effect=ValueError('SDK 坐标范围不支持')
        with self.assertRaisesRegex(ValueError,'SDK'):
            cli.execute(self.cfg,'pick',digest(self.plan))
        self.robot.move.assert_not_called();self.pump.assert_not_called()

    def test_successful_single_cycle(self):
        cli.execute(self.cfg,'pick',digest(self.plan))
        self.pump.return_value.on.assert_called_once()
        self.pump.return_value.release.assert_called_once()
        self.assertEqual(self.robot.move.call_args.args[0],self.data['observe']['pose']['coords'])


if __name__=='__main__': unittest.main()
