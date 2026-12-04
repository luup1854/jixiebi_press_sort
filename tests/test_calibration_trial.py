"""候选多点模型只到上方试走；全部设备为mock。"""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from cube_pick import button_workflow as flow
from cube_pick import button_calibration as calibration
from cube_pick.settings import read_json, write_json
from test_button_calibration import samples_fixture


class CalibrationTrialTests(unittest.TestCase):
    def test_trial_requires_hover_and_cannot_be_combined_with_pump_or_return(self):
        for extra in ([], ['--execute'], ['--return-only'], ['--approach-only','--once']):
            with mock.patch('sys.argv',['button_standalone_auto.py','--trial-calibration']+extra), \
                 mock.patch('cube_pick.hardware.Robot') as robot, \
                 mock.patch.object(flow,'load_source') as source:
                with self.assertRaises(SystemExit): flow.main()
                robot.assert_not_called(); source.assert_not_called()

    def test_failed_quality_model_moves_only_above_current_target_and_returns(self):
        source,cfg,samples=samples_fixture()
        # 验证误差故意失败；不能以此拒绝显式上方试走，也不能启用正式模型。
        samples['points']['8']['pose']['coords'][0]+=20
        original=copy.deepcopy(samples)
        first=copy.deepcopy(samples['points']['6']['scene'])
        latest=copy.deepcopy(samples['points']['7']['scene'])
        expected=calibration.fit_samples(samples,source,cfg,diagnostics_only=True)
        self.assertTrue(expected['quality_issues'])
        robot=mock.Mock(); live=mock.Mock()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); sp=root/'samples.json'; normal=root/'normal_receipts.json'; trial=root/'trial_receipts.json'
            write_json(sp,samples); write_json(normal,[{'existing':True}]); before=sp.read_bytes()
            with mock.patch.object(calibration,'SAMPLES',sp), \
                 mock.patch.object(calibration,'load_model',side_effect=AssertionError('不得加载正式或旧模型')), \
                 mock.patch.object(flow,'TRIAL_RECEIPTS',trial), mock.patch.object(flow,'RECEIPTS',normal), \
                 mock.patch.object(flow,'load_source',return_value=copy.deepcopy(source)), \
                 mock.patch('cube_pick.hardware.Robot',return_value=robot), \
                 mock.patch('cube_pick.hardware.Pump') as pump, \
                 mock.patch.object(flow,'LivePreview',return_value=live), \
                 mock.patch.object(flow,'startup'), mock.patch.object(flow,'countdown'), \
                 mock.patch.object(flow,'capture_target',side_effect=[first,latest]) as capture, \
                 mock.patch.dict('os.environ',{'DISPLAY':':0'}), \
                 mock.patch('sys.argv',['button_standalone_auto.py','--approach-only','--trial-calibration']):
                flow.main()
                pump.assert_not_called()
            robot.move.assert_called_once()
            coords=robot.move.call_args.args[0]
            np.testing.assert_allclose(coords[:2],calibration.predict(expected,latest)[0])
            self.assertGreaterEqual(coords[2],source['approach_COORDS'][2]+30)
            robot.wait.assert_called_once_with(2.0)
            robot.go_observe.assert_called_once()
            robot.go_taught_pose.assert_not_called()
            robot.close.assert_called_once(); live.close.assert_called_once(); live.idle.assert_called_once()
            self.assertEqual(capture.call_count,2)
            self.assertEqual(sp.read_bytes(),before)
            self.assertEqual(read_json(normal),[{'existing':True}])
            self.assertTrue(read_json(trial)[0]['trial_calibration'])
            self.assertFalse((root/'button_xy_model.json').exists())
        self.assertEqual(samples,original)

    def test_incomplete_sample_fails_before_any_device_connection(self):
        source,cfg,samples=samples_fixture()
        del samples['points']['8']['pose']
        with mock.patch.object(flow,'load_source',return_value=source), \
             mock.patch.object(flow,'read_json',return_value=samples), \
             mock.patch('cube_pick.hardware.Robot') as robot, \
             mock.patch.object(flow,'LivePreview') as camera, \
             mock.patch('sys.argv',['button_standalone_auto.py','--approach-only','--trial-calibration']):
            with self.assertRaisesRegex(ValueError,'配对'): flow.main()
            robot.assert_not_called(); camera.assert_not_called()


if __name__ == '__main__':
    unittest.main()
