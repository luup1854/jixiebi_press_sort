"""手扶示教抖动容差；验证自动识别、实际运动的原阈值不被放宽。"""
import copy
import unittest
from unittest import mock
import numpy as np
from cube_pick.stability import StableWindow
from cube_pick.hardware import Robot
from cube_pick.capture import compare_scene
import pick_wizard as wizard
from test_planar_pick import fixture


class StabilityTests(unittest.TestCase):
    def test_small_hand_jitter_can_record_in_short_window(self):
        window = StableWindow(teaching=True)
        scene = None
        for t, x in zip([0, .16, .32, .48, .64], [0, 4, -2, 3, 1]):
            scene = window.add(np.zeros((9,2))+[x,0], t)
        self.assertIsNotNone(scene)
        np.testing.assert_allclose(scene, np.zeros((9,2))+[1,0])

    def test_automatic_identification_remains_strict(self):
        window = StableWindow()
        for i in range(20):
            self.assertIsNone(window.add(np.zeros((9,2))+[4*(i%2),0], i*.2))
        self.assertEqual(window.radius, 2)
        self.assertEqual(window.seconds, 2)

    def test_large_jitter_still_rejected(self):
        window = StableWindow(teaching=True)
        for i in range(20):
            self.assertIsNone(window.add(np.zeros((9,2))+[8*(i%2),0], i*.2))

    def test_continuous_drift_cannot_accumulate_as_stability(self):
        window = StableWindow(teaching=True)
        for i in range(40):
            self.assertIsNone(window.add(np.zeros((9,2))+[i*2,0], i*.1))

    def test_missing_detection_resets_history(self):
        window = StableWindow(teaching=True)
        for i in range(8):
            window.add(np.zeros((9,2)), i*.2)
        window.reset()
        self.assertIsNone(window.add(np.zeros((9,2)), 2))
        self.assertIsNone(window.add(np.full((9,2),np.nan), 2.2))

    def test_runtime_scene_check_keeps_three_pixel_limit(self):
        _, data, _, scene = fixture()
        changed = copy.deepcopy(scene)
        changed['markers'][0][0] += 5
        with self.assertRaisesRegex(ValueError,'3 像素'):
            compare_scene(scene,changed)
        compare_scene(scene,changed,pixel_tolerance=6)

    def robot(self, moving=0, drift=False):
        robot = Robot.__new__(Robot)
        robot.mc = mock.Mock()
        robot.mc.is_moving.return_value = moving
        values = [i*2 if drift else 2*(i%2) for i in range(15)]
        robot.mc.get_angles.side_effect = [[x,0,0,0,0,0] for x in values]
        robot.mc.get_coords.side_effect = [[60+x,100,200,180,0,0] for x in values]
        return robot

    def test_pose_jitter_allowed_only_when_teaching(self):
        with mock.patch('cube_pick.hardware.time.sleep'), mock.patch('cube_pick.hardware.read_frame_state',return_value={'reference_frame':0}):
            self.assertIn('coords',self.robot().snapshot(teaching=True))
            with self.assertRaises(RuntimeError):
                self.robot().snapshot()

    def test_pose_drift_and_reported_motion_rejected(self):
        with mock.patch('cube_pick.hardware.time.sleep'):
            with self.assertRaises(RuntimeError):
                self.robot(drift=True).snapshot(teaching=True)
            with self.assertRaises(RuntimeError):
                self.robot(moving=1).snapshot(teaching=True)

    def test_missing_motion_feedback_allowed_only_in_teaching(self):
        with mock.patch('cube_pick.hardware.time.sleep'), mock.patch('cube_pick.hardware.read_frame_state',return_value={'reference_frame':0}):
            self.assertIn('coords',self.robot(moving=-1).snapshot(teaching=True))
            with self.assertRaises(RuntimeError):
                self.robot(moving=-1).snapshot()

    def test_observation_records_enter_frame_without_recapture(self):
        cfg,data,_,scene = fixture()
        robot=mock.Mock()
        robot.snapshot_teaching_once.return_value=data['observe']['pose']
        def enter_preview(config, teaching, on_record):
            self.assertTrue(teaching)
            return on_record(scene)
        with mock.patch.object(wizard,'preview',side_effect=enter_preview):
            result=wizard.capture_observe(robot,cfg)
        self.assertIs(result['scene'],scene)
        robot.snapshot_teaching_once.assert_called_once_with()
        robot.snapshot.assert_not_called()

    def test_observation_pose_reads_once_without_stability_wait(self):
        robot=self.robot(moving=1,drift=True)
        with mock.patch('cube_pick.hardware.time.sleep') as sleep, mock.patch('cube_pick.hardware.read_frame_state',return_value={'reference_frame':0}):
            self.assertIn('coords',robot.snapshot_teaching_once())
        robot.mc.get_angles.assert_called_once_with()
        robot.mc.get_coords.assert_called_once_with()
        robot.mc.is_moving.assert_not_called()
        sleep.assert_not_called()
        robot.mc.send_angles.assert_not_called()
        robot.mc.send_coords.assert_not_called()

    def test_observation_invalid_pose_is_not_saved(self):
        robot=self.robot()
        robot.mc.get_angles.side_effect=[None]
        with self.assertRaisesRegex(RuntimeError,'反馈无效'):
            robot.snapshot_teaching_once()


if __name__ == '__main__':
    unittest.main()
