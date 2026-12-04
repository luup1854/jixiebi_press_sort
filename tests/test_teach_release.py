import unittest
from unittest import mock
from teach_release import release_for_teaching
from teach_lock import lock_for_teaching


class ReleaseTests(unittest.TestCase):
    def test_release_once_without_position_commands(self):
        mc = mock.Mock()
        mc.is_moving.return_value = 0
        mc.is_all_servo_enable.return_value = 0
        with mock.patch('teach_release.time.sleep'):
            release_for_teaching(mc)
        mc.stop.assert_called_once()
        mc.release_all_servos.assert_called_once_with()
        mc.send_angles.assert_not_called()
        mc.send_coords.assert_not_called()
        mc.focus_all_servos.assert_not_called()

    def test_unconfirmed_stop_does_not_release(self):
        mc = mock.Mock()
        mc.is_moving.return_value = -1
        with mock.patch('teach_release.time.monotonic', side_effect=[0, 1, 4]), mock.patch('teach_release.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, '未发送释放'):
                release_for_teaching(mc)
        mc.release_all_servos.assert_not_called()

    def test_main_releases_without_input(self):
        import teach_release
        with mock.patch('sys.argv', ['teach_release.py']), mock.patch('builtins.input') as inp, mock.patch('cube_pick.hardware.Robot') as robot, mock.patch('teach_release.release_for_teaching') as release:
            teach_release.main()
        inp.assert_not_called()
        release.assert_called_once_with(robot.return_value.mc)
        robot.return_value.close.assert_called_once()

    def test_lock_does_not_send_old_position(self):
        robot = mock.Mock()
        robot.snapshot.return_value = {'angles': [0]*6, 'coords': [0]*6}
        robot.mc.is_all_servo_enable.return_value = 1
        lock_for_teaching(robot)
        robot.mc.focus_all_servos.assert_called_once_with()
        robot.mc.send_angles.assert_not_called()
        robot.mc.send_coords.assert_not_called()
        robot.mc.release_all_servos.assert_not_called()

    def test_failed_lock_does_not_release(self):
        robot = mock.Mock()
        robot.mc.is_all_servo_enable.return_value = -1
        with mock.patch('teach_lock.time.monotonic', side_effect=[0, 1, 6]), mock.patch('teach_lock.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, '未确认全部'):
                lock_for_teaching(robot)
        robot.mc.release_all_servos.assert_not_called()

    def test_pose_shift_rejects_lock_verification(self):
        robot = mock.Mock()
        robot.mc.is_all_servo_enable.return_value = 1
        robot.snapshot.side_effect = [
            {'angles': [0]*6, 'coords': [0]*6},
            {'angles': [0]*6, 'coords': [10, 0, 0, 0, 0, 0]}]
        with self.assertRaisesRegex(RuntimeError, '姿态发生变化'):
            lock_for_teaching(robot)
        robot.mc.release_all_servos.assert_not_called()


if __name__ == '__main__':
    unittest.main()
