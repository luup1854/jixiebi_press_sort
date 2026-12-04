"""取色前松电/预览/Enter锁定的离线流程测试；不访问设备。"""
import io
import unittest
from contextlib import ExitStack, redirect_stdout
from unittest import mock
import numpy as np
import hsv_picker as picker


class HSVSetupTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.dict('os.environ',{'DISPLAY':':0'}))
        self.stack.enter_context(mock.patch('sys.argv',['hsv_picker.py']))
        self.cap=mock.Mock(); self.cap.read.return_value=(True,np.zeros((60,80,3),dtype=np.uint8))
        self.camera=self.stack.enter_context(mock.patch.object(picker,'open_camera',return_value=self.cap))
        self.robot=mock.Mock()
        self.connect=self.stack.enter_context(mock.patch('cube_pick.hardware.Robot',return_value=self.robot))
        self.release=self.stack.enter_context(mock.patch('teach_release.release_for_teaching'))
        self.lock=self.stack.enter_context(mock.patch('teach_lock.lock_for_teaching'))
        self.key=self.stack.enter_context(mock.patch.object(picker.cv2,'waitKey',return_value=-1))
        self.stack.enter_context(mock.patch('sys.stdin.isatty',return_value=False))
        self.stack.enter_context(mock.patch.object(picker.cv2,'getWindowProperty',return_value=1))
        for name in ('namedWindow','destroyAllWindows','imshow','putText','createTrackbar','setTrackbarMax','setMouseCallback'):
            self.stack.enter_context(mock.patch.object(picker.cv2,name))

    def test_main_releases_then_enter_locks_then_colors_on_same_camera(self):
        events=[]
        self.release.side_effect=lambda mc:events.append('release')
        self.lock.side_effect=lambda r:events.append('lock')
        self.key.side_effect=[-1,13]
        with mock.patch.object(picker,'pick_colors',side_effect=lambda cap:events.append('colors')) as colors:
            picker.main()
        self.assertEqual(events,['release','lock','colors'])
        colors.assert_called_once_with(self.cap)
        self.camera.assert_called_once(); self.cap.release.assert_called_once()
        self.robot.close.assert_called_once()
        self.robot.mc.send_angles.assert_not_called(); self.robot.mc.send_coords.assert_not_called()
        self.robot.mc.set_basic_output.assert_not_called()

    def test_terminal_enter_locks_without_color_or_tag_requirement(self):
        with mock.patch('sys.stdin.isatty',return_value=True), mock.patch.object(picker.select,'select',return_value=([1],[],[])), mock.patch('sys.stdin.readline',return_value='\n'):
            picker.position_camera(self.robot,self.cap)
        self.lock.assert_called_once_with(self.robot)

    def test_exit_while_released_does_not_lock_or_enter_picker(self):
        self.key.return_value=ord('q')
        with mock.patch.object(picker,'pick_colors') as colors, self.assertRaises(KeyboardInterrupt):
            picker.main()
        self.lock.assert_not_called(); colors.assert_not_called()
        self.cap.release.assert_called_once(); self.robot.close.assert_called_once()

    def test_camera_open_failure_does_not_release(self):
        self.camera.return_value=None
        with self.assertRaisesRegex(RuntimeError,'打不开相机'):
            picker.main()
        self.connect.assert_not_called(); self.release.assert_not_called()

    def test_camera_read_failure_after_release_does_not_lock(self):
        self.cap.read.return_value=(False,None)
        with self.assertRaisesRegex(RuntimeError,'读帧失败'):
            picker.main()
        self.lock.assert_not_called(); self.robot.close.assert_called_once()

    def test_lock_failure_never_enters_color_picker(self):
        self.key.return_value=13; self.lock.side_effect=RuntimeError('未确认锁定')
        with mock.patch.object(picker,'pick_colors') as colors, self.assertRaisesRegex(RuntimeError,'未确认锁定'):
            picker.main()
        colors.assert_not_called(); self.robot.close.assert_called_once()

    def test_camera_only_does_not_connect_or_release(self):
        with mock.patch('sys.argv',['hsv_picker.py','--camera-only']), mock.patch.object(picker,'pick_colors') as colors:
            picker.main()
        colors.assert_called_once_with(self.cap)
        self.connect.assert_not_called(); self.release.assert_not_called()

    def test_save_finishes_picker_and_only_writes_hsv(self):
        self.key.return_value=ord('s')
        with mock.patch.object(picker,'get_trackbars',return_value=(np.array([164,150,100]),np.array([10,255,255]))), mock.patch.object(picker,'save_source',return_value='backup') as save:
            picker.pick_colors(self.cap)
        self.assertEqual(set(save.call_args.args[0]),{'RED_LO_1','RED_HI_1','RED_LO_2','RED_HI_2'})
        self.assertEqual(self.cap.read.call_count,1)
        self.release.assert_not_called(); self.lock.assert_not_called()

    def test_remote_terminal_print_and_save_uses_current_sliders(self):
        low,high=np.array([163,139,46]),np.array([10,255,144])
        with mock.patch('sys.stdin.isatty',return_value=True), mock.patch.object(picker.select,'select',return_value=([1],[],[])), mock.patch('sys.stdin.readline',side_effect=['p\n','s\n']), mock.patch.object(picker,'get_trackbars',return_value=(low,high)), mock.patch.object(picker,'print_config') as output, mock.patch.object(picker,'save_source',return_value='backup') as save:
            picker.pick_colors(self.cap)
        output.assert_called_once()
        save.assert_called_once_with({'RED_LO_1':[0,139,46],'RED_HI_1':[10,255,144],
                                      'RED_LO_2':[163,139,46],'RED_HI_2':[179,255,144]})
        self.release.assert_not_called(); self.lock.assert_not_called()

    def test_remote_quit_and_eof_do_not_save(self):
        for line in ('q\n',''):
            with mock.patch('sys.stdin.isatty',return_value=True), mock.patch.object(picker.select,'select',return_value=([1],[],[])), mock.patch('sys.stdin.readline',return_value=line):
                self.assertEqual(picker.color_key(),ord('q'))

    def test_remote_invalid_command_does_not_trigger_save(self):
        with mock.patch('sys.stdin.isatty',return_value=True), mock.patch.object(picker.select,'select',return_value=([1],[],[])), mock.patch('sys.stdin.readline',return_value='cd /tmp\n'):
            self.assertEqual(picker.color_key(),255)

    def test_cancel_picker_does_not_save(self):
        self.key.return_value=ord('q')
        with mock.patch.object(picker,'get_trackbars',return_value=(np.array([0,100,50]),np.array([10,255,255]))), mock.patch.object(picker,'save_source') as save:
            picker.pick_colors(self.cap)
        save.assert_not_called()

if __name__=='__main__':
    unittest.main()
