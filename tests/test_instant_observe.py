"""模拟相机/按键；观察位单帧可录、缺失不录、自动仍等待。"""
from contextlib import ExitStack
import unittest
from unittest import mock
import numpy as np
from cube_pick import guided_preview as gui
from test_planar_pick import fixture


class InstantObserveTests(unittest.TestCase):
    def preview(self, detections, keys, automatic=False, on_record=None, single_frame=False):
        cfg, _, _, _ = fixture()
        frame = np.zeros((480,640,3),dtype=np.uint8)
        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True,frame)
        red = {'pixel':[50.,60.], 'contour':np.zeros((4,1,2),dtype=np.int32)}
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(gui.cv2,'VideoCapture',return_value=cap))
            for name in ('drawContours','polylines','putText','imshow','destroyAllWindows'):
                stack.enter_context(mock.patch.object(gui.cv2,name))
            stack.enter_context(mock.patch.object(gui.cv2,'waitKey',side_effect=keys))
            stack.enter_context(mock.patch.object(gui.cv2,'getWindowProperty',return_value=1))
            stack.enter_context(mock.patch.object(gui.select,'select',return_value=([],[],[])))
            stack.enter_context(mock.patch.object(gui,'detect_red',return_value=(red,None)))
            stack.enter_context(mock.patch.object(gui,'marker_points',side_effect=detections))
            stack.enter_context(mock.patch.object(gui.time,'monotonic',return_value=100.))
            try:
                return gui.preview(cfg,teaching=True,automatic=automatic,on_record=on_record,single_frame=single_frame)
            finally:
                cap.release.assert_called_once_with()

    def test_first_valid_frame_can_record(self):
        result=self.preview([np.ones((8,2))],[13])
        self.assertEqual(result['frames'],1)
        self.assertEqual(result['pixel'],[50.,60.])

    def test_missing_marker_enter_does_not_record(self):
        result=self.preview([None,np.ones((8,2))*8],[13,13])
        self.assertEqual(result['markers'],(np.ones((8,2))*8).tolist())

    def test_lost_marker_does_not_reuse_previous_frame(self):
        callback=mock.Mock()
        with self.assertRaises(KeyboardInterrupt):
            self.preview([np.ones((8,2)),None,None],[-1,13,ord('q')],on_record=callback)
        callback.assert_not_called()

    def test_invalid_pose_can_retry_enter_in_same_preview(self):
        callback=mock.Mock(side_effect=[RuntimeError('feedback invalid'),{'saved':True}])
        self.assertEqual(self.preview([np.ones((8,2)),np.ones((8,2))*10],[13,13],on_record=callback),{'saved':True})
        self.assertEqual(callback.call_count,2)
        self.assertEqual(callback.call_args[0][0]['markers'][0],[10.,10.])

    def test_explicit_single_frame_auto_returns_without_enter(self):
        result=self.preview([np.ones((8,2))],[-1],automatic=True,single_frame=True)
        self.assertEqual(result['frames'],1)

    def test_single_frame_auto_waits_for_both_markers(self):
        result=self.preview([None,np.ones((8,2))],[-1,-1],automatic=True,single_frame=True)
        self.assertEqual(result['frames'],1)

    def test_automatic_mode_does_not_accept_single_frame(self):
        callback=mock.Mock()
        with self.assertRaises(KeyboardInterrupt):
            self.preview([np.ones((8,2))]*2,[13,ord('q')],automatic=True,on_record=callback)
        callback.assert_not_called()

if __name__=='__main__':
    unittest.main()
