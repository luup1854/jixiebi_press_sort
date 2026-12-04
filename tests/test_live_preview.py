"""模拟相机与时钟，验证持续预览、稳定后触发和动作期间只显示。"""
from contextlib import ExitStack
import unittest
from unittest import mock
import numpy as np
from cube_pick import live_preview as ui
from test_planar_pick import fixture


class LivePreviewTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.now=0.
        self.cfg=fixture()[0]
        self.cap=mock.Mock()
        self.cap.isOpened.return_value=True
        self.cap.read.return_value=(True,np.zeros((480,640,3),dtype=np.uint8))
        self.camera=self.stack.enter_context(mock.patch.object(ui.cv2,'VideoCapture',return_value=self.cap))
        for name in ('drawContours','polylines','putText','imshow','destroyWindow'):
            self.stack.enter_context(mock.patch.object(ui.cv2,name))
        self.key=self.stack.enter_context(mock.patch.object(ui.cv2,'waitKey',return_value=-1))
        self.stack.enter_context(mock.patch.object(ui.cv2,'getWindowProperty',return_value=1))
        self.red={'pixel':[50.,60.],'contour':np.zeros((4,1,2),dtype=np.int32)}
        self.detect=self.stack.enter_context(mock.patch.object(ui,'detect_red',return_value=(self.red,None)))
        self.markers=self.stack.enter_context(mock.patch.object(ui,'marker_points',return_value=np.ones((8,2))))
        self.stack.enter_context(mock.patch.object(ui.time,'monotonic',side_effect=lambda:self.now))
        self.stack.enter_context(mock.patch.object(ui.time,'sleep',side_effect=self.advance))

    def advance(self,seconds):
        self.now+=.2

    def test_stable_capture_and_motion_share_one_camera_until_final_close(self):
        live=ui.LivePreview(self.cfg)
        validate=mock.Mock()
        result=live.acquire(validate)
        self.assertGreaterEqual(self.now,2.)
        self.assertEqual(result['pixel'],[50.,60.])
        self.cap.release.assert_not_called()
        ui.cv2.destroyWindow.assert_not_called()
        reads=self.cap.read.call_count
        live.tick('Moving - preview only')
        live.wait(.5)
        self.assertGreater(self.cap.read.call_count,reads+1)
        validate.assert_called_once()
        self.assertFalse(live.tracking)
        live.acquire(validate)
        self.camera.assert_called_once()
        self.cap.release.assert_not_called()
        self.key.return_value=ord('q')
        live.idle()
        live.close()
        self.cap.release.assert_called_once()
        ui.cv2.destroyWindow.assert_called_once()

    def test_small_jitter_passes_but_continuous_motion_does_not(self):
        calls=[0]
        def jitter(*args,**kwargs):
            calls[0]+=1
            return dict(self.red,pixel=[50.+4*(calls[0]%2),60.]),None
        self.detect.side_effect=jitter
        live=ui.LivePreview(self.cfg)
        self.assertIsNotNone(live.acquire(mock.Mock()))
        calls[0]=0
        def drifting(*args,**kwargs):
            calls[0]+=1
            return dict(self.red,pixel=[50.+3*calls[0],60.]),None
        self.detect.side_effect=drifting
        self.key.side_effect=[-1]*25+[ord('q')]
        validate=mock.Mock()
        with self.assertRaises(KeyboardInterrupt):
            live.acquire(validate)
        validate.assert_not_called()
        live.close()

    def test_missing_marker_resets_stable_time(self):
        self.markers.side_effect=[np.ones((8,2))]*9+[None]+[np.ones((8,2))]*30
        live=ui.LivePreview(self.cfg)
        live.acquire(mock.Mock())
        self.assertGreaterEqual(self.now,3.8)
        live.close()

    def test_green_target_stability_and_color_switch(self):
        self.cfg['vision']['green_ranges']=[[[40,80,60],[85,255,255]]]
        selected=['red']
        def detection(frame, area, ranges, **kwargs):
            color = 'green' if ranges == self.cfg['vision']['green_ranges'] else 'red'
            return (self.red if color == selected[0] else None), None
        self.detect.side_effect=detection
        live=ui.LivePreview(self.cfg)
        live.tracking=True
        self.assertIsNone(live.tick())
        self.now=1.9
        self.assertIsNone(live.tick())
        selected[0]='green'
        self.now=2.1
        self.assertIsNone(live.tick())
        self.now=4.2
        self.assertEqual(live.tick()['color'],'green')
        live.close()

    def test_no_eligible_target_keeps_preview_without_returning_scene(self):
        live=ui.LivePreview(self.cfg)
        live.target_filter=lambda scene:False
        self.detect.side_effect=lambda *args,**kw: (self.red,None) if kw.get('accept_pixel',lambda p:True)(self.red['pixel']) else (None,None)
        self.key.side_effect=[-1]*20+[ord('q')]
        validate=mock.Mock()
        with self.assertRaises(KeyboardInterrupt):
            live.acquire(validate)
        validate.assert_not_called()
        self.assertFalse(live.tracking)
        self.assertEqual(live.status,'Waiting for eligible red cube + ArUco 0, 1')

    def test_placement_filter_only_runs_when_observing(self):
        live=ui.LivePreview(self.cfg); live.target_filter=mock.Mock(return_value=True)
        self.detect.side_effect=lambda *args,**kw: (self.red,None) if kw.get('accept_pixel',lambda p:True)(self.red['pixel']) else (None,None)
        live.acquire(mock.Mock())
        self.assertGreater(live.target_filter.call_count,0)
        live.target_filter.reset_mock()
        live.tick('carrying')
        live.target_filter.assert_not_called()

    def test_real_hsv_filter_excludes_placed_cube_before_selecting_next(self):
        from cube_pick.vision import detect_red
        frame=np.zeros((100,160,3),dtype=np.uint8)
        frame[10:50,10:50]=(0,0,255)  # larger placed object
        frame[20:45,100:125]=(0,0,255)
        red,_=detect_red(frame,min_area=100,single=False,accept_pixel=lambda p:p[0]>80)
        self.assertIsNotNone(red)
        self.assertGreater(red['pixel'][0],80)
        red,_=detect_red(frame,min_area=100,single=False,accept_pixel=lambda p:False)
        self.assertIsNone(red)
        # Teaching still requires exactly one red target by default.
        red,_=detect_red(frame,min_area=100,single=True)
        self.assertIsNone(red)

    def test_camera_failure_during_action_is_not_ignored(self):
        live=ui.LivePreview(self.cfg)
        self.cap.read.return_value=(False,None)
        with self.assertRaisesRegex(RuntimeError,'读帧失败'):
            live.wait(1)
        live.close()

if __name__=='__main__':
    unittest.main()
