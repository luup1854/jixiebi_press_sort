"""红绿分拣：全部设备均为模拟。"""
import copy
import unittest
from unittest import mock
from cube_pick import button_workflow as flow
from cube_pick.settings import digest
from test_button_workflow import source_fixture


class ColorSortTests(unittest.TestCase):
    def setup_data(self):
        source, cfg, scene = source_fixture()
        pose = flow.taught_data(source, cfg)['place']
        source.update(GREEN_LO=[40,80,60], GREEN_HI=[85,255,255],
                      green_place_ANGLES=list(pose['angles']),
                      green_place_COORDS=[-50,200,90]+pose['coords'][3:],
                      green_place_FRAME_STATE=copy.deepcopy(pose['frame_state']))
        data = flow.taught_data(source, cfg)
        flow.configure_color_sort(source, cfg, data)
        return source, cfg, data, scene

    def test_green_requires_hsv_and_separately_taught_pose(self):
        source,cfg,scene=source_fixture()
        data=flow.taught_data(source,cfg)
        source.update(GREEN_LO=None, GREEN_HI=None, green_place_ANGLES=None,
                      green_place_COORDS=None, green_place_FRAME_STATE=None)
        with self.assertRaisesRegex(ValueError,'绿色HSV'):
            flow.configure_color_sort(source,cfg,data)
        source.update(GREEN_LO=[40,80,60],GREEN_HI=[85,255,255])
        with self.assertRaisesRegex(ValueError,'绿色放置位'):
            flow.configure_color_sort(source,cfg,data)

    def test_routes_choose_destination_and_exclude_both_bins(self):
        source,cfg,data,scene=self.setup_data()
        for color in ('red','green'):
            route=flow.target_route(cfg,flow.color_data(data,color),[50,180],source['approach_COORDS'][2])
            destination=next(step['pose'] for step in route['pick'] if step['action']=='joint')
            self.assertEqual(destination, data['place' if color=='red' else 'green_place'])
        with self.assertRaises(ValueError): flow.color_data(data,None)
        eligible=flow.pickup_filter(source,cfg,data)
        for place in (data['place'],data['green_place']):
            with mock.patch.object(flow,'candidate_xy',return_value=place['coords'][:2]):
                self.assertFalse(eligible(dict(scene,color='green')))

    def test_fresh_color_selects_green_destination(self):
        source,cfg,data,scene=self.setup_data()
        initial=dict(scene,color='red'); latest=dict(scene,color='green')
        with mock.patch.object(flow,'load_source',return_value=source), \
             mock.patch.object(flow,'read_json',return_value={'pump_key':digest(cfg['pump'])}), \
             mock.patch.dict('os.environ',{'DISPLAY':':0'}), \
             mock.patch('sys.argv',['button_standalone_auto.py','--execute','--once','--sort-colors']), \
             mock.patch('cube_pick.hardware.Robot'), mock.patch.object(flow,'LivePreview'), \
             mock.patch.object(flow,'startup'), \
             mock.patch.object(flow,'capture_target',return_value=latest), \
             mock.patch.object(flow,'countdown'), mock.patch.object(flow,'execute_steps') as execute:
            flow.main()
        steps=execute.call_args.args[2]
        destination=next(step['pose'] for step in steps if step['action']=='joint')
        self.assertEqual(destination['coords'],source['green_place_COORDS'])
        self.assertEqual(destination['angles'],source['green_place_ANGLES'])
        self.assertTrue(execute.call_args.kwargs['use_pump'])


if __name__ == '__main__': unittest.main()
