#!/usr/bin/env python3
"""定位排查与多点采集。所有子命令都不发运动、松电、上电或 GPIO 指令。"""
import argparse
import copy
import json
import math
from datetime import datetime
import numpy as np
import cv2
from cube_pick.source_config import load_source
from cube_pick.settings import read_json, write_json, angle_error
from cube_pick.button_calibration import SAMPLES, MODEL, source_key, fit_samples, registered_scene, compare_methods
from cube_pick.button_workflow import configuration, taught_data, candidate_xy, marker_geometry, check_button_scene
from cube_pick.planar import check_teach_pose, project


def inspect_camera(cfg):
    """保存当前真实图像、阈值掩膜和质心；无串口或GPIO。"""
    from cube_pick.vision import detect_red
    from cube_pick.capture import marker_points
    cap = cv2.VideoCapture(cfg['vision']['camera'])
    try:
        if not cap.isOpened():
            raise RuntimeError('相机打不开，请先关闭其他预览或取色程序')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg['vision']['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg['vision']['height'])
        frame = None
        for _ in range(10):
            ok, current = cap.read()
            if ok:
                frame = current
        if frame is None:
            raise RuntimeError('相机没有有效图像')
        red, mask = detect_red(frame, cfg['vision']['min_area'], cfg['vision']['red_ranges'], single=True)
        markers = marker_points(frame)
        annotated = frame.copy()
        result = {'frame_shape': list(frame.shape[:2]), 'red': None,
                  'markers': markers.tolist() if markers is not None else None}
        if red is not None:
            result['red'] = {'pixel': list(red['pixel']), 'area': red['area']}
            cv2.drawContours(annotated,[red['contour']],-1,(0,255,0),1)
            cv2.drawMarker(annotated,tuple(int(round(x)) for x in red['pixel']),(0,255,255))
        folder = SAMPLES.parent / ('xy_inspect_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        folder.mkdir(parents=True)
        for name, image in [('raw.png',frame),('mask.png',mask),('detected.png',annotated)]:
            if not cv2.imwrite(str(folder/name),image):
                raise RuntimeError('无法保存检查图像 '+name)
        write_json(folder/'detection.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        print('已保存原图、掩膜和质心图：{}；请检查轮廓是否覆盖顶面、质心是否偏向侧面。'.format(folder))
        print('仅采集当前画面，未连接机械臂或吸泵；不要求当前在观察位。')
    finally:
        cap.release()


def save_backup(path, data):
    if path.exists():
        backup = path.with_name(path.name + '.' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.bak')
        backup.write_bytes(path.read_bytes())
    write_json(path, data)


def report(source):
    scene = source['observion_VISION']
    p = np.asarray(scene['markers'], float).reshape(2, 4, 2)
    edges = np.linalg.norm(np.roll(p, -1, axis=1)-p, axis=2).mean(axis=1)
    ratio = marker_geometry(scene, source['MARKER_REAL_DIST'])[2]
    result = {
        'marker_center_distance_mm': source['MARKER_REAL_DIST'],
        'reference_mm_per_pixel': ratio,
        'tag_mean_edge_pixels_0_1': edges.tolist(),
        'tag_edge_ratio_1_over_0': float(edges[1]/edges[0]),
        'legacy_anchor_xy': candidate_xy(source, scene),
        'recorded_contact_xy': source['approach_COORDS'][:2],
        'legacy_pixel_jacobian_xy_per_uv': (ratio*np.array([
            [-.0271451712, -1.25546503], [-.699501847, .121627331]])).tolist(),
        'observe_pose': source['observion_COORDS'],
        'contact_pose': source['approach_COORDS'],
        'hsv_ranges': [[source['RED_LO_1'], source['RED_HI_1']], [source['RED_LO_2'], source['RED_HI_2']]],
        'camera': source['CAM_ID'],
        'new_calibration_samples': len(read_json(SAMPLES).get('points', {})) if SAMPLES.exists() else 0,
        'model_exists': MODEL.exists(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('一个参考点必然映射到记录XY；这不是其他位置准确的证据。')
    print('标签边长差只有在两张打印标签同样大且平放时，才提示透视/畸变。')
    print('HSV决定检测轮廓，不决定机械臂方向；请检查掩膜是否覆盖顶面。')
    print('本命令没有连接串口、相机或吸泵。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('report', help='离线检查当前换算和配置')
    sub.add_parser('inspect', help='只开相机，保存当前原图/掩膜/检测中心，不控制机械臂')
    image = sub.add_parser('image', help='在已上电固定的观察位采集一处红块图像，只读设备')
    image.add_argument('name')
    image.add_argument('--validation', action='store_true', help='独立验证点，不参与拟合')
    image.add_argument('--replace', action='store_true', help='覆盖此配对并删除其旧接触记录')
    sub.add_parser('reset', help='备份并清空本工具采样和模型，不改变三个示教位')
    contact = sub.add_parser('contact', help='同一红块保持不动，吸嘴手动轻贴中心后只读记录')
    contact.add_argument('name')
    sub.add_parser('fit', help='离线拟合6个训练点、检查至少3个独立验证点并启用模型')
    sub.add_parser('diagnose', help='离线逐点误差报告，不启用模型、不连接任何设备')
    sub.add_parser('compare', help='离线比较配准和换算方法，不修改样本或启用模型')
    args = parser.parse_args()
    source = load_source()
    if args.command == 'report':
        report(source)
        return
    cfg = configuration(source)
    if args.command == 'inspect':
        inspect_camera(cfg)
        return
    data = taught_data(source, cfg)
    if args.command == 'reset':
        # 不覆盖原示教数据；重置旧采样保留带时间备份。
        save_backup(SAMPLES, {'source_key': source_key(source), 'points': {},
                             'observe_pose': data['observe']['pose'],
                             'contact_reference': data['contact_reference']})
        if MODEL.exists():
            MODEL.rename(MODEL.with_name(MODEL.name + '.' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.bak'))
        print('已备份并重置多点定位采样；原示教位置保持不变。')
        return
    samples = read_json(SAMPLES) if SAMPLES.exists() else {
        'source_key': source_key(source), 'points': {}, 'observe_pose': data['observe']['pose'],
        'contact_reference': data['contact_reference']}
    if samples.get('source_key') != source_key(source):
        raise ValueError('旧采样与当前示教不匹配；先运行 calibrate_xy.py reset（自动备份）')
    if args.command == 'compare':
        comparison = compare_methods(samples, source, cfg)
        print('配准 / XY换算 / 训练留一RMSE mm / 训练最大误差mm / 验证最大误差mm')
        for row in comparison['candidates']:
            if 'error' in row:
                print('{} / {} / {}'.format(row['registration'],row['mapping'],row['error']))
                continue
            print('{} / {} / {} / {:.2f} / {:.2f}'.format(row['registration'],row['mapping'],
                '{:.2f}'.format(row['training_cv_rmse_mm']) if row['training_cv_rmse_mm'] is not None else '不可估计',
                row['training_max_mm'],row['validation_max_mm']))
        output = SAMPLES.parent/'button_xy_method_comparison.json'
        write_json(output, comparison)
        print('实际观察位XYZ跨度mm：{}'.format(comparison['observe_xyz_span_mm']))
        print(comparison['notice'])
        print('对照报告：{}；未连接设备，未启用模型。'.format(output))
        return
    if args.command in ('fit', 'diagnose'):
        model = fit_samples(samples, source, cfg, diagnostics_only=True)
        print('定位方法：{}配准 + {}换算；仅用训练点留一验证选择换算方法。'.format(
            model['registration_method'],model['mapping_method']))
        print('工具偏移：未补偿，尚无实测吸嘴相对末端的偏移参数。')
        rows = []
        print('点名 / 用途 / 旧v2误差mm / 多点误差mm / 标签配准残差px')
        for (name, point), error in zip(samples['points'].items(), model['errors_mm']):
            legacy_error = math.dist(candidate_xy(source, point['scene']), point['pose']['coords'][:2])
            print('{} / {} / {:.2f} / {:.2f} / {:.2f}'.format(
                name, point['role'], legacy_error, error, model['registration_errors_px'][name]))
            print('  接触姿态差 {:.2f}°（仅记录，不按角度拒绝拟合）'.format(model['contact_attitude_errors_deg'][name]))
            scene, _ = registered_scene(model['reference_scene'], point['scene'], model['registration_method'])
            predicted = project(model['matrix'], scene['pixel'])
            rows.append({'name': name, 'role': point['role'], 'predicted_xy': predicted,
                         'recorded_coords': point['pose']['coords'], 'error_mm': error,
                         'delta_xy_mm': [predicted[i]-point['pose']['coords'][i] for i in range(2)],
                         'registration_error_px': model['registration_errors_px'][name],
                         'contact_attitude_error_deg': model['contact_attitude_errors_deg'][name]})
        report_path = SAMPLES.parent/'button_xy_fit_report.json'
        write_json(report_path, {'samples_key': model['samples_key'], 'points': rows,
                   'registration_method': model['registration_method'], 'mapping_method':model['mapping_method'],
                   'training_cross_validation':model['training_cross_validation'], 'tool_offset_compensated':False,
                   'height_range_mm': model['height_range_mm'], 'quality_issues': model['quality_issues'],
                   'notice': '离线诊断；训练残差和验证误差不是同一种指标。大残差不单独证明某点记录错误。'
                             '此批验证点已用于开发诊断，最终仍需新位置测试。'})
        print('接触高度范围差：{:.2f}mm；逐点报告：{}'.format(model['height_range_mm'],report_path))
        if args.command == 'diagnose':
            for issue in model['quality_issues']:
                print(issue)
            print('仅生成离线诊断报告，未启用或覆盖定位模型，未连接任何设备。')
            return
        if model['quality_issues']:
            raise ValueError('；'.join(model['quality_issues'])+'。逐点报告已保存；未启用或覆盖模型，采样保留。')
        save_backup(MODEL, model)
        print('已启用多点定位：{}。之后先用 --approach-only 检查。'.format(MODEL))
        print('验证的是像素到示教反馈XY；不等于吸嘴实际落点精度。桌面/顶面视差及伺服误差仍需实测。')
        return
    # 验证采样名称和配对后才连接只读串口。
    if args.command == 'image' and args.name in samples['points'] and not args.replace:
        raise ValueError('点名已存在；重录时加 --replace，会删除此点旧contact以免错配')
    if args.command == 'contact' and args.name not in samples['points']:
        raise ValueError('先在观察位运行 image '+args.name)
    from cube_pick.hardware import Robot
    robot = Robot(cfg)
    live = None
    try:
        if args.command == 'image':
            from cube_pick.live_preview import LivePreview
            before = robot.require_observe(data['observe']['pose'])
            live = LivePreview(cfg)
            scene = live.acquire(lambda f: check_button_scene(source['observion_VISION'], f))
            after = robot.require_observe(data['observe']['pose'])
            if angle_error(before['angles'], after['angles']) > 1:
                raise ValueError('采图过程中机械臂发生移动，请锁定观察位后重采')
            samples['points'][args.name] = {'scene': scene, 'observe_actual': after,
                'role': 'validation' if args.validation else 'train'}
            print('已采图。红块保持不动；手动将吸嘴轻贴顶面中心，再运行 contact '+args.name)
        else:
            pose = robot.snapshot_teaching_once()
            error = check_teach_pose(data['contact_reference'], pose, max_angle_deg=None)
            samples['points'][args.name]['pose'] = copy.deepcopy(pose)
            samples['points'][args.name]['contact_attitude_error_deg'] = error
        save_backup(SAMPLES, samples)
        if args.command == 'contact':
            print('已只读记录接触坐标：{}'.format(pose['coords']))
            print('与参考吸附姿态最大差 {:.2f}°（仅记录，不限制保存）；点 {} 配对完成。'.format(error,args.name))
    finally:
        if live is not None:
            live.close()
        robot.close()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
