"""调用 OpenCV 多点平面标定；独立验证，不复用旧版固定方向公式。"""
import math
import cv2
import numpy as np
from .settings import angle_error, digest, vector, vision_key
from .capture import compare_scene
from .frame_guard import compare_frame_state


def project(matrix, pixel):
    h = np.asarray(matrix, dtype=float)
    if h.shape != (3, 3) or not np.isfinite(h).all() or not vector(pixel, 2):
        raise ValueError('平面变换或像素无效')
    p = h @ np.array([pixel[0], pixel[1], 1.0])
    if abs(p[2]) < 1e-8:
        raise ValueError('变换退化')
    return (p[:2]/p[2]).tolist()


def within_hull(pixel, hull):
    return cv2.pointPolygonTest(np.asarray(hull, dtype=np.float32), tuple(map(float, pixel)), False) >= 0


def check_teach_pose(observe, pose, max_angle_deg=2.0):
    """检查数据和参考系；max_angle_deg=None时姿态差仅供记录。"""
    if not vector(pose.get('coords'), 6) or not vector(observe.get('coords'), 6):
        raise ValueError('示教坐标无效')
    compare_frame_state(observe['frame_state'], pose['frame_state'])
    error = angle_error(pose['coords'][3:], observe['coords'][3:])
    if max_angle_deg is not None and error > max_angle_deg:
        raise ValueError('末端姿态最大差 {:.2f}° > {:g}°；参考姿态={}，当前={}。'
                         '请保持吸嘴对准同一方块并修正姿态，未保存本次坐标。'.format(
                             error, max_angle_deg, observe['coords'][3:], pose['coords'][3:]))
    return error


def fit_matrix(px, xy, method='projective'):
    """纯数学拟合；不访问设备。仿射模型6参数，透视模型8参数。"""
    px, xy = np.asarray(px, dtype=float), np.asarray(xy, dtype=float)
    minimum = 3 if method == 'affine' else 4
    if (px.ndim != 2 or px.shape[1] != 2 or xy.shape != px.shape or len(px) < minimum
            or not np.isfinite(px).all() or not np.isfinite(xy).all()):
        raise ValueError('平面拟合点无效')
    if np.linalg.matrix_rank(np.c_[px, np.ones(len(px))]) < 3:
        raise ValueError('平面拟合点共线')
    if method == 'affine':
        center = px.mean(axis=0)
        scale = float(np.sqrt(np.mean(np.sum((px-center)**2, axis=1))))
        normalized = (px-center)/scale
        coefficients = np.linalg.lstsq(np.c_[normalized, np.ones(len(px))], xy, rcond=None)[0]
        linear = coefficients[:2].T/scale
        h = np.vstack([np.c_[linear, coefficients[2]-linear@center], [0.,0.,1.]])
    elif method == 'projective':
        h, _ = cv2.findHomography(px, xy, method=0)
    else:
        raise ValueError('未知平面拟合方法：'+str(method))
    if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
        raise ValueError('无法拟合有效平面变换')
    return h


def check_pixel_scene(expected, actual):
    shape = actual.get('frame_shape')
    pixel = actual.get('pixel')
    if (not vector(shape, 2) or min(shape) <= 0 or shape != expected.get('frame_shape')
            or not vector(pixel, 2) or not (0 <= pixel[0] < shape[1] and 0 <= pixel[1] < shape[0])):
        raise ValueError('画面尺寸变化或目标像素无效，请核对相机和标定')


def fit(data, cfg, max_contact_angle_deg=2.0, diagnostics_only=False, mapping_method='projective'):
    if data.get('vision_key') != vision_key(cfg):
        raise ValueError('视觉配置改变，请重新采集标定')
    observe = data['observe']
    points = list(data.get('points', {}).values())
    if not points or any('pose' not in p for p in points):
        raise ValueError('有未完成像素/吸附位配对的点')
    train = [p for p in points if p['role'] == 'train']
    validation = [p for p in points if p['role'] == 'validation']
    if len(train) < 6 or len(validation) < 3:
        raise ValueError('至少 6 个训练点和 3 个独立验证点；同一高度，覆盖工作区')
    check_scene = compare_scene if cfg['vision'].get('require_tags', True) else check_pixel_scene
    for p in points:
        check_scene(observe['scene'], p['scene'])
        pose = p['pose']
        if not vector(pose.get('coords'), 6) or not vector(p['scene'].get('pixel'), 2):
            raise ValueError('标定点数据无效')
        compare_frame_state(observe['pose']['frame_state'], pose['frame_state'])
        check_teach_pose(data.get('contact_reference', observe['pose']), pose,
                         max_angle_deg=max_contact_angle_deg)
    px = np.array([p['scene']['pixel'] for p in train], dtype=float)
    xy = np.array([p['pose']['coords'][:2] for p in train], dtype=float)
    # 拒绝共线、聚集和重复点。单位分别为像素和 mm。
    for array, threshold in ((px, 20), (xy, 10)):
        if np.linalg.svd(array-array.mean(axis=0), compute_uv=False)[-1] < threshold:
            raise ValueError('标定点覆盖不足，请分散采集')
    for i, p in enumerate(points):
        for other in points[:i]:
            if math.dist(p['scene']['pixel'], other['scene']['pixel']) < 5:
                raise ValueError('训练/验证点过近或重复，需独立采样')
    h = fit_matrix(px, xy, mapping_method)
    hull = cv2.convexHull(px.astype(np.float32)).reshape(-1, 2).tolist()
    if any(not within_hull(p['scene']['pixel'], hull) for p in validation):
        raise ValueError('独立验证点必须位于训练点包围的区域内')
    errors = [math.dist(project(h, p['scene']['pixel']), p['pose']['coords'][:2]) for p in points]
    issues = []
    if max(errors) > 3:
        issues.append('标定或验证最大误差 {:.2f} mm > 3 mm，需检查配对/透视/畸变'.format(max(errors)))
    heights = [p['pose']['coords'][2] for p in points]
    if max(heights)-min(heights) > 2:
        issues.append('吸附高度变化 {:.2f} mm 超过 2 mm，请确认同一方块和工作平面'.format(max(heights)-min(heights)))
    if issues and not diagnostics_only:
        raise ValueError('；'.join(issues))
    return {'matrix': h.tolist(), 'pixel_hull': hull, 'grasp_z_mm': float(np.mean(heights)),
            'max_error_mm': max(errors), 'errors_mm': errors,
            'quality_issues': issues, 'height_range_mm': max(heights)-min(heights),
            'mapping_method': mapping_method,
            'data_key': digest(data), 'vision_key': vision_key(cfg)}


def target_xy(model, scene):
    if not within_hull(scene['pixel'], model['pixel_hull']):
        raise ValueError('目标超出训练点包围区域，禁止外推抓取')
    return project(model['matrix'], scene['pixel'])
