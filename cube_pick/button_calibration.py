"""按钮式流程的多点定位；复用 planar.fit，不把一个参考点当作整个平面的标定。

标签八角点用于把各次观察画面对齐到第一张图。桌面标签与方块顶面有高度差，
这种配准不是完整手眼标定，剩余视差必须由独立点检验，不能宣称已完全补偿。
"""
import copy
import math
import cv2
import numpy as np
from .settings import ROOT, digest, read_json, vector, vision_key, angle_error
from .capture import compare_scene
from .planar import fit, fit_matrix, project, within_hull

SAMPLES = ROOT / 'data' / 'button_xy_samples.json'
MODEL = ROOT / 'data' / 'button_xy_model.json'


def source_key(source):
    keys = ('CAM_ID', 'RED_LO_1', 'RED_HI_1', 'RED_LO_2', 'RED_HI_2', 'MIN_AREA',
            'MARKER_REAL_DIST', 'observion_ANGLES', 'observion_COORDS', 'observion_VISION',
            'approach_ANGLES', 'approach_COORDS', 'TEACH_FRAME_STATE')
    return digest({key: source[key] for key in keys})


def registered_scene(reference, scene, method='projective'):
    """按指定方法对齐标签；相似变换避免用8参数解释小标签的角点噪声。

    默认参数用于兼容旧v1模型；新模型显式记录并使用similarity。
    none只作为固定画面的离线对照，不代表已经补偿相机运动。
    """
    compare_scene(reference, reference)
    compare_scene(scene, scene)
    if reference['frame_shape'] != scene['frame_shape'] or not vector(scene.get('pixel'), 2):
        raise ValueError('标定画面尺寸或目标像素无效')
    a, b = np.asarray(scene['markers'], float), np.asarray(reference['markers'], float)
    if method == 'similarity':
        ac, bc = a.mean(axis=0), b.mean(axis=0)
        centered = a-ac
        equations = np.zeros((len(a)*2, 2))
        equations[::2] = centered
        equations[::2, 1] *= -1
        equations[1::2] = centered[:, ::-1]
        coefficients, _, rank, _ = np.linalg.lstsq(equations, (b-bc).reshape(-1), rcond=None)
        if rank < 2 or np.linalg.norm(coefficients) < 1e-8:
            raise ValueError('标签不能确定有效相似配准')
        c, s = coefficients
        rotation_scale = np.array([[c,-s],[s,c]])
        h = np.vstack([np.c_[rotation_scale, bc-rotation_scale@ac], [0.,0.,1.]])
    elif method in ('affine', 'projective'):
        h = fit_matrix(a, b, method)
    elif method == 'none':
        h = np.eye(3)
    else:
        raise ValueError('未知标签配准方法：'+str(method))
    if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) != 3:
        raise ValueError('标签角点不能确定有效平面配准')
    residual = max(math.dist(project(h, p.tolist()), q) for p, q in zip(a, b))
    result = dict(scene, pixel=project(h, scene['pixel']), markers=reference['markers'])
    return result, residual


def cross_validate_training(points):
    """仅在训练点中留一验证；从不读取validation点坐标来选型。"""
    train = [(name,p) for name,p in points.items() if p['role'] == 'train']
    if len(train) < 6:
        raise ValueError('至少 6 个训练点和 3 个独立验证点')
    px = np.asarray([p['scene']['pixel'] for _,p in train], float)
    xy = np.asarray([p['pose']['coords'][:2] for _,p in train], float)
    scores = {}
    for method in ('affine', 'projective'):
        errors = {}
        try:
            for i, (name, _) in enumerate(train):
                indices = np.arange(len(train)) != i
                h = fit_matrix(px[indices], xy[indices], method)
                errors[name] = math.dist(project(h, px[i].tolist()), xy[i].tolist())
            scores[method] = {'rmse_mm': float(np.sqrt(np.mean(np.square(list(errors.values()))))),
                              'errors_mm': errors}
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            scores[method] = {'rmse_mm': None, 'error': str(error)}
    usable = [m for m in scores if scores[m]['rmse_mm'] is not None and math.isfinite(scores[m]['rmse_mm'])]
    if not usable:
        raise ValueError('训练点无法完成留一验证')
    # 同等精度优先较简单的模型；微小浮点差异不改变选择。
    best = min(usable, key=lambda m: scores[m]['rmse_mm'])
    if 'affine' in usable and scores['affine']['rmse_mm'] <= scores[best]['rmse_mm']+0.1:
        best = 'affine'
    return best, scores


def fit_samples(samples, source, cfg, diagnostics_only=False,
                registration_method='similarity', mapping_method='auto'):
    if samples.get('source_key') != source_key(source):
        raise ValueError('观察位、吸附姿态或视觉配置已改变，请重新采集定位点')
    points = samples.get('points', {})
    if not points or any('pose' not in p for p in points.values()):
        raise ValueError('每个 image 点都必须配对 contact，尚有未完成的点')
    if any(p.get('role') not in ('train','validation') for p in points.values()):
        raise ValueError('采样用途无效')
    trains = [p for p in points.values() if p['role'] == 'train']
    if len(trains) < 6:
        raise ValueError('至少 6 个训练点和 3 个独立验证点')
    first = trains[0]  # 即使验证点先写入，也不能决定配准参考。
    reference = first['scene']
    normalized = copy.deepcopy(samples)
    normalized['vision_key'] = vision_key(cfg)
    normalized['observe'] = {'scene': reference, 'pose': samples['observe_pose']}
    normalized['contact_reference'] = samples['contact_reference']
    residuals = {}
    for name, p in normalized['points'].items():
        p['scene'], residuals[name] = registered_scene(reference, p['scene'], registration_method)
    selected, scores = cross_validate_training(normalized['points'])
    if mapping_method == 'auto':
        mapping_method = selected
    # 手扶采点允许姿态差；独立位置验证仍评估其对最终映射的影响。
    model = fit(normalized, cfg, max_contact_angle_deg=None, diagnostics_only=diagnostics_only,
                mapping_method=mapping_method)
    model.update(source_key=source_key(source), samples_key=digest(samples),
                 reference_scene=reference, registration_errors_px=residuals,
                 contact_attitude_errors_deg={name: angle_error(p['pose']['coords'][3:],
                     samples['contact_reference']['coords'][3:]) for name,p in points.items()},
                 point_names=list(points), format_version=2, registration_method=registration_method,
                 training_cross_validation=scores,
                 selection_rule='training_leave_one_out_only',
                 tool_offset_compensated=False)
    return model


def load_model(source, path=MODEL, samples_path=SAMPLES):
    if not path.exists():
        return None
    model = read_json(path)
    if model.get('source_key') != source_key(source):
        raise ValueError('多点定位模型与当前取色/示教不匹配，请重新采点标定；未退回旧公式')
    if model.get('samples_key') != digest(read_json(samples_path)):
        raise ValueError('定位采样已变化，请重新运行 calibrate_xy.py fit')
    if model.get('format_version') not in (1,2):
        raise ValueError('定位模型版本无效')
    if model.get('quality_issues'):
        raise ValueError('定位模型未通过离线验证，不能把诊断结果作为已通过模型')
    if model['format_version'] == 2 and (
            model.get('registration_method') not in ('similarity','affine','projective') or
            model.get('mapping_method') not in ('affine','projective')):
        raise ValueError('定位模型算法信息无效')
    return model


def compare_methods(samples, source, cfg):
    """固定八组对照，只输出诊断；不按验证点最小误差挑选或保存可执行模型。"""
    results = []
    names = list(samples['points'])
    for registration in ('none', 'similarity', 'affine', 'projective'):
        for mapping in ('affine', 'projective'):
            try:
                model = fit_samples(samples, source, cfg, diagnostics_only=True,
                                    registration_method=registration, mapping_method=mapping)
                errors = dict(zip(names,model['errors_mm']))
                train = {n:errors[n] for n in names if samples['points'][n]['role']=='train'}
                validation = {n:errors[n] for n in names if samples['points'][n]['role']=='validation'}
                results.append({'registration': registration, 'mapping': mapping,
                    'training_errors_mm': train, 'validation_errors_mm': validation,
                    'training_max_mm': max(train.values()), 'validation_max_mm': max(validation.values()),
                    'training_cv_rmse_mm': model['training_cross_validation'][mapping]['rmse_mm'],
                    'quality_issues': model['quality_issues']})
            except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
                results.append({'registration': registration, 'mapping': mapping, 'error':str(error)})
    observations = [p.get('observe_actual',{}).get('coords') for p in samples['points'].values()]
    valid_observations = [p[:3] for p in observations if vector(p,6)]
    return {'samples_key': digest(samples), 'candidates': results,
            'observe_xyz_span_mm': np.ptp(valid_observations,axis=0).tolist() if valid_observations else None,
            'tool_offset_compensated': False,
            'notice': '仅离线对照；none不补偿相机移动。验证点不参与拟合或选型。'
                      '这些验证点已用于开发诊断，最终还需要新位置实测。'
                      '未测量吸嘴工具偏移，不用这九点的残差反推并宣称补偿成功。'}


def predict(model, scene):
    method = model.get('registration_method', 'projective') if model.get('format_version',1) == 2 else 'projective'
    registered, residual = registered_scene(model['reference_scene'], scene, method)
    xy = project(model['matrix'], registered['pixel'])
    # 不以超出采样区增加执行停止门槛；调用者明确显示这是未验证外推。
    return xy, {'inside_calibration': within_hull(registered['pixel'], model['pixel_hull']),
                'registration_error_px': residual}
