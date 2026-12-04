"""统一配置；缺失的现场参数不得猜测为可执行坐标。"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def vector(value, length):
    return (isinstance(value, (list, tuple)) and len(value) == length and
            all(type(x) in (int, float) and math.isfinite(x) for x in value))


def angle_error(a, b):
    return max(abs((x-y+180) % 360-180) for x, y in zip(a, b))


def vision_key(cfg):
    return digest(cfg['vision'])


def load_config():
    cfg = read_json(ROOT / 'config.json')
    v = cfg['vision']
    if type(v['camera']) is not int or v['camera'] < 0:
        raise ValueError('相机编号无效')
    if len(v['red_ranges']) < 1:
        raise ValueError('至少填写一段 HSV')
    for lo, hi in v['red_ranges']:
        if not vector(lo, 3) or not vector(hi, 3) or any(not 0 <= a <= b <= m for a, b, m in zip(lo, hi, (179, 255, 255))):
            raise ValueError('HSV 每段必须满足下限≤上限，跨零请拆成两段')
    if type(v['min_area']) not in (int, float) or not math.isfinite(v['min_area']) or v['min_area'] <= 0:
        raise ValueError('min_area 必须大于零')
    return cfg
