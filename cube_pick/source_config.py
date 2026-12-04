"""对本项目专用配置块做字面量读写；不导入或执行待修改的程序。"""
import ast
import fcntl
import os
from pathlib import Path
from datetime import datetime
from .settings import ROOT

SOURCE = ROOT / 'button_standalone_auto.py'
BEGIN, END = '# BEGIN SAVED CONFIG', '# END SAVED CONFIG'


def split_source(path):
    text = Path(path).read_text(encoding='utf-8')
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError('程序配置块标记缺失或重复，拒绝自动改写')
    before, rest = text.split(BEGIN)
    block, after = rest.split(END)
    return text, before, block, after


def load_source(path=SOURCE):
    _, _, block, _ = split_source(path)
    values = {}
    for node in ast.parse(block).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise ValueError('配置块只能包含单变量字面量赋值')
        name = node.targets[0].id
        if name in values:
            raise ValueError('配置项重复：'+name)
        values[name] = ast.literal_eval(node.value)
    return values


def save_source(changes, path=SOURCE):
    path = Path(path)
    with path.with_suffix('.edit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old, before, _, after = split_source(path)
        values = load_source(path)
        if set(changes)-set(values):
            raise ValueError('未知配置项，未改写程序')
        values.update(changes)
        block = '\n' + '\n'.join('{} = {!r}'.format(k, v) for k, v in values.items()) + '\n'
        new = before + BEGIN + block + END + after
        ast.parse(new)
        backup = path.with_name(path.name + '.' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.bak')
        with backup.open('x', encoding='utf-8') as f:
            f.write(old)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(new, encoding='utf-8')
        os.replace(str(tmp), str(path))
        return backup


def hsv_changes(lo, hi):
    lo, hi = [int(x) for x in lo], [int(x) for x in hi]
    lo[0], hi[0] = min(lo[0], 179), min(hi[0], 179)
    if any(not 0 <= a <= b <= 255 for a, b in zip(lo[1:], hi[1:])):
        raise ValueError('S、V下限不能大于上限')
    if lo[0] > hi[0]:
        a, b, c, d = [0]+lo[1:], hi, lo, [179]+hi[1:]
    else:
        # 单段取色时第二段重复第一段，OR掩膜完全一致，不添加未选中的颜色。
        a, b, c, d = lo, hi, lo, hi
    return dict(RED_LO_1=a, RED_HI_1=b, RED_LO_2=c, RED_HI_2=d)
