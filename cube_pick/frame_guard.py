"""只读取并检查机械臂的坐标系；不改变机械臂设置。"""
import math


def _validate(state):
    if not isinstance(state, dict):
        raise ValueError('示教记录缺少坐标系设置，请重新示教。')
    for key, label in [('reference_frame', '基坐标系'), ('end_type', '末端坐标系')]:
        if type(state.get(key)) is not int or state[key] not in (0, 1):
            raise ValueError(f'{label}读取失败或数值无效：{state.get(key)}')
    for key, label in [('tool_reference', '工具参考'), ('world_reference', '世界参考')]:
        value = state.get(key)
        if (not isinstance(value, (list, tuple)) or len(value) != 6 or
                not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                        for x in value)):
            raise ValueError(f'{label}读取失败或数值无效：{value}')
    return state


def read_frame_state(robot):
    """读取当前基坐标系、末端坐标系及工具/世界参考。"""
    try:
        state = {'reference_frame': robot.get_reference_frame(),
                 'end_type': robot.get_end_type(),
                 'tool_reference': robot.get_tool_reference(),
                 'world_reference': robot.get_world_reference()}
    except Exception as error:
        raise RuntimeError(f'无法读取机械臂坐标系设置：{error}') from error
    _validate(state)
    state['tool_reference'] = list(state['tool_reference'])
    state['world_reference'] = list(state['world_reference'])
    return state


def compare_frame_state(expected, actual):
    """不同或无效时报错；不会设置坐标系。"""
    _validate(expected)
    _validate(actual)
    for key, label in [('reference_frame', '基坐标系'), ('end_type', '末端坐标系'),
                       ('tool_reference', '工具参考'), ('world_reference', '世界参考')]:
        if expected[key] != actual[key]:
            raise ValueError(f'{label}与示教记录不一致：记录={expected[key]}，当前={actual[key]}；请核对设置或重新示教。')
    return True
