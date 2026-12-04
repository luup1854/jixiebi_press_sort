#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按钮流程吸附版：HSV和三个位置集中保存；默认仅预览。

--approach-only 上方验证；--execute 循环识别、吸取、固定位置放置并返回；无目标等待，q退出。
--execute --once 只搬运一次后保持预览。
--return-only 仅回观察位；--version 仅查看程序版本，不连接设备。
默认使用旧版v2，忽略多点模型；--calibrated 才显式使用已通过验证的多点模型。
原按钮项目完整保留在原文件夹；本副本调用 reference/button_workflow_original 的视觉换算。
下方配置块由 hsv_picker.py / button_teach_positions.py 自动备份后更新。
"""

# BEGIN SAVED CONFIG
PORT = '/dev/ttyAMA0'
BAUD = 1000000
CAM_ID = '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0'
RED_LO_1 = [0, 158, 59]
RED_HI_1 = [10, 255, 255]
RED_LO_2 = [144, 158, 59]
RED_HI_2 = [179, 255, 255]
GREEN_LO = [22, 50, 14]
GREEN_HI = [107, 255, 198]
green_place_ANGLES = None
green_place_COORDS = None
green_place_FRAME_STATE = None
MIN_AREA = 150
MARKER_REAL_DIST = None
SPEED = 10
LIFT_MM = 30.0
WORKSPACE_MIN_MM = [-281.45, -281.45, -70.0]
WORKSPACE_MAX_MM = [281.45, 281.45, 412.67]
observion_ANGLES = None
observion_COORDS = None
approach_ANGLES = None
approach_COORDS = None
place_ANGLES = None
place_COORDS = None
observion_VISION = None
TEACH_FRAME_STATE = None
TEACH_VISION_KEY = None
# END SAVED CONFIG


if __name__ == '__main__':
    from cube_pick.button_workflow import run_with_log
    run_with_log()
