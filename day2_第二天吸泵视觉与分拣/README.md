# Day 2：吸泵装配、HSV 四色取色、视觉按压与红块自由分拣实操手册

本目录包含**第二天（8 小时）全部实操代码**（装配吸泵 + USB 摄像头），明天聚焦跑通**红块自由移动入红仓**（四仓库分拣留到第四天结业考核），并直接采用已真机验证的 `stage2_red_*` 三件套（仅放大了显示窗口至 `896×672`，底层算法与安全保护一字未动）。

> **安全提醒**：
> - 松电前务必双手扶稳前臂与末端；
> - 吸泵采用低电平有效（`BCM20`=吸泵，`BCM21`=泄气阀），异常吸住不放可随时跑 `--stop-pump`；
> - 涉及 OpenCV 弹窗的命令在 VNC 终端下统一加 `DISPLAY=:0`。

进入第二天目录：
```bash
cd '/home/er/Desktop/能源比赛内容/讲课按压和分拣/day2_第二天吸泵视觉与分拣'
export PYTHONDONTWRITEBYTECODE=1
```

| 模块 | 脚本 | 课堂实操内容 | 常用运行命令 |
| --- | --- | --- | --- |
| 01 | `01_pump_test.py` | **外设体检①**：树莓派 `BCM20/21` 真空吸泵吸气与泄气阀放料测试 | `python3 01_pump_test.py` <br> `python3 01_pump_test.py --stop` |
| 02 | `02_camera_preview.py` | **外设体检②**：USB 摄像头实时预览 + AprilTag 标签识别检测 | `DISPLAY=:0 python3 02_camera_preview.py` |
| 03 | `03_fixed_pick_teach.py` | **定点吸泵（示教）**：开预览记观察位 + 吸取位 + 仓库放置位 | `DISPLAY=:0 python3 03_fixed_pick_teach.py` |
| 04 | `04_fixed_pick_run.py` | **定点吸泵（执行）**：自动锁定 → 观察位 → 吸取 → 观察位 → 放料 → 观察位 | `python3 04_fixed_pick_run.py --no-pump` <br> `python3 04_fixed_pick_run.py` |
| 05 | `05_hsv_4color_picker.py` | **HSV 四色取色（免键盘滑块版）**：实时鼠标框选 ROI + 经典三窗口滑块调红/绿/蓝/黄 4 色 + 实时四色检测 | `DISPLAY=:0 python3 05_hsv_4color_picker.py` <br> `DISPLAY=:0 python3 05_hsv_4color_picker.py --test` |
| 06 | `06_vision_button_press.py` | **视觉识别颜色按压按钮**：2 点快捷标定 + 上方验证 + 挪动按钮自动跟随按压 | `DISPLAY=:0 python3 06_vision_button_press.py --teach --color red` <br> `DISPLAY=:0 python3 06_vision_button_press.py --hover --color red` <br> `DISPLAY=:0 python3 06_vision_button_press.py --color red` |
| 红块分拣 | `stage2_red_setup.py` <br> `stage2_red_run.py` <br> `stage2_red_common.py` | **红块自由移动吸泵入红仓**（已放大显示窗至 `896×672`，含 AprilTag 8 角点配准 + 5 点标定 + 断点续采 `--resume` + 全局偏置 `--set-offset DX DY DZ`） | `DISPLAY=:0 python3 stage2_red_setup.py` <br> `DISPLAY=:0 python3 stage2_red_run.py --hover` <br> `python3 stage2_red_run.py --set-offset 3 0 0` <br> `DISPLAY=:0 python3 stage2_red_run.py` |
