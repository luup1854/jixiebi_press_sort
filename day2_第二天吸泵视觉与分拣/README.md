# Day 2：吸泵装配、HSV 四色识别、视觉按压与四色分拣入库实操手册

本目录包含**第二天（8 小时）全部实操代码**（装配吸泵 + USB 摄像头），按课堂递进顺序统一编号为 `01`～`08`，全部放在同一文件夹内，不修改根目录原有的 `fixed_pick_*` 和 `stage2_red_*` 阶段备份代码。

> **安全提醒**：
> - 松电前务必双手扶稳前臂与末端；
> - 吸泵采用低电平有效（`BCM20`=吸泵，`BCM21`=泄气阀），异常吸住不放可随时跑 `--stop-pump`；
> - 涉及 OpenCV 弹窗的命令在 VNC 终端下统一加 `DISPLAY=:0`。

进入第二天目录：
```bash
cd '/home/er/Desktop/能源比赛内容/讲课按压和分拣/day2_第二天吸泵视觉与分拣'
export PYTHONDONTWRITEBYTECODE=1
```

| 序号 | 脚本 | 课堂实操内容 | 常用运行命令 |
| --- | --- | --- | --- |
| 01 | `01_pump_test.py` | **外设体检①**：树莓派 `BCM20/21` 真空吸泵吸气与泄气阀放料测试 | `python3 01_pump_test.py` <br> `python3 01_pump_test.py --stop` |
| 02 | `02_camera_preview.py` | **外设体检②**：USB 摄像头实时预览 + `DICT_APRILTAG_36h11` 标签识别检测 | `DISPLAY=:0 python3 02_camera_preview.py` |
| 03 | `03_fixed_pick_teach.py` | **定点吸泵（示教）**：开预览记观察位 + 吸取位 + 仓库放置位 | `DISPLAY=:0 python3 03_fixed_pick_teach.py` |
| 04 | `04_fixed_pick_run.py` | **定点吸泵（执行）**：自动锁定 → 观察位 → 吸取 → 观察位 → 放料 → 观察位 | `python3 04_fixed_pick_run.py --no-pump` <br> `python3 04_fixed_pick_run.py` |
| 05 | `05_hsv_4color_picker.py` | **HSV 四色取色**：框选取料区 ROI + 交互取红/绿/蓝/黄 4 色 + 实时四色识别测试 | `DISPLAY=:0 python3 05_hsv_4color_picker.py` <br> `DISPLAY=:0 python3 05_hsv_4color_picker.py --test` |
| 06 | `06_vision_button_press.py` | **视觉识别颜色按压按钮**：2 点快捷标定 + 上方验证 + 挪动按钮自动跟随按压 | `DISPLAY=:0 python3 06_vision_button_press.py --teach --color red` <br> `DISPLAY=:0 python3 06_vision_button_press.py --hover --color red` <br> `DISPLAY=:0 python3 06_vision_button_press.py --color red` |
| 07 | `07_sort_4colors_setup.py` | **视觉分拣标定与仓库示教**：AprilTag 配准 + 仓库位示教 + 5 点平面标定（先红后四色，复用 5 点矩阵） | `DISPLAY=:0 python3 07_sort_4colors_setup.py --colors red` <br> `DISPLAY=:0 python3 07_sort_4colors_setup.py --add-bins green blue yellow` |
| 08 | `08_sort_4colors_run.py` | **自由移动视觉分拣入库**：支持预览、上方试走、单红块入红仓、偏置微调及四色四仓全自动连续分拣 | `DISPLAY=:0 python3 08_sort_4colors_run.py --hover --colors red` <br> `DISPLAY=:0 python3 08_sort_4colors_run.py --colors red` <br> `DISPLAY=:0 python3 08_sort_4colors_run.py` <br> `python3 08_sort_4colors_run.py --set-offset 4 0 0` |
