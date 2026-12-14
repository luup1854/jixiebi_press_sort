# Day 1：myCobot 280 Pi 裸机基础与运动控制实操手册

本目录包含**第一天（8 小时）全裸机实操代码**（尚未安装相机与吸泵），按课堂递进顺序统一编号为 `01`～`11`，每个脚本独立完整、带中文注释，可直接带学生边讲解、边敲代码、边真机运行。

> **安全提醒**：每次运行运动脚本前清空机械臂周围障碍；松电前务必双手扶稳前臂与末端；按 `Ctrl+C` 可随时软件中断，紧急情况直接关闭电源开关。

进入第一天目录：
```bash
cd '/home/er/Desktop/能源比赛内容/讲课按压和分拣/day1_第一天裸机基础与控制'
export PYTHONDONTWRITEBYTECODE=1
```

| 序号 | 脚本 | 课堂实操内容 | 运行命令 |
| --- | --- | --- | --- |
| 01 | `01_release_servos.py` | 释放全部舵机（松电，默认无阻尼，亮黄灯；可加 `--damped` 对比带阻尼） | `python3 01_release_servos.py` <br> `python3 01_release_servos.py --damped` |
| 02 | `02_focus_servos.py` | 使能全部舵机（锁定当前位置，不回零，亮绿灯并打印角度/坐标） | `python3 02_focus_servos.py` |
| 03 | `03_check_env.py` | 远程连接后的系统与串口体检（只读不动） | `python3 03_check_env.py` |
| 04 | `04_rgb_led.py` | 末端 Atom RGB 灯板：七彩流水 + 红蓝闪烁 + 红色心跳呼吸灯 | `python3 04_rgb_led.py` |
| 05 | `05_go_zero_and_read.py` | 安全归零 `[0,0,0,0,0,0]` 并打印角度/坐标；加 `--drag` 松电手掰实时观察 J1～J6 | `python3 05_go_zero_and_read.py` <br> `python3 05_go_zero_and_read.py --drag` |
| 06 | `06_single_joint.py` | 单关节运动 `send_angle`：逐个演示 J1～J6 往返并同步变色 | `python3 06_single_joint.py` |
| 07 | `07_joint_sliders.py` | **J1～J6 六轴实时滑块控制面板**（拖动滑块机械臂实时跟着动，并同步显示真实角度与 XYZ 坐标） | `DISPLAY=:0 python3 07_joint_sliders.py` |
| 08 | `08_xyz_axes_and_heart.py` | 基座 XYZ 三轴方向肉眼实测（+X/+Y/+Z）+ 亮粉红灯空中画爱心 | `python3 08_xyz_axes_and_heart.py` <br> `python3 08_xyz_axes_and_heart.py --heart` |
| 09 | `09_wave_and_dance.py` | 多关节协同招手、点头致意 + 快节奏灯光机械臂跳舞（可让学生改动作列表自编舞蹈） | `python3 09_wave_and_dance.py` <br> `python3 09_wave_and_dance.py --wave` <br> `python3 09_wave_and_dance.py --dance` |
| 10 | `10_button_press_teach.py` | 无视觉定点模仿按按钮 —— 示教命令（扶稳松电，按 Enter 记待机位与按钮按下位） | `python3 10_button_press_teach.py` <br> `python3 10_button_press_teach.py --two-buttons` |
| 11 | `11_button_press_run.py` | 无视觉定点模仿按按钮 —— 执行命令（自动锁定 → 待机位 → 上方 `+30 mm` → 低速按下亮绿灯 → 抬起 → 回待机位） | `python3 11_button_press_run.py` <br> `python3 11_button_press_run.py --repeat 2` |
