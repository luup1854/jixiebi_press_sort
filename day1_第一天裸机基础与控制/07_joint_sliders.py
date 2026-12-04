#!/usr/bin/env python3
# Day 1 - 实操 07：J1~J6 六轴实时滑块控制面板（拖动滑块，机械臂实时跟着动）。
#
# 用法（需要桌面/VNC 环境）：
#   DISPLAY=:0 python3 07_joint_sliders.py
import time  # 导入时间模块，用于控制串口下发节流与刷新周期
import tkinter as tk  # 导入 Python 标准 GUI 库 tkinter，用于绘制滑块控制窗口

from pymycobot.mycobot280 import MyCobot280  # 导入大象机器人 myCobot 280 控制类

PORT = '/dev/ttyAMA0'  # 树莓派硬件串口路径
BAUD = 1000000  # 280-Pi 版本固定串口波特率
MOVE_SPEED = 45       # 滑块拖动时的跟随速度（0~100）
SEND_INTERVAL = 0.10  # 串口下发节流周期（秒），约 10 Hz，避免拖动滑块时刷爆串口
READ_INTERVAL = 0.35  # 读取实际角度与坐标的刷新周期（秒）

# 定义 6 个关节的滑块配置：(关节名, 中文说明, 最小安全角度, 最大安全角度)
JOINTS = [
    ('J1', '底座左右旋转', -160, 160),  # J1 软限位 -165~+165，这里留 5° 余量
    ('J2', '肩部前后摆动', -160, 160),  # J2 软限位 -165~+165
    ('J3', '肘部上下折弯', -160, 160),  # J3 软限位 -165~+165
    ('J4', '腕部前后俯仰', -160, 160),  # J4 软限位 -165~+165
    ('J5', '腕部左右偏摆', -160, 160),  # J5 软限位 -165~+165
    ('J6', '末端法兰自转', -170, 170),  # J6 软限位 -175~+175
]


def read_initial_angles(mc):
    for _ in range(10):  # 最多重试 10 次，防止串口偶发无效反馈
        angles = mc.get_angles()  # 读取当前 6 轴角度
        if isinstance(angles, list) and len(angles) == 6:  # 确认返回的是长度为 6 的有效列表
            return [int(round(a)) for a in angles]  # 四舍五入转为整数，匹配滑块刻度
        time.sleep(0.1)  # 短暂等待后重试
    return [0, 0, 0, 0, 0, 0]  # 若多次读取失败，则兜底返回全零


class JointSliderApp:

    def __init__(self, root, mc):
        self.root = root  # 保存 tkinter 主窗口对象
        self.mc = mc  # 保存机械臂控制对象
        self.root.title('myCobot 280 Pi - J1~J6 六轴实时滑块控制面板')  # 设置窗口标题
        self.root.resizable(False, False)  # 禁止缩放窗口，保持排版整齐

        init_angles = read_initial_angles(mc)  # 读取机械臂当前真实角度
        # 将初始角度裁剪到滑块允许的安全区间 [lo, hi] 内
        self.last_sent = [
            max(lo, min(hi, a))
            for a, (_, _, lo, hi) in zip(init_angles, JOINTS)
        ]
        self.last_send_t = 0.0  # 记录上一次下发运动指令的时间戳
        self.last_read_t = 0.0  # 记录上一次读取真实反馈的时间戳

        self.vars = []  # 存放 6 个滑块绑定的 IntVar 变量
        self.target_labels = []  # 存放 6 个显示目标角度的 Label 控件
        self.actual_labels = []  # 存放 6 个显示实际反馈角度的 Label 控件

        # 顶部提示栏
        header = tk.Label(
            root,
            text='拖动任意滑块，机械臂对应关节实时跟随运动（安全速度 {}）'.format(MOVE_SPEED),
            font=('Sans', 11, 'bold'),
            pady=8,
        )
        header.grid(row=0, column=0, columnspan=4, padx=12)  # 跨 4 列居中放置

        # 循环创建 J1 ~ J6 共 6 行控件，每行包含：名称 + 滑块 + 目标角度 + 实际角度
        for i, (name, desc, lo, hi) in enumerate(JOINTS):
            row = i + 1  # 第 0 行是标题，关节从第 1 行开始
            tk.Label(
                root,
                text='{} {}'.format(name, desc),
                font=('Sans', 10, 'bold'),
                width=16,
                anchor='w',
            ).grid(row=row, column=0, padx=(12, 6), pady=6)  # 第 0 列：关节名称

            var = tk.IntVar(value=self.last_sent[i])  # 创建整数变量并初始化为当前真实角度
            self.vars.append(var)  # 存入列表

            slider = tk.Scale(
                root,
                from_=lo,            # 滑块最小值
                to=hi,               # 滑块最大值
                orient=tk.HORIZONTAL,# 水平方向滑块
                length=360,          # 滑块像素长度
                resolution=1,        # 步进精度为 1°
                showvalue=False,     # 不在滑块上方重复显示数字（右侧已有专门标签）
                variable=var,        # 绑定变量
            )
            slider.grid(row=row, column=1, padx=4, pady=4)  # 第 1 列：滑块

            t_lbl = tk.Label(
                root,
                text='目标 {:+4d}°'.format(self.last_sent[i]),
                font=('Monospace', 10),
                width=11,
                anchor='e',
            )
            t_lbl.grid(row=row, column=2, padx=4)  # 第 2 列：目标角度文字
            self.target_labels.append(t_lbl)

            a_lbl = tk.Label(
                root,
                text='实际 {:+6.1f}°'.format(float(self.last_sent[i])),
                font=('Monospace', 10),
                fg='#1f6feb',  # 蓝色字体区分“实际反馈”与“目标值”
                width=13,
                anchor='e',
            )
            a_lbl.grid(row=row, column=3, padx=(4, 12))  # 第 3 列：实际反馈角度
            self.actual_labels.append(a_lbl)

        # 底部实时基座坐标显示（让学生观察动关节时 XYZ/RPY 的联动变化）
        self.coord_var = tk.StringVar(value='当前末端坐标 [X, Y, Z, Rx, Ry, Rz]：读取中...')
        tk.Label(
            root,
            textvariable=self.coord_var,
            font=('Monospace', 10),
            fg='#333333',
            pady=8,
        ).grid(row=7, column=0, columnspan=4, padx=12)

        # 底部常用控制按钮栏
        btn_frame = tk.Frame(root, pady=8)
        btn_frame.grid(row=8, column=0, columnspan=4)

        tk.Button(
            btn_frame, text='一键归零 [0,0,0,0,0,0]', width=20,
            command=self.go_zero, bg='#e6f4ea',  # 淡绿色按钮：一键回零
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_frame, text='同步滑块到真实角度', width=18,
            command=self.sync_from_robot,  # 手动把滑块对齐到机械臂当前实际角度
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_frame, text='急停 STOP', width=12,
            command=self.emergency_stop, bg='#fce8e6', fg='#c5221f',  # 红色按钮：立刻急停
        ).pack(side=tk.LEFT, padx=6)

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)  # 绑定窗口关闭事件
        self.root.after(80, self.loop_tick)  # 80 毫秒后启动主定时器循环

    def current_targets(self):
        return [int(v.get()) for v in self.vars]

    def go_zero(self):
        for v in self.vars:
            v.set(0)  # 所有滑块归 0
        self.last_sent = [0, 0, 0, 0, 0, 0]  # 更新最近一次下发记录
        self.last_send_t = time.monotonic()  # 更新时间戳
        self.mc.set_color(0, 200, 255)  # 亮青蓝灯表示归零运动中
        self.mc.send_angles(self.last_sent, 30)  # 下发归零指令

    def sync_from_robot(self):
        angles = read_initial_angles(self.mc)  # 读取真实角度
        synced = [
            max(lo, min(hi, a))
            for a, (_, _, lo, hi) in zip(angles, JOINTS)
        ]
        for v, val in zip(self.vars, synced):
            v.set(val)  # 更新滑块变量
        self.last_sent = list(synced)  # 同步记录，避免触发额外下发

    def emergency_stop(self):
        self.mc.stop()  # 发送急停指令
        self.mc.set_color(255, 60, 0)  # 亮红橙灯提示急停
        self.sync_from_robot()  # 将滑块拉回急停后的实际位置

    def loop_tick(self):
        now = time.monotonic()  # 获取当前单调时钟时间
        targets = self.current_targets()  # 获取滑块当前值

        # 实时更新右侧目标角度文字
        for i, val in enumerate(targets):
            self.target_labels[i].config(text='目标 {:+4d}°'.format(val))

        # 只要滑块值有变化且距离上次发送超过节流间隔，才下发给机械臂
        sent_this_tick = False
        if targets != self.last_sent and (now - self.last_send_t) >= SEND_INTERVAL:
            self.mc.send_angles(targets, MOVE_SPEED)  # 下发 6 轴目标角度
            self.last_sent = list(targets)  # 记录本次发送的目标
            self.last_send_t = now  # 记录发送时间
            sent_this_tick = True

        # 在未发送指令的空闲周期，定时读取真实关节角与末端坐标刷新界面
        if not sent_this_tick and (now - self.last_read_t) >= READ_INTERVAL:
            self.last_read_t = now
            angles = self.mc.get_angles()  # 读取实际角度
            if isinstance(angles, list) and len(angles) == 6:
                for i, ang in enumerate(angles):
                    self.actual_labels[i].config(text='实际 {:+6.1f}°'.format(ang))
            coords = self.mc.get_coords()  # 读取实际末端坐标
            if isinstance(coords, list) and len(coords) == 6:
                self.coord_var.set(
                    '末端坐标 XYZ=({:.1f}, {:.1f}, {:.1f}) mm  RPY=({:.1f}, {:.1f}, {:.1f})°'.format(
                        coords[0], coords[1], coords[2], coords[3], coords[4], coords[5]
                    )
                )

        self.root.after(50, self.loop_tick)  # 50 毫秒后再次调度自身

    def on_close(self):
        try:
            self.mc.stop()  # 安全停机
        finally:
            self.root.destroy()  # 销毁 tkinter 窗口


def main():
    mc = MyCobot280(PORT, BAUD)  # 建立机械臂串口连接
    try:
        mc.set_color(0, 255, 120)  # 亮绿灯表示滑块面板已就绪
        root = tk.Tk()  # 创建 tkinter 主窗口
        JointSliderApp(root, mc)  # 初始化滑块控制界面
        root.mainloop()  # 进入 GUI 事件主循环（阻塞直到窗口关闭）
    except KeyboardInterrupt:
        mc.stop()  # 终端按 Ctrl+C 时立刻急停
    finally:
        mc.close()  # 关闭串口释放资源


if __name__ == '__main__':
    main()  # 程序入口
