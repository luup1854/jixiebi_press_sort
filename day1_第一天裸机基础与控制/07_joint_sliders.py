#!/usr/bin/env python3
"""Day 1 - 实操 07：J1~J6 六轴实时滑块控制面板（拖动滑块，机械臂实时跟着动）。

用法（需要桌面/VNC 环境）：
  DISPLAY=:0 python3 07_joint_sliders.py
"""
import time
import tkinter as tk

from pymycobot.mycobot280 import MyCobot280

PORT = '/dev/ttyAMA0'
BAUD = 1000000
MOVE_SPEED = 45       # 滑块拖动时的跟随速度（0~100）
SEND_INTERVAL = 0.10  # 节流周期（秒），避免拖动滑块时刷爆串口
READ_INTERVAL = 0.35  # 读取实际角度与坐标的刷新周期（秒）

# 每个关节：(关节名, 中文说明, 最小角度, 最大角度)
JOINTS = [
    ('J1', '底座左右旋转', -160, 160),
    ('J2', '肩部前后摆动', -160, 160),
    ('J3', '肘部上下折弯', -160, 160),
    ('J4', '腕部前后俯仰', -160, 160),
    ('J5', '腕部左右偏摆', -160, 160),
    ('J6', '末端法兰自转', -170, 170),
]


def read_initial_angles(mc):
    """启动时先读取机械臂当前真实角度，避免打开窗口时突然跳动。"""
    for _ in range(10):
        angles = mc.get_angles()
        if isinstance(angles, list) and len(angles) == 6:
            return [int(round(a)) for a in angles]
        time.sleep(0.1)
    return [0, 0, 0, 0, 0, 0]


class JointSliderApp:
    def __init__(self, root, mc):
        self.root = root
        self.mc = mc
        self.root.title('myCobot 280 Pi - J1~J6 六轴实时滑块控制面板')
        self.root.resizable(False, False)

        init_angles = read_initial_angles(mc)
        # 裁剪到滑块允许的安全区间
        self.last_sent = [
            max(lo, min(hi, a))
            for a, (_, _, lo, hi) in zip(init_angles, JOINTS)
        ]
        self.last_send_t = 0.0
        self.last_read_t = 0.0

        self.vars = []
        self.target_labels = []
        self.actual_labels = []

        header = tk.Label(
            root,
            text='拖动任意滑块，机械臂对应关节实时跟随运动（安全速度 {}）'.format(MOVE_SPEED),
            font=('Sans', 11, 'bold'),
            pady=8,
        )
        header.grid(row=0, column=0, columnspan=4, padx=12)

        # J1 ~ J6 共 6 行，每行一个滑块
        for i, (name, desc, lo, hi) in enumerate(JOINTS):
            row = i + 1
            tk.Label(
                root,
                text='{} {}'.format(name, desc),
                font=('Sans', 10, 'bold'),
                width=16,
                anchor='w',
            ).grid(row=row, column=0, padx=(12, 6), pady=6)

            var = tk.IntVar(value=self.last_sent[i])
            self.vars.append(var)

            slider = tk.Scale(
                root,
                from_=lo,
                to=hi,
                orient=tk.HORIZONTAL,
                length=360,
                resolution=1,
                showvalue=False,
                variable=var,
            )
            slider.grid(row=row, column=1, padx=4, pady=4)

            t_lbl = tk.Label(
                root,
                text='目标 {:+4d}°'.format(self.last_sent[i]),
                font=('Monospace', 10),
                width=11,
                anchor='e',
            )
            t_lbl.grid(row=row, column=2, padx=4)
            self.target_labels.append(t_lbl)

            a_lbl = tk.Label(
                root,
                text='实际 {:+6.1f}°'.format(float(self.last_sent[i])),
                font=('Monospace', 10),
                fg='#1f6feb',
                width=13,
                anchor='e',
            )
            a_lbl.grid(row=row, column=3, padx=(4, 12))
            self.actual_labels.append(a_lbl)

        # 实时基座坐标显示（让学生观察动关节时 XYZ/RPY 的联动变化）
        self.coord_var = tk.StringVar(value='当前末端坐标 [X, Y, Z, Rx, Ry, Rz]：读取中...')
        tk.Label(
            root,
            textvariable=self.coord_var,
            font=('Monospace', 10),
            fg='#333333',
            pady=8,
        ).grid(row=7, column=0, columnspan=4, padx=12)

        # 底部常用控制按钮
        btn_frame = tk.Frame(root, pady=8)
        btn_frame.grid(row=8, column=0, columnspan=4)

        tk.Button(
            btn_frame, text='一键归零 [0,0,0,0,0,0]', width=20,
            command=self.go_zero, bg='#e6f4ea',
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_frame, text='同步滑块到真实角度', width=18,
            command=self.sync_from_robot,
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_frame, text='急停 STOP', width=12,
            command=self.emergency_stop, bg='#fce8e6', fg='#c5221f',
        ).pack(side=tk.LEFT, padx=6)

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)
        self.root.after(80, self.loop_tick)

    def current_targets(self):
        return [int(v.get()) for v in self.vars]

    def go_zero(self):
        for v in self.vars:
            v.set(0)
        self.last_sent = [0, 0, 0, 0, 0, 0]
        self.last_send_t = time.monotonic()
        self.mc.set_color(0, 200, 255)
        self.mc.send_angles(self.last_sent, 30)

    def sync_from_robot(self):
        angles = read_initial_angles(self.mc)
        synced = [
            max(lo, min(hi, a))
            for a, (_, _, lo, hi) in zip(angles, JOINTS)
        ]
        for v, val in zip(self.vars, synced):
            v.set(val)
        self.last_sent = list(synced)

    def emergency_stop(self):
        self.mc.stop()
        self.mc.set_color(255, 60, 0)
        self.sync_from_robot()

    def loop_tick(self):
        now = time.monotonic()
        targets = self.current_targets()

        # 更新目标角度文字
        for i, val in enumerate(targets):
            self.target_labels[i].config(text='目标 {:+4d}°'.format(val))

        # 只要滑块值有变化，按节流周期下发给机械臂（实时跟随不卡串口）
        sent_this_tick = False
        if targets != self.last_sent and (now - self.last_send_t) >= SEND_INTERVAL:
            self.mc.send_angles(targets, MOVE_SPEED)
            self.last_sent = list(targets)
            self.last_send_t = now
            sent_this_tick = True

        # 空闲周期刷新实际关节角与 XYZ 坐标反馈
        if not sent_this_tick and (now - self.last_read_t) >= READ_INTERVAL:
            self.last_read_t = now
            angles = self.mc.get_angles()
            if isinstance(angles, list) and len(angles) == 6:
                for i, ang in enumerate(angles):
                    self.actual_labels[i].config(text='实际 {:+6.1f}°'.format(ang))
            coords = self.mc.get_coords()
            if isinstance(coords, list) and len(coords) == 6:
                self.coord_var.set(
                    '末端坐标 XYZ=({:.1f}, {:.1f}, {:.1f}) mm  RPY=({:.1f}, {:.1f}, {:.1f})°'.format(
                        coords[0], coords[1], coords[2], coords[3], coords[4], coords[5]
                    )
                )

        self.root.after(50, self.loop_tick)

    def on_close(self):
        try:
            self.mc.stop()
        finally:
            self.root.destroy()


def main():
    mc = MyCobot280(PORT, BAUD)
    try:
        mc.set_color(0, 255, 120)
        root = tk.Tk()
        JointSliderApp(root, mc)
        root.mainloop()
    except KeyboardInterrupt:
        mc.stop()
    finally:
        mc.close()


if __name__ == '__main__':
    main()
