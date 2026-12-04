#!/usr/bin/env python3
# Day 2 - 实操 02：USB 摄像头实时预览 + AprilTag (36h11) 标签检测体检。
#
# 用法（需要 VNC / 桌面环境）：
#   DISPLAY=:0 python3 02_camera_preview.py
# 操作：
#   画面中按 s 保存截图到 camera_check.jpg，按 q 退出。
import pathlib  # 导入路径模块，用于保存截图文件

import cv2  # 导入 OpenCV 计算机视觉库
import numpy as np  # 导入 NumPy 数值计算库，用于处理角点坐标数组

# 优先使用按硬件 ID 固定的设备节点，避免插拔后 video0/video1 编号漂移
CAM_CANDIDATES = [
    '/dev/v4l/by-id/usb-Generic_USB_2.0_Camera_20220523-video-index0',
    0,
]


def open_camera():
    for src in CAM_CANDIDATES:
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)  # 使用 V4L2 后端打开摄像头
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # 设置画面宽度 640
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # 设置画面高度 480
            ok, frame = cap.read()  # 试读一帧确认画面有效
            if ok and frame is not None:
                print('已打开摄像头：{}（分辨率 {}x{}）'.format(src, frame.shape[1], frame.shape[0]))
                return cap
            cap.release()  # 若读帧失败则释放重试下一个
    raise RuntimeError('无法打开 USB 摄像头，请检查 USB 接口和 ls /dev/video*')


def detect_apriltags(frame):
    aruco = cv2.aruco  # 获取 OpenCV ArUco/AprilTag 子模块
    # 兼容 OpenCV 4.7+ 与旧版 4.6 的字典获取接口
    dictionary = (
        aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
        if hasattr(aruco, 'getPredefinedDictionary')
        else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11)
    )
    # 兼容新版 ArucoDetector 类与旧版 detectMarkers 函数
    if hasattr(aruco, 'ArucoDetector'):
        corners, ids, _ = aruco.ArucoDetector(dictionary, aruco.DetectorParameters()).detectMarkers(frame)
    else:
        corners, ids, _ = aruco.detectMarkers(frame, dictionary, parameters=aruco.DetectorParameters_create())

    tags = []  # 存放检测结果
    if ids is not None:
        for c, tid in zip(corners, ids.flatten().tolist()):  # 遍历每个检测到的标签
            pts = np.asarray(c[0], dtype=np.int32)  # 提取 4 个角点坐标
            cx, cy = pts.mean(axis=0)  # 计算标签中心像素坐标
            tags.append((tid, pts, (float(cx), float(cy))))
    return tags


def main():
    cap = open_camera()  # 打开 USB 摄像头
    win = 'Day2 Camera & AprilTag Preview (s=save, q=quit)'  # 预览窗口标题
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # 允许窗口自由缩放
    cv2.resizeWindow(win, 960, 720)  # 放大窗口至 960x720 方便演示观看
    save_path = pathlib.Path(__file__).resolve().parent / 'camera_check.jpg'  # 截图保存路径
    try:
        while True:
            ok, frame = cap.read()  # 读取一帧图像
            if not ok or frame is None:
                continue  # 丢帧时跳过本次循环
            view = frame.copy()  # 复制一份用于绘制叠加层，保留原图干净
            h, w = view.shape[:2]  # 获取图像高、宽

            # 绘制画面中心十字准星，方便检查相机安装是否居中
            cv2.line(view, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 220, 220), 1)
            cv2.line(view, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 220, 220), 1)

            tags = detect_apriltags(frame)  # 检测画面中的所有 AprilTag
            for tid, pts, (cx, cy) in tags:
                cv2.polylines(view, [pts], True, (255, 100, 0), 2)  # 用蓝框描出标签四边
                cv2.circle(view, (int(round(cx)), int(round(cy))), 4, (0, 255, 0), -1)  # 中心画绿点
                cv2.putText(
                    view, 'ID {} ({:.0f},{:.0f})'.format(tid, cx, cy),
                    (int(cx) - 45, int(cy) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2,
                )

            # 顶部状态栏显示当前识别到的所有标签 ID
            cv2.putText(
                view, 'Tags found: {} | Press s=save, q=quit'.format([t[0] for t in tags]),
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2,
            )
            cv2.imshow(win, view)  # 刷新显示窗口
            key = cv2.waitKey(30) & 0xFF  # 等待按键（30ms）
            if key == ord('q') or key == 27:  # 按 q 或 Esc 退出
                break
            if key == ord('s'):  # 按 s 保存当前原始画面截图
                cv2.imwrite(str(save_path), frame)
                print('已保存截图：{}'.format(save_path))
    finally:
        cap.release()  # 释放摄像头
        cv2.destroyAllWindows()  # 关闭所有 OpenCV 窗口


if __name__ == '__main__':
    main()  # 程序入口
