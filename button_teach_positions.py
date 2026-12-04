#!/usr/bin/env python3
"""与按钮位置记录命令一致，记录观察位、吸附位、放置位并自动写入本目录主文件。"""
from cube_pick.button_workflow import teach, run_with_log

if __name__ == '__main__':
    run_with_log(teach)
