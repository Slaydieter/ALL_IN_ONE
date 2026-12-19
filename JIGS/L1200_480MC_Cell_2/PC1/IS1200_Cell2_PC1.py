import json
import image_transfer
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from datetime import datetime, time as dt_time, timedelta
from queue import Empty
from tkinter import messagebox, ttk

import cv2
import numpy as np
import serial
import torch
from PIL import Image, ImageTk
from ReadBarcode import ScanHome
from comgrab3 import enumerate_cameras
from patchcore.models.patchcore224 import PatchCore
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))

from inspection_statistics import (
    APPROVAL_REASONS,
    DATABASE_PATH,
    ShiftSchedule,
    approve_ng_check_to_ok,
    create_inspection_check,
    confirm_ng_check,
    cleanup_ng_events_retention,
    ERROR_ARCHIVE_RETENTION_DAYS,
    get_recent_production_dates,
    init_statistics_database,
    insert_ng_events,
    query_approvable_ng_checks,
    query_current_shift_summary,
    query_statistics_checks,
    update_final_status,
)

os.environ["OV_CACHE_DIR"] = "./ov_cache"
os.environ["OV_CPU_BIND_THREAD"] = "YES"
os.environ["OV_CPU_THREADS_NUM"] = "8"
os.environ["OV_HINT_NUM_REQUESTS"] = "1"
os.environ["OV_ENABLE_PROFILING"] = "NO"

# ========================= MARKET CONFIG =========================
MARKET_1200_FAX = "1200_CO_FAX"
MARKET_1200_NO_FAX = "1200_KHONG_FAX"
MARKET_1199 = "1199"
VALID_MARKETS = (MARKET_1200_FAX, MARKET_1200_NO_FAX, MARKET_1199)
DEFAULT_MARKET = MARKET_1200_NO_FAX
MARKET_DISPLAY = {
    MARKET_1200_FAX: "1200_Có Fax",
    MARKET_1200_NO_FAX: "1200_Không Fax",
    MARKET_1199: "1199",
}
MARKET_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "market_state.json")

# CAM18_VT2: nhóm POINT đang dùng model_CAM18VT2_8 riêng trong code hiện tại.
# Đây là nhóm được bật riêng cho thị trường 1200_Có_Fax.
FAX_ONLY_CAM18_VT2_POINTS = {50}

# CAM11_VT2: điền các POINT cần bỏ ở thị trường 1199 vào set này.
# Chưa có danh sách POINT cụ thể trong các file người dùng cung cấp nên KHÔNG đoán.
MARKET_1199_DISABLED_CAM11_VT2_POINTS = set()
# ================================================================

# ====================== NG RFID CONFIRM CONFIG ======================
# Danh sach user dung chung voi chuong trinh IS1200_UserManagement.
# File JSON co cau truc: {"users": [{"card_id": "...", "name": "..."}, ...]}
NG_CONFIRM_USER_FILE = r"\\10.0.114.11\mip\New_member\XuanTruong\8_du_lieu_quet_the\INSIDE\L1200.json"
NG_CONFIRM_CARD_DEBOUNCE_SEC = 1.0
# ==================================================================


class ResultCheck(tk.Frame):
    def __init__(self, parent, pm_mode):
        super().__init__(parent)
        self.parent = parent
        self.pm_mode = pm_mode
        self.grid(sticky="nsew")
        self.configure_grid()
        self.create_widgets()

    def configure_grid(self):
        for i in range(4):
            self.rowconfigure(i, minsize=10 if i % 2 == 0 else 100, weight=1)
        for j in range(4):
            size = 500 if j == 0 else 100 if j < 3 else 200
            self.columnconfigure(j, minsize=size, weight=1)

    def create_widgets(self):
        self.label_image_1 = tk.Label(
            self, text="SẴN SÀNG\nBẮT ĐẦU CHẠY.", font=("Arial", 50),
            fg='blue', borderwidth=1, relief='solid'
        )
        self.label_image_1.grid(row=0, column=0, rowspan=4, columnspan=3, sticky=tk.NSEW)

        self.label1 = tk.Label(self, text="RESULT", font=("Arial Bold", 15),
                               borderwidth=1, relief='solid', bg='yellow')
        self.label1.grid(row=0, column=3, sticky=tk.NSEW)

        self.label2 = tk.Label(self, text="None", font=("Arial", 50), bg='orange')
        self.label2.grid(row=1, column=3, sticky=tk.NSEW)

        self.label3 = tk.Label(self, text="XEM MÀN HÌNH / LỖI NG", font=("Arial Bold", 13),
                               borderwidth=1, relief='solid', bg='yellow')
        self.label3.grid(row=2, column=3, sticky=tk.NSEW)

        # Nút PC1/PC2/PC3 giữ cố định như L1200; bên dưới vẫn giữ danh sách TAG lỗi.
        self.side_frame = tk.Frame(self, bd=1, relief='solid')
        self.side_frame.grid(row=3, column=3, sticky=tk.NSEW)
        self.side_frame.columnconfigure(0, weight=1)
        for r in range(4):
            self.side_frame.rowconfigure(r, weight=0 if r < 3 else 1)

        view_btn_style = {
            'font': ('Arial Bold', 12, 'bold'), 'fg': 'white',
            'activeforeground': 'white', 'bd': 2, 'relief': 'raised',
            'cursor': 'hand2', 'height': 1
        }
        self.btn_view_pc1 = tk.Button(
            self.side_frame, text='PC1', bg='#2980b9', activebackground='#3498db',
            command=self.parent.show_view_pc1, **view_btn_style
        )
        self.btn_view_pc1.grid(row=0, column=0, sticky=tk.NSEW, padx=3, pady=2)
        self.btn_view_pc2 = tk.Button(
            self.side_frame, text='PC2', bg='#8e44ad', activebackground='#9b59b6',
            command=self.parent.show_view_pc2, **view_btn_style
        )
        self.btn_view_pc2.grid(row=1, column=0, sticky=tk.NSEW, padx=3, pady=2)
        self.btn_view_pc3 = tk.Button(
            self.side_frame, text='PC3', bg='#16a085', activebackground='#1abc9c',
            command=self.parent.show_view_pc3, **view_btn_style
        )
        self.btn_view_pc3.grid(row=2, column=0, sticky=tk.NSEW, padx=3, pady=2)

        list_frame = tk.Frame(self.side_frame)
        list_frame.grid(row=3, column=0, sticky=tk.NSEW, padx=2, pady=2)
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)
        self.listNGbox = tk.Listbox(
            list_frame, selectmode=tk.SINGLE, bg='pink', borderwidth=1,
            relief='solid', height=6, selectbackground='red', exportselection=False,
            font=("Arial", 10)
        )
        self.listNGbox.grid(row=0, column=0, sticky=tk.NSEW)
        self.scroll = tk.Scrollbar(list_frame, orient=tk.VERTICAL, borderwidth=1, relief='solid')
        self.scroll.config(command=self.listNGbox.yview)
        self.listNGbox['yscrollcommand'] = self.scroll.set
        self.scroll.grid(row=0, column=1, sticky=tk.NS)


class StationInfor(tk.Frame):
    def __init__(self, parent, pm_mode):
        super().__init__(parent, bd=2, relief="groove")
        self.pm_mode = pm_mode
        self.grid()
        self.columnconfigure(0, minsize=150, weight=1)
        self.columnconfigure(1, minsize=100, weight=1)
        self.columnconfigure(2, minsize=100, weight=1)
        self.columnconfigure(3, minsize=100, weight=1)
        self.columnconfigure(4, minsize=150, weight=1)
        self.columnconfigure(5, minsize=150, weight=1)
        self.columnconfigure(6, minsize=150, weight=1)
        self.rowconfigure(0, minsize=50, weight=1)
        self.rowconfigure(1, minsize=50, weight=1)

        self.label_1 = tk.Label(self, text="Unit:", font=("Arial", 20), fg='orange')
        self.label_1.grid(column=0, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_4 = tk.Label(self, text="IS1200_Cell2_PC1", font=("bold", 20), fg='black')
        self.label_4.grid(column=1, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_2 = tk.Label(self, text="Body No:", font=("Arial", 17), fg='orange')
        self.label_2.grid(column=2, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_5 = tk.Label(self, text="None", font=("Arial", 20))
        self.label_5.grid(column=3, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_3 = tk.Label(self, text="Time check:", font=("Arial", 20), fg='orange')
        self.label_3.grid(column=0, row=1, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_6 = tk.Label(self, text="0", font=("Arial", 20))
        self.label_6.grid(column=1, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_20 = tk.Label(self, text="Checkpoint:", font=("Arial", 20), fg='orange')
        self.label_20.grid(column=2, row=1, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_7 = tk.Label(self, text="None", font=("Arial", 20))
        self.label_7.grid(column=3, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_8 = tk.Label(self, text="Q'ty OK", font=("Arial", 20), fg='orange')
        self.label_8.grid(column=4, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_11 = tk.Label(self, text="None", font=("Arial", 20))
        self.label_11.grid(column=4, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_9 = tk.Label(self, text="Q'ty NG", font=("Arial", 20), fg='red')
        self.label_9.grid(column=5, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_12 = tk.Label(self, text="None", font=("Arial", 20))
        self.label_12.grid(column=5, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_10 = tk.Label(self, text="Total Check", font=("Arial", 20), fg='orange')
        self.label_10.grid(column=6, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_13 = tk.Label(self, text="None", font=("Arial", 20), bd='12')
        self.label_13.grid(column=6, row=1, sticky=tk.N + tk.S + tk.E + tk.W)


class Buttom_frame(tk.Frame):
    def __init__(self, parent, pm_mode):
        super().__init__(parent, bd=5, relief="groove")
        self.grid()
        self.pm_mode = pm_mode
        self.selected_cam_button = None
        self.selected_cam_button_normal_bg = None
        self.selected_cam_button_normal_fg = None
        self.selected_cam_button_active_bg = None
        self.selected_cam_button_active_fg = None
        self.selected_cam_button_normal_relief = None
        for i in range(7):
            self.columnconfigure(i, minsize=10, weight=1)
        self.rowconfigure(0, minsize=10, weight=1)
        self.rowconfigure(1, minsize=10, weight=1)

        btn_style = {
            "fg": "yellow",
            "bg": "GREEN",  # xanh dịu
            "activebackground": "#27ae60",
            "activeforeground": "white",
            "width": 18,
            "height": 2,
            "bd": 2,
            "relief": "flat",
            "font": ("Times New Roman", 12, "bold"),
            "cursor": "hand2",
            "highlightthickness": 0,
            "takefocus": 0
        }

        self.CAM0_VT1 = tk.Button(self, text="CAM0_VT1", command=self.hienthiCAM0_VT1, **btn_style)
        self.CAM0_VT1.grid(column=0, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM1_VT1 = tk.Button(self, text="CAM1_VT1", command=self.hienthiCAM1_VT1, **btn_style)
        self.CAM1_VT1.grid(column=1, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM2_VT1 = tk.Button(self, text="CAM2_VT1", command=self.hienthiCAM2_VT1, **btn_style)
        self.CAM2_VT1.grid(column=2, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM3_VT1 = tk.Button(self, text="CAM3_VT1", command=self.hienthiCAM3_VT1, **btn_style)
        self.CAM3_VT1.grid(column=3, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM4_VT1 = tk.Button(self, text="CAM4_VT1", command=self.hienthiCAM4_VT1, **btn_style)
        self.CAM4_VT1.grid(column=4, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM5_VT1 = tk.Button(self, text="CAM5_VT1", command=self.hienthiCAM5_VT1, **btn_style)
        self.CAM5_VT1.grid(column=5, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM6_VT1 = tk.Button(self, text="CAM6_VT1", command=self.hienthiCAM6_VT1, **btn_style)
        self.CAM6_VT1.grid(column=6, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM7_VT1 = tk.Button(self, text="CAM7_VT1", command=self.hienthiCAM7_VT1, **btn_style)
        self.CAM7_VT1.grid(column=7, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM24_VT1 = tk.Button(self, text="CAM24_VT1", command=self.hienthiCAM24_VT1, **btn_style)
        self.CAM24_VT1.grid(column=8, row=0, sticky=tk.NSEW, padx=3, pady=3)

        ########################### VT2 ###########################

        self.CAM0_VT2 = tk.Button(self, text="CAM0_VT2", command=self.hienthiCAM0_VT2, **btn_style)
        self.CAM0_VT2.grid(column=0, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM1_VT2 = tk.Button(self, text="CAM1_VT2", command=self.hienthiCAM1_VT2, **btn_style)
        self.CAM1_VT2.grid(column=1, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM2_VT2 = tk.Button(self, text="CAM2_VT2", command=self.hienthiCAM2_VT2, **btn_style)
        self.CAM2_VT2.grid(column=2, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM3_VT2 = tk.Button(self, text="CAM3_VT2", command=self.hienthiCAM3_VT2, **btn_style)
        self.CAM3_VT2.grid(column=3, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM5_VT2 = tk.Button(self, text="CAM5_VT2", command=self.hienthiCAM5_VT2, **btn_style)
        self.CAM5_VT2.grid(column=4, row=1, sticky=tk.NSEW, padx=3, pady=3)

        # ✅ Nút XEM ẢNH NG — hiển thị grid tổng hợp tất cả camera NG của lần kiểm tra cuối
        self.btn_xem_ng = tk.Button(
            self, text="📷 XEM ẢNH NG", fg='white', bg='red',
            font=("Arial Bold", 13), width=15, height=1,
            command=self.hienthi_anh_ng
        )
        self.btn_xem_ng.grid(column=6, row=1, columnspan=2, sticky=tk.N + tk.S + tk.E + tk.W)

        # ──────────────────────────────────────────────
        # Hiển thị từng camera theo nút bấm
        # ──────────────────────────────────────────────

    def _clear_cam_button_highlight(self):
        if self.selected_cam_button is None:
            return

        self.selected_cam_button.config(
            bg=self.selected_cam_button_normal_bg,
            fg=self.selected_cam_button_normal_fg,
            activebackground=self.selected_cam_button_active_bg,
            activeforeground=self.selected_cam_button_active_fg,
            relief=self.selected_cam_button_normal_relief
        )
        self.selected_cam_button = None

    def _highlight_cam_button(self, button_name):
        self._clear_cam_button_highlight()
        widget = getattr(self, button_name, None)
        if widget is None:
            return

        self.selected_cam_button = widget
        self.selected_cam_button_normal_bg = widget.cget("bg")
        self.selected_cam_button_normal_fg = widget.cget("fg")
        self.selected_cam_button_active_bg = widget.cget("activebackground")
        self.selected_cam_button_active_fg = widget.cget("activeforeground")
        self.selected_cam_button_normal_relief = widget.cget("relief")
        widget.config(bg='white', fg='black', activebackground='white', activeforeground='black')

    def set_cam_button_color(self, widget, bg, fg):
        if widget is None:
            return

        if widget is self.selected_cam_button:
            self.selected_cam_button_normal_bg = bg
            self.selected_cam_button_normal_fg = fg
            widget.config(bg='white', fg='black', activebackground='white', activeforeground='black')
            return

        widget.config(bg=bg, fg=fg)

    def _show_cam(self, index):
        """Hiển thị ảnh processed của camera chỉ định. Lưu lại để xem lại."""
        labels = {
            0: "CAM0_VT1",
            1: "CAM1_VT1",
            2: "CAM2_VT1",
            3: "CAM3_VT1",
            4: "CAM4_VT1",
            5: "CAM5_VT1",
            6: "CAM6_VT1",
            7: "CAM7_VT1",
            8: "CAM0_VT2",
            9: "CAM1_VT2",
            10: "CAM2_VT2",
            11: "CAM3_VT2",
            12: "CAM5_VT2",
            13: "CAM24_VT1",
        }

        label = labels[index]
        self._highlight_cam_button(label)

        try:
            if app_ui.so_nut_an[index] is not None and not isinstance(app_ui.so_nut_an[index], int):
                frame = app_ui.so_nut_an[index].copy()

                cv2.putText(frame, label, (100, 100), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 1, cv2.LINE_AA)
                im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1000, 528))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new, text='')
                app_ui.widget_result_check.label_image_1.image = new
                # ✅ Lưu lại ảnh đang hiển thị để nút XEM LẠI có thể khôi phục
                app_ui.last_display_imgtk = new
                app_ui.last_display_mode = "cam"
            else:
                print(f"{labels[index]} image is not available.")
        except Exception:
            print(traceback.format_exc())

    def hienthiCAM0_VT1(self):
        self._show_cam(0)

    def hienthiCAM1_VT1(self):
        self._show_cam(1)

    def hienthiCAM2_VT1(self):
        self._show_cam(2)

    def hienthiCAM3_VT1(self):
        self._show_cam(3)

    def hienthiCAM4_VT1(self):
        self._show_cam(4)

    def hienthiCAM5_VT1(self):
        self._show_cam(5)

    def hienthiCAM6_VT1(self):
        self._show_cam(6)

    def hienthiCAM7_VT1(self):
        self._show_cam(7)

    def hienthiCAM0_VT2(self):
        self._show_cam(8)

    def hienthiCAM1_VT2(self):
        self._show_cam(9)

    def hienthiCAM2_VT2(self):
        self._show_cam(10)

    def hienthiCAM3_VT2(self):
        self._show_cam(11)

    def hienthiCAM5_VT2(self):
        self._show_cam(12)

    def hienthiCAM24_VT1(self):
        self._show_cam(13)

    # ──────────────────────────────────────────────
    # Nút XEM ẢNH NG — grid tổng hợp tất cả camera NG
    # ──────────────────────────────────────────────

    def hienthi_anh_ng(self):
        """PC1 hiển thị lại lưới NG gộp cuối cùng của cả 3 máy."""
        self._clear_cam_button_highlight()
        try:
            grid_img = app_ui.last_cluster_grid_img
            if grid_img is None:
                with app_ui.ng_frames_lock:
                    ng_snapshot = dict(app_ui.ng_frames)
                grid_img = app_ui.build_ng_grid(ng_snapshot) if ng_snapshot else None
            if grid_img is None:
                app_ui.widget_result_check.label_image_1.configure(
                    image='', text="Không có ảnh NG trong lần kiểm tra này",
                    font=("Arial", 30), fg='gray'
                )
                app_ui.last_display_mode = "text"
                return
            image = cv2.cvtColor(grid_img, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(image))
            app_ui.widget_result_check.label_image_1.configure(image=imgtk, text='')
            app_ui.widget_result_check.label_image_1.imgtk = imgtk
            app_ui.last_display_imgtk = imgtk
            app_ui.last_ng_imgtk = imgtk
            app_ui.last_display_mode = "ng_grid"
        except Exception:
            print(traceback.format_exc())


_PC_VIEW_BTN_STYLE = {
    "fg": "yellow", "bg": "GREEN", "activebackground": "#27ae60",
    "activeforeground": "white", "width": 16, "height": 2, "bd": 2,
    "relief": "flat", "font": ("Times New Roman", 12, "bold"), "cursor": "hand2"
}


class RemotePCViewFrame(tk.Frame):
    """Các nút camera của PC2/PC3 hiển thị trên màn hình PC1."""
    LAYOUTS = {
        "PC2": ([12, 13, 14, 15, 16, 17, 18], [14, 15, 17, 18, 19]),
        "PC3": ([21, 22, 23], [8, 9, 10, 11, 20, 21, 22, 23]),
    }

    def __init__(self, parent, app, pc_id):
        super().__init__(parent, bd=5, relief="groove")
        self.app = app
        self.pc_id = pc_id
        vt1_cams, vt2_cams = self.LAYOUTS[pc_id]
        columns = max(len(vt1_cams), len(vt2_cams), 1)
        for i in range(columns):
            self.columnconfigure(i, minsize=10, weight=1)
        self.rowconfigure(0, minsize=10, weight=1)
        self.rowconfigure(1, minsize=10, weight=1)
        for col, cam in enumerate(vt1_cams):
            btn = tk.Button(
                self, text=f"CAM{cam}_VT1",
                command=lambda c=cam: self.app.show_pc_cam_image(self.pc_id, c, 1),
                **_PC_VIEW_BTN_STYLE
            )
            btn.grid(column=col, row=0, sticky=tk.NSEW, padx=2, pady=2)
        for col, cam in enumerate(vt2_cams):
            btn = tk.Button(
                self, text=f"CAM{cam}_VT2",
                command=lambda c=cam: self.app.show_pc_cam_image(self.pc_id, c, 2),
                **_PC_VIEW_BTN_STYLE
            )
            btn.grid(column=col, row=1, sticky=tk.NSEW, padx=2, pady=2)


class Main_Application(tk.Tk):
    SAVE_ALL_DIR = r"E:\save_all_file"

    def _init_runtime_monitoring(self):
        self.PC_ID = "PC1"
        self.log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        try:
            os.makedirs(self.log_dir, exist_ok=True)
        except Exception:
            pass
        self._log_file_lock = threading.Lock()
        self.central_log_port = 23459
        self.central_log_stop_event = threading.Event()
        self.central_log_server_socket = None
        self.remote_worker_last_seen = {"PC2": None, "PC3": None}
        self.remote_worker_connected = {"PC2": False, "PC3": False}
        self.remote_worker_lock = threading.Lock()
        self.serial_reconnect_lock = threading.Lock()
        self.serial_connected_once = False
        self.serial_error_reported = False

    def _write_log_line(self, source, level, code, message):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        source = str(source or self.PC_ID)
        level = str(level or "INFO").upper()
        code = str(code or "GENERAL")
        message = str(message or "").replace("\r", " ").replace("\n", " | ")
        line = f"[{ts}][{source}] - [{level}][{code}] {message}"
        print(line)
        try:
            path = os.path.join(self.log_dir, f"IS1200_Cell2_PC1_{datetime.now().strftime('%Y-%m-%d')}.log")
            with self._log_file_lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            pass
        return line

    def log_event(self, level, code, message, source=None, send_remote=False):
        return self._write_log_line(source or self.PC_ID, level, code, message)

    @staticmethod
    def _socket_send_json_line(sock, payload):
        data = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        sock.sendall(data)

    def central_log_server_loop(self):
        """PC1 master server: receives PC2/PC3 LOG and answers heartbeat PING/PONG."""
        server = None
        while not self.central_log_stop_event.is_set():
            try:
                server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind(("0.0.0.0", self.central_log_port))
                server.listen(8)
                server.settimeout(1.0)
                self.central_log_server_socket = server
                self.log_event("INFO", "LOG_HEARTBEAT_SERVER_READY", f"TCP 0.0.0.0:{self.central_log_port}")
                while not self.central_log_stop_event.is_set():
                    try:
                        conn, addr = server.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    threading.Thread(
                        target=self._handle_log_heartbeat_client,
                        args=(conn, addr), daemon=True
                    ).start()
                break
            except Exception as exc:
                self.log_event("ERROR", "LOG_HEARTBEAT_SERVER_ERROR", f"Khong bind/listen TCP {self.central_log_port}: {exc}")
                time.sleep(2.0)
            finally:
                try:
                    if server is not None:
                        server.close()
                except Exception:
                    pass

    def _handle_log_heartbeat_client(self, conn, addr):
        pc_id = None
        had_ping = False
        buffer = bytearray()
        try:
            conn.settimeout(2.0)
            while not self.central_log_stop_event.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buffer.extend(chunk)
                if len(buffer) > 1024 * 1024:
                    raise ValueError("remote log buffer exceeded 1MB")
                while b"\n" in buffer:
                    raw, _, rest = buffer.partition(b"\n")
                    buffer = bytearray(rest)
                    if not raw.strip():
                        continue
                    try:
                        payload = json.loads(raw.decode("utf-8", errors="replace"))
                    except Exception as exc:
                        self.log_event("WARNING", "REMOTE_LOG_BAD_JSON", f"from={addr} error={exc}")
                        continue
                    msg_type = str(payload.get("type") or "").upper()
                    incoming_pc = str(payload.get("pc") or "").upper()
                    if incoming_pc in ("PC2", "PC3"):
                        pc_id = incoming_pc
                    if msg_type == "PING":
                        if pc_id is None:
                            continue
                        had_ping = True
                        with self.remote_worker_lock:
                            was_connected = self.remote_worker_connected.get(pc_id, False)
                            self.remote_worker_connected[pc_id] = True
                            self.remote_worker_last_seen[pc_id] = time.monotonic()
                        if not was_connected:
                            self.log_event("INFO", "WORKER_CONNECTED", f"{pc_id} heartbeat connected from {addr[0]}")
                        self._socket_send_json_line(conn, {
                            "type": "PONG", "pc": "PC1", "seq": payload.get("seq")
                        })
                    elif msg_type == "LOG":
                        if pc_id is None:
                            continue
                        self._write_log_line(
                            pc_id,
                            payload.get("level", "INFO"),
                            payload.get("code", "REMOTE"),
                            payload.get("message", ""),
                        )
        except Exception as exc:
            if had_ping and not self.central_log_stop_event.is_set():
                self.log_event("WARNING", "WORKER_SOCKET_ERROR", f"{pc_id or addr[0]}: {exc}")
        finally:
            try:
                conn.close()
            except Exception:
                pass
            # PC1 watchdog uses last_seen to decide real loss; do not log immediately here
            # because a worker may reconnect fast and replace this TCP session.


    def worker_heartbeat_watchdog_loop(self):
        """PC1-side watchdog: detect a worker that stops sending heartbeat while socket stays half-open."""
        reported = {"PC2": False, "PC3": False}
        while not self.central_log_stop_event.is_set():
            now = time.monotonic()
            for pc_id in ("PC2", "PC3"):
                with self.remote_worker_lock:
                    last_seen = self.remote_worker_last_seen.get(pc_id)
                    connected = self.remote_worker_connected.get(pc_id, False)
                if last_seen is None:
                    continue
                stale = (now - last_seen) > 2.0
                if stale and connected:
                    with self.remote_worker_lock:
                        self.remote_worker_connected[pc_id] = False
                    if not reported[pc_id]:
                        reported[pc_id] = True
                        self.log_event(
                            "ERROR", "WORKER_HEARTBEAT_TIMEOUT",
                            f"Khong nhan heartbeat tu {pc_id} hon 2 giay"
                        )
                        try:
                            self.ui_queue.put({"type": "worker_connection_lost", "pc": pc_id})
                        except Exception:
                            pass
                elif not stale and reported[pc_id]:
                    reported[pc_id] = False
                    self.log_event("INFO", "WORKER_HEARTBEAT_RESTORED", f"Heartbeat {pc_id} da phuc hoi")
            time.sleep(0.5)

    def _ensure_serial_connected(self):
        """Ensure COM1 is open; reconnect automatically after transient disconnects."""
        ser = getattr(self, "ser", None)
        if ser is not None and getattr(ser, "is_open", False):
            return True
        lock = getattr(self, "serial_reconnect_lock", None)
        if lock is None:
            self.serial_reconnect_lock = threading.Lock()
            lock = self.serial_reconnect_lock
        with lock:
            ser = getattr(self, "ser", None)
            if ser is not None and getattr(ser, "is_open", False):
                return True
            try:
                self.ser = serial.Serial(port='COM1', baudrate=9600, timeout=1, write_timeout=1)
                was_problem = bool(getattr(self, "serial_error_reported", False))
                was_connected_before = bool(getattr(self, "serial_connected_once", False))
                self.serial_connected_once = True
                self.serial_error_reported = False
                if was_problem or was_connected_before:
                    self.log_event("INFO", "SERIAL_COM1_RECONNECTED", "COM1 ket noi lai thanh cong")
                return True
            except Exception as exc:
                self.ser = None
                if not bool(getattr(self, "serial_error_reported", False)):
                    self.serial_error_reported = True
                    self.log_event("ERROR", "SERIAL_COM1_DISCONNECTED", f"Khong mo/ket noi duoc COM1: {exc}")
                return False

    def _mark_serial_failed(self, exc, context=""):
        ser = getattr(self, "ser", None)
        try:
            if ser is not None:
                ser.close()
        except Exception:
            pass
        self.ser = None
        if not bool(getattr(self, "serial_error_reported", False)):
            self.serial_error_reported = True
            suffix = f" | context={context}" if context else ""
            self.log_event("ERROR", "SERIAL_COM1_IO_ERROR", f"Mat giao tiep COM1: {exc}{suffix}")

    def _serial_write_safe(self, data, context=""):
        if not self._ensure_serial_connected():
            return False
        try:
            with self.serial_lock:
                ser = getattr(self, "ser", None)
                if ser is None or not getattr(ser, "is_open", False):
                    raise serial.SerialException("COM1 is not open")
                ser.write(data)
            return True
        except Exception as exc:
            self._mark_serial_failed(exc, context or f"write {data!r}")
            return False

    def _serial_read_safe(self, size=1):
        if not self._ensure_serial_connected():
            time.sleep(0.5)
            return b''
        try:
            ser = getattr(self, "ser", None)
            if ser is None or not getattr(ser, "is_open", False):
                raise serial.SerialException("COM1 is not open")
            return ser.read(size)
        except Exception as exc:
            self._mark_serial_failed(exc, "read")
            time.sleep(0.2)
            return b''



    def _start_serial_worker(self, target, worker_name):
        """Start a serial handshake/resend loop immediately on its own daemon thread.

        Serial control must never wait behind AI/ORB/OpenVINO executor queues.
        """
        def _runner():
            try:
                target()
            except Exception as exc:
                try:
                    self.log_event(
                        "ERROR", "SERIAL_WORKER_CRASH",
                        f"Serial worker {worker_name} bi dung bat ngo: {exc}"
                    )
                except Exception:
                    pass
                print(traceback.format_exc())

        thread = threading.Thread(
            target=_runner,
            name=f"{getattr(self, 'PC_ID', 'PC')}-SERIAL-{worker_name}",
            daemon=True,
        )
        thread.start()
        return thread

    def _on_process_future_done(self, future, cam, vitri, started_at):
        """Log slow/failed camera-level AI tasks without blocking the control flow."""
        elapsed = time.monotonic() - started_at
        try:
            exc = future.exception()
        except Exception as callback_exc:
            exc = callback_exc
        if exc is not None:
            try:
                self.log_event(
                    "ERROR", "AI_CAMERA_TASK_FAILED",
                    f"CAM{cam} VT{vitri} process_image loi sau {elapsed:.2f}s: {exc}"
                )
            except Exception:
                pass
            return
        if elapsed >= 30.0:
            try:
                self.log_event(
                    "WARNING", "AI_CAMERA_SLOW",
                    f"CAM{cam} VT{vitri} process_image mat {elapsed:.2f}s"
                )
            except Exception:
                pass
        print(f"[AI DONE] CAM{cam} VT{vitri} {elapsed:.2f}s")

    def _dispatch_vt2_once(self):
        """Dispatch VT2 control once per cycle; repeated PLC bytes are ignored."""
        with self.vt2_dispatch_lock:
            if self.vt2_dispatched:
                print("[SERIAL] Duplicate VT2 trigger ignored")
                return False
            self.vt2_dispatched = True
        self.executor_control.submit(self.kiemtra_VT2)
        return True

    @staticmethod
    def _normalize_market(market):
        market = str(market or "").strip().upper()
        aliases = {
            "1200_CÓ_FAX": MARKET_1200_FAX,
            "1200_CO_FAX": MARKET_1200_FAX,
            "1200_CÓ FAX": MARKET_1200_FAX,
            "1200_KHÔNG_FAX": MARKET_1200_NO_FAX,
            "1200_KHONG_FAX": MARKET_1200_NO_FAX,
            "1200_KHÔNG FAX": MARKET_1200_NO_FAX,
            "1199": MARKET_1199,
        }
        return aliases.get(market, market if market in VALID_MARKETS else DEFAULT_MARKET)

    def load_market_mode(self):
        try:
            with open(MARKET_STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            market = self._normalize_market(data.get("market"))
            print(f"[MARKET] Đã khôi phục thị trường: {MARKET_DISPLAY.get(market, market)}")
            return market
        except FileNotFoundError:
            print(f"[MARKET] Chưa có market_state.json -> mặc định {MARKET_DISPLAY[DEFAULT_MARKET]}")
            return DEFAULT_MARKET
        except Exception:
            print("[MARKET] Lỗi đọc market_state.json, dùng mặc định:")
            print(traceback.format_exc())
            return DEFAULT_MARKET

    def save_market_mode(self):
        tmp_path = MARKET_STATE_FILE + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"market": self.market_mode}, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, MARKET_STATE_FILE)
        except Exception:
            print("[MARKET] Lỗi lưu market_state.json:")
            print(traceback.format_exc())
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def _market_change_blocked(self):
        # Khong cho doi market khi dang check HOAC dang cho quet the xac nhan NG.
        if bool(getattr(self, "ng_confirm_pending", False)) or bool(
            getattr(self, "ng_confirm_in_progress", False)
        ):
            return True
        # current_cycle_id co the giu lai sau khi cycle xong, dung co finalize de phan biet.
        return bool(getattr(self, "current_cycle_id", None)) and not bool(
            getattr(self, "_cluster_finalize_fired", True)
        )

    def _update_market_ui(self):
        display = MARKET_DISPLAY.get(self.market_mode, self.market_mode)
        try:
            self.title(f"IS1200_Cell2_PC1 - RUN MODE - MARKET: {display}")
        except Exception:
            pass
        try:
            if hasattr(self, "widget_station_infor") and self.widget_station_infor.winfo_exists():
                self.widget_station_infor.label_4.config(text=f"IS1200_PC1 | {display}")
        except Exception:
            pass
        try:
            if hasattr(self, "market_var"):
                self.market_var.set(self.market_mode)
        except Exception:
            pass

    def broadcast_market_mode(self):
        payload = json.dumps({
            "type": "SET_MARKET",
            "market": self.market_mode,
        }, ensure_ascii=False)
        self.send_direct_all(payload)

    def apply_market_mode(self, market, persist=True, broadcast=False):
        market = self._normalize_market(market)
        changed = market != getattr(self, "market_mode", None)
        self.market_mode = market
        if persist:
            self.save_market_mode()
        self._update_market_ui()
        if broadcast:
            # Không block Tkinter nếu PC2/PC3 tạm mất mạng (send_direct_all có timeout).
            if hasattr(self, "executor"):
                self.executor_control.submit(self.broadcast_market_mode)
            else:
                threading.Thread(target=self.broadcast_market_mode, daemon=True).start()
        if changed:
            print(f"[MARKET] PC1 -> {MARKET_DISPLAY.get(market, market)}")
        return changed

    def request_market_change(self, market):
        market = self._normalize_market(market)
        old_market = getattr(self, "market_mode", DEFAULT_MARKET)
        if market == old_market:
            self._update_market_ui()
            return

        if self._market_change_blocked():
            self.market_var.set(old_market)
            messagebox.showwarning(
                "Không thể đổi thị trường",
                "Đang kiểm tra sản phẩm. Vui lòng chờ chu kỳ hiện tại kết thúc rồi đổi thị trường.",
                parent=self,
            )
            return

        old_name = MARKET_DISPLAY.get(old_market, old_market)
        new_name = MARKET_DISPLAY.get(market, market)
        ok = messagebox.askyesno(
            "Xác nhận chuyển thị trường",
            f"Chuyển thị trường từ {old_name} sang {new_name}?",
            parent=self,
        )
        if not ok:
            self.market_var.set(old_market)
            return

        self.apply_market_mode(market, persist=True, broadcast=True)

    SAVE_NG_DIR = r"E:\save_file_ng"
    SAVE_CROP_ALL_DIR = r"E:\save_crop_all"
    SAVE_CROP_NG_DIR = r"E:\save_crop_ng"
    ERROR_ARCHIVE_DIR = r"E:\ErrorArchive"

    APPROVAL_CARD_COM_PORT = "COM10"
    APPROVAL_CARD_BAUD_RATE = 9600

    def clean_approval_card_data(self, data):
        if isinstance(data, bytes):
            text = data.decode("utf-8", errors="ignore")
        else:
            text = str(data)

        return "".join(re.findall(r"\d+", text))

    def read_approval_card_serial_loop(self, ser, on_card, stop_event):
        """Doc RFID theo frame STX(0x02) + ASCII card_id + ETX(0x03).

        Co them fallback CR/LF de khong lam hong cac dau doc dang tra text theo dong.
        Callback luon duoc dua ve Tk main-thread bang self.after().
        """
        if ser is None:
            raise ValueError(
                f"Serial doc the xac nhan chua khoi tao: "
                f"port={self.APPROVAL_CARD_COM_PORT}, baudrate={self.APPROVAL_CARD_BAUD_RATE}"
            )
        if not callable(on_card):
            raise ValueError(f"Callback doc the xac nhan khong hop le: on_card={on_card!r}")

        buffer = bytearray()
        while not stop_event.is_set():
            chunk = ser.read(64)
            if not chunk:
                continue
            buffer.extend(chunk)

            # Uu tien protocol cua dau doc da test trong IS1200_UserManagement.
            while True:
                stx = buffer.find(b"\x02")
                if stx < 0:
                    break
                if stx > 0:
                    del buffer[:stx]
                etx = buffer.find(b"\x03", 1)
                if etx < 0:
                    break
                payload = bytes(buffer[1:etx])
                del buffer[:etx + 1]
                try:
                    card_id = payload.decode("ascii").strip()
                except UnicodeDecodeError:
                    card_id = ""
                if card_id:
                    self.after(0, on_card, card_id)

            # Fallback cho dau doc gui text + CR/LF, khong co STX/ETX.
            if b"\x02" not in buffer and (b"\r" in buffer or b"\n" in buffer):
                normalized = bytes(buffer).replace(b"\r", b"\n")
                parts = normalized.split(b"\n")
                buffer = bytearray(parts[-1])
                for raw in parts[:-1]:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        card_id = raw.decode("ascii").strip()
                    except UnicodeDecodeError:
                        card_id = ""
                    if card_id:
                        self.after(0, on_card, card_id)

            # Chan buffer rac tang vo han neu du lieu loi.
            if len(buffer) > 2048:
                last_stx = buffer.rfind(b"\x02")
                buffer = buffer[last_stx:] if last_stx >= 0 else bytearray()

    def __init__(self):
        super().__init__()
        self.PC_ID = "PC1"
        self._init_runtime_monitoring()
        self.title("IS1200_Cell2_PC1.py")
        self.geometry('1200x900')
        self.grid()
        self.state("zoomed")
        self.rowconfigure(0, minsize=100, weight=1)
        self.rowconfigure(1, minsize=500, weight=1)
        self.rowconfigure(2, minsize=100, weight=1)
        self.columnconfigure(0, minsize=800, weight=1)
        # RUN-ONLY + MARKET: khởi động thẳng RUN và khôi phục thị trường lần cuối.
        self.PM = False
        self.da_pm_ok = True
        self.market_mode = self.load_market_mode()
        self.market_var = tk.StringVar(value=self.market_mode)
        self.show_run()

        self.initProcess = ScanHome('COM3')
        self.so_cam_da_chup = 0
        self.camera_counter_lock = threading.Lock()
        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.xl = 0
        self.ng = 0
        self.lanxl = 0
        self.lankt = 0
        self.barcodes = None
        self.databacode = None
        self.queue_xl_anh = queue.Queue()
        self.results_queue = queue.Queue()
        self.ui_queue = queue.Queue()
        self.frame_lock = threading.Lock()
        self.latest_frames = {i: None for i in range(8)}
        self.xoafile()
        self.camera_running = True
        self.list_ng = []
        self.ng_list_items = []
        self.so_nut_an = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        self.stop = False
        self.kq_ng = False
        self.D_NG = False
        self.current_cam_idx = 0
        self.clients = {}
        self.ng_cams = []
        self.client_list = [
            ("10.255.129.110", 23456),
            ("10.255.129.36", 23456)
        ]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.CAM_LOCATION_REF = {
            "cam0": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(6)#USBMI(0)",#
            "cam1": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(9)#USBMI(0)",#
            "cam2": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(5)#USB(2)#USBMI(0)",#
            "cam3": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(3)#USBMI(0)",
            "cam4": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(8)#USB(4)#USB(3)#USBMI(0)",#
            "cam5": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(10)#USB(4)#USB(1)#USBMI(0)",#
            "cam6": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(2)#USB(4)#USB(2)#USBMI(0)",
            "cam7": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(1)#USBMI(0)",#
            "cam24": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(4)#USBMI(0)"#
        }
        # self.CAM_EXPOSURE = {
        #     5: {"auto_exposure": }
        # }
        self.map_cam()
        self.orb = cv2.ORB_create(500)
        self.start = False

        # ✅ FIX: Khai báo TẤT CẢ biến liên quan đến camera_reader
        #         TRƯỚC KHI gọi init_all_cameras() để tránh AttributeError
        #         khi thread reader khởi động và truy cập các thuộc tính này
        self.camera_error_flags = {}
        self.current_camera_errors = set()
        self.camera_popup_showing = False
        self.MAX_RECONNECT = 3
        cam_list = [0, 1, 2, 3, 4, 5, 6, 7, 24]
        self.cam_reconnect_attempts = {cam: 0 for cam in cam_list}
        self.cam_reconnect_failed = {cam: 0 for cam in cam_list}
        self.reconnect_waiting = {cam: False for cam in cam_list}

        self.init_all_cameras()
        self.Init_load_all_models()
        self.warmup_all_models()
        self.Init_load_all_models_patchcore()
        self.Init_load_toado()
        self.lable_ng = None
        self.allow_put = False
        self.process_futures = []
        self.camera_mapping = []
        self.queue_put_count = 0
        self.queue_put_lock = threading.Lock()
        self.futures_lock = threading.Lock()
        self.serial_lock = threading.Lock()
        self.vt2_dispatch_lock = threading.Lock()
        self.vt2_dispatched = False
        self.allow_put_lock = threading.Lock()
        self.mocam = False
        self.make_file()
        self.docfile()
        self.lanan = 0
        self.queue_put_count_vt1 = 0
        self.queue_put_count_vt2 = 0
        self.guithVT1 = False
        self.guithVT2 = False
        self.gui_kq = False
        self.gui_kqdocbarcode = False
        self.barcode_scanned = False

        self.databacode = None
        self.start_time = None
        self.lable_ng = []
        self.current_barcode = None
        self.current_check_no = None
        # Phase 2-4: PC1 là master + image receiver + result aggregator
        self.PC_ID = "PC1"
        self.current_cycle_id = None
        self.cycle_context = {}
        self.cycle_lock = threading.RLock()
        self.cluster_done_lock = threading.Lock()
        self.cluster_ng_lock = threading.Lock()
        self.pc1_local_done = False
        self.pc1_local_has_ng = False
        self.pc2_cycle_done = False
        self.pc3_cycle_done = False
        self.remote_cycle_has_ng = {"PC2": False, "PC3": False}
        self.cluster_ng_frames = {}
        self.latest_proc_frames = {"PC1": {}, "PC2": {}, "PC3": {}}
        self.latest_proc_lock = threading.Lock()
        self.current_view = "PC1"
        self.last_cluster_grid_img = None
        self._cluster_finalize_fired = False
        self.statistics_window = None
        self.statistics_tree = None
        self.approval_window = None
        self.approval_check_entry = None
        self.approval_operator_var = None
        self.approval_operator_entry = None
        self.approval_reason_combo = None
        self.approval_rows_by_display = {}
        self.latest_approval_operator = ""
        self.approval_card_stop_event = threading.Event()
        self.approval_card_serial = None
        self.approval_card_error = ""

        # RFID xac nhan ket qua NG. Chi PC1 (master) su dung state nay.
        self.ng_confirm_lock = threading.RLock()
        self.ng_confirm_pending = False
        self.ng_confirm_in_progress = False
        self.ng_confirm_barcode = None
        self.ng_confirm_check_no = None
        self.ng_confirm_cycle_id = None
        self.ng_confirm_completed_key = None
        self.ng_confirm_last_card = None
        self.ng_confirm_last_card_at = 0.0
        self.ng_confirm_db_committed = False
        self.ng_confirm_db_name = None
        self.ng_confirm_db_at = None
        self.ng_confirm_db_card = None

        self.approval_date_var = tk.StringVar()
        self.approval_shift_var = tk.StringVar(value="Tat ca")
        self.statistics_barcode_var = tk.StringVar()
        self.statistics_date_from_var = tk.StringVar()
        self.statistics_date_to_var = tk.StringVar()
        self.statistics_shift_var = tk.StringVar(value="Tat ca")
        self.statistics_filter_status_var = tk.StringVar(value="Tat ca")
        self.statistics_status_var = tk.StringVar(value="Hien thi tat ca du lieu")
        self.statistics_current_shift_var = tk.StringVar(value="Ca hien tai: --")
        self.statistics_current_ok_var = tk.StringVar(value="OK: 0")
        self.statistics_current_ng_var = tk.StringVar(value="NG: 0")
        self.set_current_shift_statistics_filter()
        self.set_current_shift_approval_filter()
        self.init_statistics_database()
        # ErrorArchive giu 10 ngay lich gan nhat; ngay thu 11 tu dong xoa.
        # Chay nen de khong chan Tk/camera neu DB hoac o E: cham.
        self._schedule_error_archive_retention_cleanup()
        self.create_menu_bar()
        self.ng_points = []
        self.ng_frames = {}
        self.ng_cam_keys_pm = set()
        self.ng_frames_lock = threading.Lock()
        self.gui_kq = False

        # ✅ Lưu trạng thái hiển thị để nút XEM LẠI / XEM NG có thể khôi phục
        self.last_display_imgtk = None  # ImageTk cuối cùng hiển thị
        self.last_ng_imgtk = None  # ImageTk grid NG — không bị ghi đè khi xem cam đơn
        self.last_display_mode = None  # 'cam' | 'ng_grid' | 'text' | None

        self.ser = None
        self._ensure_serial_connected()

        try:
            self.approval_card_serial = serial.Serial(
                port=self.APPROVAL_CARD_COM_PORT,
                baudrate=self.APPROVAL_CARD_BAUD_RATE,
                timeout=0.1,
            )
            self.approval_card_error = ""
        except Exception as e:
            self.approval_card_error = (
                f"Khong mo duoc cong doc the xac nhan: "
                f"port={self.APPROVAL_CARD_COM_PORT}, baudrate={self.APPROVAL_CARD_BAUD_RATE}, error={e}"
            )
            self.log_event("ERROR", "RFID_READER_OPEN_FAILED", self.approval_card_error)
            print(self.approval_card_error)
            self.approval_card_serial = None

        self.last_reset_date = datetime.now().date()
        self.total_points = 72
        # Executor architecture: keep control/camera/image/point/save workloads isolated.
        # This prevents nested ThreadPool starvation where process_image waits for
        # process_single_point tasks queued behind itself in the same pool.
        self.executor_control = ThreadPoolExecutor(max_workers=6, thread_name_prefix="PC1-CTRL")
        self.executor_camera = ThreadPoolExecutor(max_workers=10, thread_name_prefix="PC1-CAM")
        self.executor_process = ThreadPoolExecutor(max_workers=10, thread_name_prefix="PC1-IMG")
        self.executor_point = ThreadPoolExecutor(max_workers=4, thread_name_prefix="PC1-POINT")
        self.executor_save = ThreadPoolExecutor(max_workers=8, thread_name_prefix="PC1-SAVE")
        # Backward-compatible aliases for any legacy/non-critical code path.
        self.executor = self.executor_control
        self.executor_ai = self.executor_camera
        self.image_receiver_thread = image_transfer.start_image_receiver(
            self.on_image_received, self.on_cycle_done_received
        )
        self.after(20, self.ui_loop)
        self.Init_orb()
        self.Init_load_orb()

        self.ORB_ROI_cam0vt1 = [
            {"name": "Frame_1", "xywh": (539, 316, 914, 619)},
            {"name": "Frame_1", "xywh": (454, 91, 272, 224)},
            {"name": "Frame_1", "xywh": (285, 772, 311, 254)}
        ]
        self.ORB_ROI_cam0vt2 = [
            {"name": "Frame_1", "xywh": (211, 84, 1142, 760)},
        ]
        self.ORB_ROI_cam1vt1 = [
            {"name": "Vùng 1", "xywh": (1082, 475, 323, 323)},
            {"name": "Vùng 2", "xywh": (1202, 40, 469, 657)},
            {"name": "Vùng 3", "xywh": (184, 0, 290, 290)}
        ]
        self.ORB_ROI_cam1vt2 = [
            {"name": "Frame_1", "xywh": (1013, 460, 519, 254)},
            {"name": "Frame_1", "xywh": (1013, 727, 672, 233)},
        ]
        self.ORB_ROI_cam2vt1 = [
            {"name": "Frame_1", "xywh": (624, 100, 931, 931)},
            {"name": "Frame_1", "xywh": (1533, 645, 180, 252)},
        ]
        self.ORB_ROI_cam2vt2 = [
            {"name": "Frame_1", "xywh": (1289, 244, 552, 527)},
            {"name": "Frame_2", "xywh": (793, 152, 531, 491)},
        ]
        self.ORB_ROI_cam3vt1 = [
            {"name": "Frame_1", "xywh": (142, 651, 267, 245)},
            {"name": "Frame_1", "xywh": (814, 646, 171, 160)},
        ]
        self.ORB_ROI_cam3vt2 = [
            {"name": "Frame_1", "xywh": (14, 380, 325, 436)},
            {"name": "Frame_1", "xywh": (160, 297, 471, 305)},
        ]
        self.ORB_ROI_cam4vt1 = [
            {"name": "Frame_1", "xywh": (171, 304, 389, 206)},
            {"name": "Frame_2", "xywh": (1004, 425, 349, 453)},
        ]
        self.ORB_ROI_cam5vt1 = [
            # {"name": "Frame_1", "xywh": (814, 160, 411, 288)},
            {"name": "Frame_2", "xywh": (785, 68, 509, 559)},
            # {"name": "Frame_3", "xywh": (825, 225, 327, 151)},
        ]
        self.ORB_ROI_cam5vt2 = [
            {"name": "Vùng 1", "xywh": (172, 99, 477, 263)},
            {"name": "Vùng 2", "xywh": (1416, 67, 488, 256)},
            {"name": "Vùng 3", "xywh": (421, 248, 1075, 464)}
        ]
        self.ORB_ROI_cam6vt1 = [
            {"name": "Frame_1", "xywh": (1214, 86, 675, 384)},
            {"name": "Frame_2", "xywh": (326, 116, 587, 781)},
        ]
        self.ORB_ROI_cam7vt1 = [
            {"name": "Frame_1", "xywh": (902, 360, 971, 456)}
        ]

        self.ORB_ROI_cam24vt1 = [
            {"name": "Vùng 2", "xywh": (138, 396, 437, 246)},
            {"name": "Vùng 3", "xywh": (578, 396, 401, 250)},
            {"name": "Vùng 4", "xywh": (1076, 392, 426, 239)},
            {"name": "Vùng 5", "xywh": (1518, 392, 297, 456)}
        ]

        self.ORB_ROI_LARGE_CAM1_VT1_PM = [
            {"name": "VÙNG1", "xywh": (345, 70, 362, 298)},
            {"name": "VÙNG2", "xywh": (1299, 15, 490, 706)},
        ]

        self.ORB_ROI_LARGE_CAM3_VT1_PM = [
            {"name": "VÙNG1", "xywh": (172, 571, 364, 288)},
            {"name": "VÙNG2", "xywh": (688, 540, 454, 317)},
        ]

        self.ORB_ROI_LARGE_CAM4_VT1_PM = [
            {"name": "VÙNG1", "xywh": (140, 235, 428, 305)},
        ]

        self.ORB_ROI_LARGE_CAM6_VT1_PM = [
            {"name": "VÙNG1", "xywh": (356, 427, 338, 382)},
            {"name": "VÙNG2", "xywh": (1401, 54, 506, 301)},
        ]

        self.ORB_ROI_LARGE_CAM7_VT1_PM = [
            {"name": "VÙNG1", "xywh": (923, 422, 925, 298)},

        ]

        self.ORB_ROI_LARGE_CAM0_VT2_PM = [
            {"name": "VÙNG1", "xywh": (289, 241, 367, 274)},
            {"name": "VÙNG2", "xywh": (1020, 158, 432, 291)},
        ]

        self.ORB_ROI_LARGE_CAM2_VT2_PM = [
            {"name": "VÙNG1", "xywh": (758, 196, 291, 248)},
            {"name": "VÙNG2", "xywh": (1097, 168, 328, 260)},
        ]

        self.ORB_ROI_LARGE_CAM5_VT2_PM = [
            {"name": "VÙNG4", "xywh": (518, 452, 851, 320)},
        ]

        # self.load_checkpoints()

        # === DASHBOARD READY (PC1 local) ======================================
        self.DASHBOARD_IP = "127.0.0.1"
        self.DASHBOARD_EVENT_PORT = 6200
        self.APP_PC_ID = "PC1"
        self.app_ready = False
        self._dashboard_event_seq = 0
        self._ready_heartbeat_started = False
        self.after(500, self._mark_app_ready)
        # ======================================================================

    def _send_dashboard_event(self, event_type, code="", title="", message="", repeat=1):
        """Gửi event nhỏ về Dashboard PC1 bằng UDP 6200, không ghi/tail log."""
        self._dashboard_event_seq += 1
        payload = {
            "pc_id": self.APP_PC_ID,
            "type": event_type,
            "code": code,
            "title": title,
            "message": message,
            "event_id": f"{self.APP_PC_ID}-{int(time.time() * 1000)}-{self._dashboard_event_seq}",
            "timestamp": time.time(),
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        def _worker():
            for i in range(max(1, int(repeat))):
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    sock.sendto(raw, (self.DASHBOARD_IP, self.DASHBOARD_EVENT_PORT))
                    sock.close()
                except Exception as exc:
                    print(f"[READY] {self.APP_PC_ID} gửi Dashboard lỗi: {exc}")
                if i + 1 < max(1, int(repeat)):
                    time.sleep(0.08)

        threading.Thread(target=_worker, daemon=True).start()

    def _mark_app_ready(self):
        """Chạy sau khi __init__ hoàn tất và Tk mainloop đã bắt đầu."""
        if self.app_ready:
            return
        self.app_ready = True
        self._send_dashboard_event(
            "ready",
            code="APP_READY",
            title=f"{self.APP_PC_ID} READY",
            message="UI va toan bo khoi tao da hoan thanh",
            repeat=2,
        )
        print(f"[READY] {self.APP_PC_ID} -> Dashboard {self.DASHBOARD_IP}:{self.DASHBOARD_EVENT_PORT}")

        # Heartbeat chạy thread riêng để inference/Tk main-thread có bận
        # cũng không làm Dashboard mất READY sau 12 giây.
        if not self._ready_heartbeat_started:
            self._ready_heartbeat_started = True
            threading.Thread(
                target=self._ready_heartbeat_loop,
                daemon=True,
                name=f"{self.APP_PC_ID}_ReadyHeartbeat",
            ).start()

    def _ready_heartbeat_loop(self):
        while self.app_ready:
            time.sleep(5.0)
            if not self.app_ready:
                break
            self._send_dashboard_event(
                "ready",
                code="APP_READY",
                message="ready",
            )

    def create_menu(self):
        self.create_menu_bar()

    # ======================================================
    # CLEAR
    # ======================================================

    def clear_ui(self):

        try:
            self.widget_station_infor.destroy()
        except:
            pass

        try:
            self.widget_result_check.destroy()
        except:
            pass

        try:
            self.widget_buttom.destroy()
        except:
            pass

    def bind_result_check_events(self):
        listbox = self.widget_result_check.listNGbox
        listbox.bind("<space>", self.handle_space_switch_cam)
        listbox.bind("<ButtonRelease-1>", self.show_image_click_list)
        listbox.bind("<<ListboxSelect>>", self.show_image_click_list)

    # ======================================================
    # PM MODE
    # ======================================================

    def show_pm(self):
        """PM mode đã bị vô hiệu hóa ở bản RUN-only Phase 1-4."""
        self.PM = False
        self.da_pm_ok = True
        print("PM MODE DISABLED - RUN ONLY")

    def show_run(self):
        self.PM = False
        self.da_pm_ok = True
        self.clear_ui()

        self.create_menu_bar()

        self.widget_station_infor = StationInfor(self, pm_mode=False)
        self.widget_station_infor.grid(row=0, column=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.widget_result_check = ResultCheck(self, pm_mode=False)
        self.widget_result_check.grid(row=1, column=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.bind_result_check_events()

        self.widget_buttom = Buttom_frame(self, pm_mode=False)
        self.widget_buttom.grid(row=2, column=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.current_view = "PC1"
        self._update_market_ui()
        print(f"RUN MODE | MARKET={MARKET_DISPLAY.get(self.market_mode, self.market_mode)}")

    ERROR_ARCHIVE_RETENTION_CHECK_MS = 6 * 60 * 60 * 1000

    def _cleanup_error_archive_retention_once(self):
        try:
            result = cleanup_ng_events_retention(ERROR_ARCHIVE_RETENTION_DAYS)
            deleted_rows = int(result.get("deleted_rows", 0))
            deleted_files = int(result.get("deleted_files", 0))
            failed_files = result.get("failed_files") or []
            if deleted_rows or deleted_files or failed_files:
                print(
                    f"[ErrorArchive retention] rows={deleted_rows}, files={deleted_files}, "
                    f"failed_files={len(failed_files)}, oldest_kept={result.get('oldest_kept_date')}"
                )
                for item in failed_files:
                    print(f"[ErrorArchive retention WARNING] {item}")
        except Exception as exc:
            # Cleanup khong duoc lam dung chuong trinh san xuat.
            self.log_event("ERROR", "ERRORARCHIVE_RETENTION_ERROR", f"Retention cleanup that bai: {exc}")
            print("[ErrorArchive retention ERROR]")
            print(traceback.format_exc())

    def _schedule_error_archive_retention_cleanup(self):
        threading.Thread(
            target=self._cleanup_error_archive_retention_once,
            name="error-archive-retention",
            daemon=True,
        ).start()
        self.after(
            self.ERROR_ARCHIVE_RETENTION_CHECK_MS,
            self._schedule_error_archive_retention_cleanup,
        )

    def kiemtra_xoafile(self, duongdan):
        danh_sach_file = os.listdir(duongdan)
        for tenfile in danh_sach_file:
            duong_dan_file = os.path.join(duongdan, tenfile)
            print(duong_dan_file)
            thoi_gian_tao = os.path.getctime(duong_dan_file)
            ngay_tao = datetime.fromtimestamp(thoi_gian_tao)
            print(ngay_tao)
            ngayconlai = datetime.now() - ngay_tao
            if datetime.now() - ngay_tao > timedelta(10):
                print(f'{duong_dan_file} qua lau')
                shutil.rmtree(duong_dan_file)
                print(f'{duong_dan_file}_da xoa')
            else:
                print(f'{duong_dan_file}_chua du ngay con {timedelta(10) - ngayconlai}')

    def xoafile(self):
        duongdan = self.SAVE_ALL_DIR
        duongdan1 = self.SAVE_NG_DIR
        duongdan2 = self.SAVE_CROP_ALL_DIR
        duongdan3 = self.SAVE_CROP_NG_DIR
        self.kiemtra_xoafile(duongdan)
        self.kiemtra_xoafile(duongdan1)
        self.kiemtra_xoafile(duongdan2)
        self.kiemtra_xoafile(duongdan3)

    # ──────────────────────────────────────────────
    # CAMERA INIT & READER
    # ──────────────────────────────────────────────

    def Init_camera(self, cam_index):
        if cam_index is None:
            print(f"cam_index is None, skip")
            return None
        print(f"Opening cam index {cam_index}")
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        if cap.isOpened():
            print(f' mở cam {cam_index} ok')
            return cap
        else:
            cap.release()
            print(f' mở cam {cam_index} NG')
            return None

    def init_all_cameras(self):
        """
        Mở tất cả camera và khởi động thread đọc liên tục.
        Nếu camera nào không mở được ngay từ đầu → hiện popup cảnh báo luôn.
        """
        print("🔄 Initializing all cameras...")

        cam_indices = [self.cam0, self.cam1, self.cam2, self.cam3,
                       self.cam4, self.cam5, self.cam6, self.cam7, self.cam24]

        with ThreadPoolExecutor(max_workers=9) as executor:
            results = list(executor.map(self.Init_camera, cam_indices))

        self.cap0, self.cap1, self.cap2, self.cap3, \
        self.cap4, self.cap5, self.cap6, self.cap7, self.cap24 = results
        print(results)

        # ✅ Kiểm tra ngay sau khi mở — camera nào None → báo popup ngay lập tức
        failed_cams = [cam_id for cam_id, cap in enumerate(results) if cap is None]
        if failed_cams:
            # Đẩy vào ui_queue để hiện popup từ main thread (an toàn với Tkinter)
            self.ui_queue.put({
                "type": "camera_startup_error",
                "cam_ids": failed_cams
            })

        # Chỉ tạo thread MỚI nếu chưa có thread đang chạy cho cam đó
        for idx, (cam_so, cap) in enumerate(zip([0, 1, 2, 3, 4, 5, 6, 7, 24], results)):
            thread_name = f"CamReader_{cam_so}"
            alive = any(t.name == thread_name and t.is_alive() for t in threading.enumerate())
            if not alive:
                print(f"🚀 Starting new reader thread for CAM {cam_so}")
                threading.Thread(
                    target=self.camera_reader,
                    args=(cam_so,),  # ← SỬA: dùng cam_so
                    daemon=True,
                    name=thread_name
                ).start()
            else:
                print(f"♻CAM {cam_so} reader thread already alive — skipping new thread")

    def camera_reader(self, cam_id):
        """
        Thread đọc camera liên tục — KHÔNG BAO GIỜ thoát trừ khi app đóng.

        Cơ chế reconnect:
          - Thử reconnect tối đa MAX_RECONNECT lần (mặc định 3)
          - Mỗi lần thất bại: chờ RECONNECT_DELAY rồi thử lại
          - Sau MAX_RECONNECT lần thất bại liên tiếp: hiện popup báo lỗi,
            sau đó vẫn tiếp tục thử vô hạn (popup chỉ hiện 1 lần cho đợt đó)
          - Khi reconnect thành công: reset bộ đếm, xóa trạng thái lỗi
        """
        print(f"🚀 Camera Reader CAM {cam_id} started")
        RECONNECT_DELAY = 2.0  # giây chờ giữa mỗi lần reconnect
        MAX_FAIL_READ = 15  # số read liên tiếp thất bại → trigger reconnect
        READ_INTERVAL = 0.008  # ~120 FPS

        fail_read = 0  # đếm read() thất bại liên tiếp
        popup_shown = False  # tránh hiện popup nhiều lần trong 1 đợt mất kết nối

        while self.camera_running:
            try:
                cap = getattr(self, f"cap{cam_id}", None)

                # ══════════════════════════════════════════
                # TRƯỜNG HỢP 1: cap = None → cần reconnect
                # ══════════════════════════════════════════
                if cap is None:
                    cam_index = getattr(self, f"cam{cam_id}", None)
                    if cam_index is None:
                        time.sleep(RECONNECT_DELAY * 2)
                        continue

                    print(f"[CAM {cam_id}] Reconnect attempt "
                          f"{self.cam_reconnect_attempts[cam_id] + 1}/{self.MAX_RECONNECT}...")

                    new_cap = self.Init_camera(cam_index)

                    if new_cap is not None:
                        # ✅ Reconnect thành công
                        setattr(self, f"cap{cam_id}", new_cap)
                        self.cam_reconnect_attempts[cam_id] = 0
                        fail_read = 0
                        popup_shown = False
                        print(f"[CAM {cam_id}] ✅ Reconnected successfully")
                    else:
                        # ❌ Lần này thất bại
                        self.cam_reconnect_attempts[cam_id] += 1
                        attempts = self.cam_reconnect_attempts[cam_id]
                        print(f"[CAM {cam_id}] ❌ Reconnect failed ({attempts}/{self.MAX_RECONNECT})")

                        if attempts >= self.MAX_RECONNECT and not popup_shown:
                            # Hiện popup sau đúng MAX_RECONNECT lần thất bại
                            popup_shown = True
                            self.ui_queue.put({
                                "type": "camera_error_popup",
                                "cam_id": cam_id,
                                "attempts": attempts
                            })

                        time.sleep(RECONNECT_DELAY)
                    continue

                # ══════════════════════════════════════════
                # TRƯỜNG HỢP 2: isOpened() = False
                # ══════════════════════════════════════════
                if not cap.isOpened():
                    print(f"[CAM {cam_id}] isOpened=False → release & retry")
                    try:
                        cap.release()
                    except Exception:
                        pass
                    setattr(self, f"cap{cam_id}", None)
                    fail_read = 0
                    time.sleep(RECONNECT_DELAY)
                    continue

                # ══════════════════════════════════════════
                # TRƯỜNG HỢP 3: đọc frame bình thường
                # ══════════════════════════════════════════
                ret, frame = cap.read()

                if ret and frame is not None and frame.size > 0:
                    fail_read = 0
                    # Reconnect thành công rồi đọc được frame → reset hoàn toàn
                    if self.cam_reconnect_attempts[cam_id] > 0:
                        self.cam_reconnect_attempts[cam_id] = 0
                        popup_shown = False
                        print(f"[CAM {cam_id}] ✅ Reading OK — reconnect counter reset")
                    with self.frame_lock:
                        self.latest_frames[cam_id] = frame.copy()
                else:
                    fail_read += 1
                    if fail_read % 5 == 0:
                        print(f"[CAM {cam_id}] read failed × {fail_read}")

                    if fail_read >= MAX_FAIL_READ:
                        print(f"[CAM {cam_id}] too many read failures → force reconnect")
                        try:
                            cap.release()
                        except Exception:
                            pass
                        setattr(self, f"cap{cam_id}", None)
                        fail_read = 0
                        time.sleep(RECONNECT_DELAY)
                        continue

            except Exception as e:
                print(f"[CAM {cam_id}] ❌ Exception: {e}")
                try:
                    cap = getattr(self, f"cap{cam_id}", None)
                    if cap:
                        cap.release()
                except Exception:
                    pass
                setattr(self, f"cap{cam_id}", None)
                fail_read = 0
                time.sleep(RECONNECT_DELAY)
                continue

            time.sleep(READ_INTERVAL)

        print(f"🛑 Camera Reader CAM {cam_id} exited (app closing)")

    def close_allcam(self):
        print("🔒 Releasing all cameras...")
        for i in [0, 1, 2, 3, 4, 5, 6, 7, 24]:  # ← Sửa ở đây
            cap = getattr(self, f"cap{i}", None)
            if cap is not None:
                try:
                    cap.release()
                except:
                    pass
                setattr(self, f"cap{i}", None)

    # ──────────────────────────────────────────────
    # CAPTURE AND PROCESS
    # ──────────────────────────────────────────────

    def capture_and_process(self, cam_so, cap, vitri, toado, anhgoc, roi_large, *models):
        try:
            print(f"[CAP] cam {cam_so} vt{vitri}")

            # ==================== XỬ LÝ ẢNH ĐEN / MẤT FRAME ====================
            MAX_BLACK_RETRY = 8
            RETRY_DELAY = 0.3
            MAX_WAIT_RECONNECT = 12.0

            frame1 = None
            black_count = 0
            reconnect_requested = False

            for attempt in range(1, MAX_BLACK_RETRY + 1):
                current_cap = getattr(self, f"cap{cam_so}", cap)
                if current_cap is None and attempt == 1:
                    print(f"[CAM {cam_so}] cap None -> force reconnect trước khi kiểm tra frame")
                    self.force_reconnect_camera(cam_so)
                    reconnect_requested = True

                with self.frame_lock:
                    cached_frame = self.latest_frames.get(cam_so)

                if (
                        cached_frame is None
                        or self.is_black_image(cached_frame, threshold=12)
                        or self.is_too_bright(cached_frame)
                ):
                    black_count += 1
                    print(f"[CAM {cam_so}] ⚫ Ảnh đen/rỗng/chói (lần {black_count}/{MAX_BLACK_RETRY})")
                    time.sleep(RETRY_DELAY)
                    continue

                frame1 = cached_frame.copy()
                print(f"[CAM {cam_so}] ✅ Frame OK")
                break

            if frame1 is None or self.is_black_image(frame1) or self.is_too_bright(frame1):
                msg = f"CAM{cam_so} mất kết nối hoặc ảnh đen sau {MAX_BLACK_RETRY} lần kiểm tra"
                print(f"[WARNING] {msg} -> thử reconnect trước khi báo lỗi")
                if not reconnect_requested:
                    self.force_reconnect_camera(cam_so)

                print(f"[CAM {cam_so}] Đang chờ frame mới sau reconnect...")
                waited = 0.0
                while waited < MAX_WAIT_RECONNECT:
                    time.sleep(0.4)
                    waited += 0.4

                    with self.frame_lock:
                        cached_frame = self.latest_frames.get(cam_so)

                    if (
                            cached_frame is None
                            or self.is_black_image(cached_frame, threshold=12)
                            or self.is_too_bright(cached_frame)
                    ):
                        print(f"[CAM {cam_so}] Frame sau reconnect chưa ổn định ({waited:.1f}s)")
                        continue

                    frame1 = cached_frame.copy()
                    self.reconnect_waiting[cam_so] = False
                    self.cam_reconnect_attempts[cam_so] = 0
                    print(f"[CAM {cam_so}] ✅ Frame OK sau reconnect ({waited:.1f}s)")
                    break

                if frame1 is None or self.is_black_image(frame1) or self.is_too_bright(frame1):
                    reconnect_msg = f"CAM{cam_so} reconnect thất bại, vẫn không có frame ổn định"
                    print(f"[ERROR] {reconnect_msg}")
                    self.show_camera_error([reconnect_msg])
                    return

            # ====================== TIẾP TỤC XỬ LÝ ======================
            if cam_so in [0, 1, 2]:
                frame = cv2.rotate(frame1, cv2.ROTATE_180)
            else:
                frame = frame1

            self.executor_save.submit(self.save_picture, cam_so, frame, vitri)

            with self.allow_put_lock:
                if not self.allow_put:
                    return

            self.queue_xl_anh.put((frame, cam_so, vitri, toado, anhgoc, roi_large, *models))

            with self.queue_put_lock:
                if vitri == 1:
                    self.queue_put_count_vt1 += 1
                else:
                    self.queue_put_count_vt2 += 1

        except Exception as exc:
            self.log_event("ERROR", "CAMERA_CAPTURE_RUNTIME_ERROR", f"CAM{cam_so} VT{vitri}: {exc}")
            print(traceback.format_exc())

    def is_too_bright(self, frame, threshold=235):
        """Kiểm tra ảnh bị chói (quá sáng)"""
        if frame is None or frame.size == 0:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_value = np.mean(gray)
        return mean_value > threshold

    def force_reconnect_camera(self, cam_id):
        """Force reconnect camera"""
        if cam_id not in self.cam_reconnect_attempts:
            print(f"[WARNING] cam_id {cam_id} không tồn tại trong reconnect dict!")
            self.cam_reconnect_attempts[cam_id] = 0
            self.cam_reconnect_failed[cam_id] = 0
            self.reconnect_waiting[cam_id] = False

        print(f"[RECONNECT FORCE] CAM {cam_id} - Lần {self.cam_reconnect_attempts[cam_id] + 1}/{self.MAX_RECONNECT}")

        try:
            cap = getattr(self, f"cap{cam_id}", None)
            if cap is not None:
                cap.release()
        except:
            pass

        setattr(self, f"cap{cam_id}", None)
        with self.frame_lock:
            self.latest_frames[cam_id] = None  # ← Lưu ý: latest_frames cũng phải là key theo cam_id thật

        self.reconnect_waiting[cam_id] = True
        self.cam_reconnect_attempts[cam_id] += 1

        if self.cam_reconnect_attempts[cam_id] >= self.MAX_RECONNECT:
            print(f"[CAM {cam_id}] Đã force reconnect {self.cam_reconnect_attempts[cam_id]} lần")

    # ──────────────────────────────────────────────
    # ON CLOSING
    # ──────────────────────────────────────────────

    def on_closing(self):
        """Đóng app — set camera_running=False để tất cả reader thread tự thoát"""
        print("🛑 Shutting down application...")
        self.central_log_stop_event.set()
        try:
            if self.central_log_server_socket is not None:
                self.central_log_server_socket.close()
        except Exception:
            pass
        self.camera_running = False
        self.guithVT1 = False
        self.guithVT2 = False
        self.gui_kq = False
        self.gui_kqdocbarcode = False
        self.approval_card_stop_event.set()
        if self.approval_card_serial is not None:
            try:
                self.approval_card_serial.close()
            except Exception as exc:
                print(
                    f"Loi dong cong doc the xac nhan: "
                    f"port={self.APPROVAL_CARD_COM_PORT}, error={exc}"
                )

        time.sleep(0.5)

        for i in [0, 1, 2, 3, 4, 5, 6, 7, 24]:
            cap = getattr(self, f"cap{i}", None)
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
                setattr(self, f"cap{i}", None)

        # Shutdown each real executor exactly once (executor/executor_ai are aliases).
        for _executor in (
                self.executor_control, self.executor_camera, self.executor_process,
                self.executor_point, self.executor_save):
            try:
                _executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                _executor.shutdown(wait=False)
            except Exception:
                pass
        self.destroy()

    # ──────────────────────────────────────────────
    # UTILITIES
    # ──────────────────────────────────────────────

    def is_black_image(self, frame, threshold=25):  # Tăng lên 25
        if frame is None or frame.size == 0:
            return True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_value = np.mean(gray)
        # print(f"[DEBUG] CAM brightness = {mean_value:.1f}")   # Bật khi debug
        return mean_value < threshold

    def show_camera_error(self, error_list):
        for err in error_list:
            self.current_camera_errors.add(err)
            try:
                self.log_event("ERROR", "CAMERA_ERROR", err)
            except Exception:
                pass
        if self.camera_popup_showing:
            return
        self.camera_popup_showing = True

        def _show():
            try:
                msg = "\n".join(sorted(self.current_camera_errors))
                messagebox.showerror("LỖI CAMERA", msg)
            finally:
                self.current_camera_errors.clear()
                self.camera_popup_showing = False

        self.after(0, _show)

    def resolve(self, cam_ref):
        cameras = enumerate_cameras()
        loc_to_idx = {}
        for cam in cameras:
            loc = (cam["location_id"] or "").strip().upper()
            if loc and loc != "N/A":
                loc_to_idx[loc] = cam["index"]
        result = {}
        for cam_name, ref_loc in cam_ref.items():
            key = (ref_loc or "").strip().upper()
            result[cam_name] = loc_to_idx.get(key)
        return result

    def map_cam(self):
        resolved = self.resolve(self.CAM_LOCATION_REF)
        print("\n[2] Kết quả mapping:")
        print("-" * 40)
        for cam_name in sorted(resolved):
            idx = resolved[cam_name]
            status = f"{idx}" if idx is not None else "9999"
            print(f'"{cam_name}": {status},')
        print("-" * 40)
        self.cam0 = resolved.get("cam0", -1)
        self.cam1 = resolved.get("cam1", -1)
        self.cam2 = resolved.get("cam2", -1)
        self.cam3 = resolved.get("cam3", -1)
        self.cam4 = resolved.get("cam4", -1)
        self.cam5 = resolved.get("cam5", -1)
        self.cam6 = resolved.get("cam6", -1)
        self.cam7 = resolved.get("cam7", -1)
        self.cam24 = resolved.get("cam24", -1)
        print(f'{self.cam0},{self.cam1},{self.cam2},{self.cam3},{self.cam4},{self.cam5},{self.cam6},{self.cam7},{self.cam24}')

    def make_file(self):
        base_path = self.SAVE_ALL_DIR
        now = datetime.now()
        current_time = now.time()
        if dt_time(7, 0) <= current_time <= dt_time(19, 45):
            shift = "ca_ngay"
        elif current_time >= dt_time(20, 0) or current_time <= dt_time(6, 30):
            shift = "ca_dem"
        else:
            shift = "ngoai_ca"
        if shift == "ca_dem" and current_time <= dt_time(6, 30):
            save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            save_date = now.strftime("%Y-%m-%d")
        shift_path = os.path.join(base_path, save_date, shift)
        if not os.path.exists(shift_path):
            print(f"Tạo ca mới: {shift}")
            self.ghifile(0, 0, 0)
        os.makedirs(shift_path, exist_ok=True)

    def docfile(self):
        with open("sanluong.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.qty_ok = data["ok"]
        self.qty_ng = data["ng"]
        self.qty_all = data["all"]
        self.widget_station_infor.label_11.config(text=self.qty_ok)
        self.widget_station_infor.label_12.config(text=self.qty_ng)
        self.widget_station_infor.label_13.config(text=self.qty_all)
        with open("sanluong.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def ghifile(self, ok, ng, all):
        data = {"ok": ok, "ng": ng, "all": all}
        with open("sanluong.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def create_menu_bar(self):
        menu_bar = tk.Menu(self)

        home_menu = tk.Menu(menu_bar, tearoff=0)
        home_menu.add_command(label="Thống kê (O)", command=self.open_statistics_window)
        home_menu.add_command(label="Xác nhận NG (F1)", command=self.open_approval_window)
        home_menu.add_separator()
        home_menu.add_command(label="Quản lý lỗi / ErrorArchive", command=self.open_error_archive_manager)
        menu_bar.add_cascade(label="Home", menu=home_menu)

        mode_menu = tk.Menu(menu_bar, tearoff=0)
        mode_menu.add_command(label="RUN Mode", command=self.show_run)
        mode_menu.add_separator()

        market_menu = tk.Menu(mode_menu, tearoff=0)
        for market_code in VALID_MARKETS:
            market_menu.add_radiobutton(
                label=MARKET_DISPLAY[market_code],
                variable=self.market_var,
                value=market_code,
                command=lambda m=market_code: self.request_market_change(m),
            )
        mode_menu.add_cascade(label="Thị trường", menu=market_menu)
        menu_bar.add_cascade(label="Mode", menu=mode_menu)

        self.config(menu=menu_bar)

    def init_statistics_database(self):
        try:
            init_statistics_database()
        except Exception as exc:
            self.log_event("ERROR", "DATABASE_INIT_ERROR", f"Khoi tao DB that bai: {exc}")
            raise

    def create_inspection_check(self, barcode):
        return create_inspection_check(barcode)

    def update_current_final_status(self, final_status, serial_data):
        if self.PM:
            return None
        barcode = self.current_barcode
        check_no = self.current_check_no
        if not barcode:
            raise RuntimeError(
                f"Khong update final_status vi thieu barcode RUN: "
                f"barcode={barcode!r}, check_no={check_no!r}, serial_data={serial_data!r}, "
                f"final_status={final_status!r}, path={DATABASE_PATH}"
            )
        return update_final_status(
            barcode=barcode,
            final_status=final_status,
            check_no=check_no,
        )

    def record_current_pc_error(self, step, exc):
        if self.PM:
            return None
        print(
            f"Loi RUN PC1 khong ghi DB theo flow moi: step={step!r}, "
            f"barcode={self.current_barcode!r}, check_no={self.current_check_no!r}, "
            f"error={exc!r}, path={DATABASE_PATH}"
        )
        return None

    def update_current_shift_summary(self):
        production_date, shift, ok_count, ng_count = query_current_shift_summary()
        self.statistics_current_shift_var.set(f"Ca hien tai: {production_date} {shift}")
        self.statistics_current_ok_var.set(f"OK: {ok_count}")
        self.statistics_current_ng_var.set(f"NG: {ng_count}")

    def set_current_shift_statistics_filter(self):
        shift_info = ShiftSchedule.get_shift_info()
        self.statistics_date_from_var.set(shift_info["date"])
        self.statistics_date_to_var.set(shift_info["date"])
        self.statistics_shift_var.set(shift_info["shift"])
        self.statistics_filter_status_var.set("Tat ca")
        self.statistics_status_var.set("Hien thi du lieu ngay/ca hien tai")

    def set_current_shift_approval_filter(self):
        shift_info = ShiftSchedule.get_shift_info()
        self.approval_date_var.set(shift_info["date"])
        self.approval_shift_var.set(shift_info["shift"])

    def build_approval_display(self, row):
        return (
            f"{row['barcode']} | Lan {row['check_no']} | "
            f"Final={row['final_status']} | "
            f"{row['updated_at'] or ''}"
        )

    def format_approval_detail(self, row):
        return (
            f"ID: {row['id']}\n"
            f"Barcode: {row['barcode']}\n"
            f"Số lần kiểm tra: {row['check_no']}\n"
            f"Trạng thái: {row['final_status']}\n"
            f"Ca làm việc: {row['shift'] or ''}\n"
            f"Thời gian ghi nhận lần 1: {row['created_at'] or ''}\n"
            f"Thời gian cập nhật mới nhất: {row['updated_at'] or ''}"
        )

    def close_approval_window(self):
        if self.approval_window is not None and self.approval_window.winfo_exists():
            self.approval_window.destroy()
        self.approval_window = None
        self.approval_check_entry = None
        self.approval_operator_var = None
        self.approval_operator_entry = None
        self.approval_reason_combo = None
        self.approval_rows_by_display = {}

    def focus_approval_check_entry(self):
        if self.approval_check_entry is not None and self.approval_check_entry.winfo_exists():
            self.approval_check_entry.focus_force()
            self.approval_check_entry.icursor(tk.END)

    def fill_approval_operator_from_card(self, card):
        operator = card.strip()
        if not operator:
            raise ValueError(f"Du lieu nguoi xac nhan rong: card={card!r}")

        self.latest_approval_operator = operator
        if self.approval_operator_var is not None:
            self.approval_operator_var.set(operator)
        if self.approval_operator_entry is not None and self.approval_operator_entry.winfo_exists():
            self.approval_operator_entry.icursor(tk.END)
        if self.approval_reason_combo is not None and self.approval_reason_combo.winfo_exists():
            self.approval_reason_combo.focus_set()

    def _load_ng_confirm_user(self, card_id):
        """Doc moi JSON moi lan quet de danh sach user cap nhat ma khong can restart PC1."""
        card_id = str(card_id or "").strip()
        if not card_id:
            return None
        try:
            with open(NG_CONFIRM_USER_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            raise RuntimeError(
                f"Khong doc duoc danh sach user xac nhan NG: {NG_CONFIRM_USER_FILE}; error={exc}"
            ) from exc

        if not isinstance(data, dict) or not isinstance(data.get("users"), list):
            raise ValueError(
                f"File user khong dung cau truc, can root object + users list: {NG_CONFIRM_USER_FILE}"
            )

        for user in data["users"]:
            if not isinstance(user, dict):
                continue
            if str(user.get("card_id", "")).strip() == card_id:
                name = str(user.get("name", "")).strip()
                if not name:
                    raise ValueError(f"The {card_id} co trong danh sach nhung chua co Ho va ten")
                return user
        return None

    def _is_ng_confirmation_waiting(self):
        with self.ng_confirm_lock:
            return bool(self.ng_confirm_pending or self.ng_confirm_in_progress)

    def start_ng_confirmation_wait(self, barcode, check_no):
        """Bat trang thai cho quet the sau khi PLC tra ve RUN NG (0x17)."""
        barcode = str(barcode or "").strip()
        key = (barcode, int(check_no) if check_no is not None else None)
        with self.ng_confirm_lock:
            if self.ng_confirm_completed_key == key:
                print(f"[NG RFID] Bo qua 0x17 lap lai, row da xac nhan: {key}")
                return False
            if self.ng_confirm_pending and (self.ng_confirm_barcode, self.ng_confirm_check_no) == key:
                print(f"[NG RFID] Dang cho quet the, bo qua 0x17 lap lai: {key}")
                return False
            if self.ng_confirm_pending or self.ng_confirm_in_progress:
                print(
                    f"[NG RFID] Khong ghi de phien xac nhan dang cho: "
                    f"old={(self.ng_confirm_barcode, self.ng_confirm_check_no)} new={key}"
                )
                return False

            self.ng_confirm_pending = True
            self.ng_confirm_in_progress = False
            self.ng_confirm_barcode = barcode
            self.ng_confirm_check_no = key[1]
            self.ng_confirm_cycle_id = self.current_cycle_id
            self.ng_confirm_db_committed = False
            self.ng_confirm_db_name = None
            self.ng_confirm_db_at = None
            self.ng_confirm_db_card = None

        self.ui_queue.put({
            "type": "ng_confirm_wait",
            "barcode": barcode,
            "check_no": key[1],
        })
        print(f"[NG RFID] WAIT CARD barcode={barcode} check_no={key[1]}")
        return True

    def handle_card_scan(self, card_id):
        """Dieu phoi mot lan quet: uu tien xac nhan NG, neu khong thi giu flow F1 cu."""
        card_id = str(card_id or "").strip()
        if not card_id:
            return

        with self.ng_confirm_lock:
            waiting = self.ng_confirm_pending
            in_progress = self.ng_confirm_in_progress
            now_mono = time.monotonic()
            if (
                card_id == self.ng_confirm_last_card
                and now_mono - self.ng_confirm_last_card_at < NG_CONFIRM_CARD_DEBOUNCE_SEC
            ):
                print(f"[NG RFID] Bo frame trung lap card={card_id}")
                return
            self.ng_confirm_last_card = card_id
            self.ng_confirm_last_card_at = now_mono

            if waiting:
                if in_progress:
                    print("[NG RFID] Dang xu ly mot the khac, bo qua frame hien tai")
                    return
                self.ng_confirm_in_progress = True
                if hasattr(self, "executor"):
                    self.executor_control.submit(self._confirm_ng_card_worker, card_id)
                else:
                    threading.Thread(target=self._confirm_ng_card_worker, args=(card_id,), daemon=True).start()
                return

        # Khong co NG dang cho: giu chuc nang quet the cho cua so approve F1 cu.
        if self.approval_window is not None and self.approval_window.winfo_exists():
            self.fill_approval_operator_from_card(card_id)
        else:
            print(f"[RFID] Doc the {card_id}, hien khong co yeu cau xac nhan NG")

    def _confirm_ng_card_worker(self, card_id):
        """Validate user -> ghi DB -> moi gui 0x37. Fail thi van giu trang thai WAIT."""
        try:
            with self.ng_confirm_lock:
                if not self.ng_confirm_pending:
                    return
                barcode = self.ng_confirm_barcode
                check_no = self.ng_confirm_check_no
                db_committed = self.ng_confirm_db_committed
                db_card = self.ng_confirm_db_card
                db_name = self.ng_confirm_db_name
                db_at = self.ng_confirm_db_at

            if db_committed:
                # DB da ghi ma lan truoc gui serial that bai: chi cho cung the retry 0x37.
                if card_id != db_card:
                    raise PermissionError(
                        f"DB da ghi nguoi xac nhan {db_name}; vui long quet lai dung the da xac nhan de retry 0x37"
                    )
                user_name = db_name
                confirmed_at = db_at
            else:
                user = self._load_ng_confirm_user(card_id)
                if user is None:
                    self.ui_queue.put({
                        "type": "ng_confirm_invalid_card",
                        "card_id": card_id,
                    })
                    self.log_event("WARNING", "RFID_INVALID_CARD", f"The khong co trong danh sach: {card_id}")
                    print(f"[NG RFID] INVALID CARD: {card_id}")
                    return
                user_name = str(user.get("name", "")).strip()

                confirmed_at = confirm_ng_check(
                    barcode=barcode,
                    confirmed_by=user_name,
                    check_no=check_no,
                )
                with self.ng_confirm_lock:
                    self.ng_confirm_db_committed = True
                    self.ng_confirm_db_name = user_name
                    self.ng_confirm_db_at = confirmed_at
                    self.ng_confirm_db_card = card_id

            if not self._serial_write_safe(b"\x37", context="NG_RFID_CONFIRM"):
                raise RuntimeError("Serial PLC khong gui duoc 0x37")
            print(
                f"[NG RFID] CONFIRMED -> send 0x37 | barcode={barcode} "
                f"check_no={check_no} by={user_name} at={confirmed_at}"
            )

            with self.ng_confirm_lock:
                self.ng_confirm_pending = False
                self.ng_confirm_in_progress = False
                self.ng_confirm_completed_key = (barcode, check_no)

            self.ui_queue.put({
                "type": "ng_confirm_success",
                "name": user_name,
                "confirmed_at": confirmed_at,
                "barcode": barcode,
                "check_no": check_no,
            })
            if self.statistics_window is not None and self.statistics_window.winfo_exists():
                self.ui_queue.put({"type": "statistics_refresh_summary"})

        except PermissionError as exc:
            print(f"[NG RFID] DENIED: {exc}")
            self.ui_queue.put({"type": "ng_confirm_error", "message": str(exc)})
        except Exception as exc:
            print("[NG RFID] ERROR:")
            print(traceback.format_exc())
            self.ui_queue.put({
                "type": "ng_confirm_error",
                "message": str(exc),
            })
        finally:
            with self.ng_confirm_lock:
                if self.ng_confirm_pending:
                    self.ng_confirm_in_progress = False

    def read_approval_card_serial(self):
        """Doc the lien tuc va tu reconnect neu COM bi mat/tam thoi chua san sang."""
        last_error = None
        was_connected = False
        while not self.approval_card_stop_event.is_set():
            try:
                ser = self.approval_card_serial
                if ser is None or not getattr(ser, "is_open", False):
                    ser = serial.Serial(
                        port=self.APPROVAL_CARD_COM_PORT,
                        baudrate=self.APPROVAL_CARD_BAUD_RATE,
                        bytesize=8,
                        parity=serial.PARITY_NONE,
                        stopbits=serial.STOPBITS_ONE,
                        timeout=0.25,
                    )
                    self.approval_card_serial = ser

                if not was_connected:
                    self.log_event(
                        "INFO", "RFID_READER_CONNECTED",
                        f"port={self.APPROVAL_CARD_COM_PORT} baud={self.APPROVAL_CARD_BAUD_RATE}"
                    )
                    print(
                        f"[RFID] CONNECTED port={self.APPROVAL_CARD_COM_PORT} "
                        f"baud={self.APPROVAL_CARD_BAUD_RATE}"
                    )
                was_connected = True
                last_error = None
                self.approval_card_error = ""

                self.read_approval_card_serial_loop(
                    ser,
                    self.handle_card_scan,
                    stop_event=self.approval_card_stop_event,
                )
                break
            except Exception as exc:
                msg = str(exc)
                was_connected = False
                self.approval_card_error = (
                    f"Lỗi đọc thẻ: port={self.APPROVAL_CARD_COM_PORT}, "
                    f"baudrate={self.APPROVAL_CARD_BAUD_RATE}, error={msg}"
                )
                if msg != last_error:
                    self.log_event("ERROR", "RFID_READER_DISCONNECTED", self.approval_card_error)
                    print(f"[RFID] DISCONNECTED: {self.approval_card_error}")
                    self.ui_queue.put({
                        "type": "rfid_reader_disconnected",
                        "message": self.approval_card_error,
                    })
                    last_error = msg
                try:
                    if self.approval_card_serial is not None:
                        self.approval_card_serial.close()
                except Exception:
                    pass
                self.approval_card_serial = None

                # Sleep co the ngat som khi dong chuong trinh.
                for _ in range(10):
                    if self.approval_card_stop_event.is_set():
                        break
                    time.sleep(0.1)

    def open_approval_window(self, event=None):
        if self._is_ng_confirmation_waiting():
            messagebox.showwarning(
                "Đang chờ xác nhận NG",
                "Vui lòng quẹt thẻ xác nhận lỗi NG hiện tại trước khi mở chức năng duyệt NG.",
                parent=self,
            )
            return "break"
        if self.approval_window is not None and self.approval_window.winfo_exists():
            self.approval_window.lift()
            self.approval_window.focus_force()
            self.focus_approval_check_entry()
            return "break"

        window = tk.Toplevel(self)
        window.title("Xác nhận máy NG")
        window.geometry("900x500")
        window.minsize(760, 420)
        window.protocol("WM_DELETE_WINDOW", self.close_approval_window)
        self.approval_window = window
        self.set_current_shift_approval_filter()

        window.columnconfigure(1, weight=1)
        window.rowconfigure(3, weight=1)

        check_var = tk.StringVar()
        selected_check_var = tk.StringVar()
        operator_var = tk.StringVar(value=self.latest_approval_operator)
        self.approval_operator_var = operator_var
        reason_var = tk.StringVar()
        detail_var = tk.StringVar(value="")
        display_values = []
        check_search_after_id = {"id": None}
        approve_button_holder = {"button": None}

        filter_frame = tk.Frame(window, padx=12)
        filter_frame.grid(row=0, column=0, columnspan=2, sticky=tk.EW, pady=(12, 4))
        filter_frame.columnconfigure(1, weight=1)
        filter_frame.columnconfigure(3, weight=1)

        recent_dates = get_recent_production_dates()
        tk.Label(filter_frame, text="Ngày làm việc:", font=("Arial", 12)).grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        approval_date_combo = ttk.Combobox(
            filter_frame,
            textvariable=self.approval_date_var,
            values=recent_dates,
            state="readonly",
            width=14,
        )
        approval_date_combo.grid(row=0, column=1, sticky=tk.W, padx=(0, 12))

        tk.Label(filter_frame, text="Ca làm việc:", font=("Arial", 12)).grid(row=0, column=2, sticky=tk.W, padx=(0, 6))
        approval_shift_combo = ttk.Combobox(
            filter_frame,
            textvariable=self.approval_shift_var,
            values=("Tat ca", "ca_ngay", "ca_dem"),
            state="readonly",
            width=14,
        )
        approval_shift_combo.grid(row=0, column=3, sticky=tk.W, padx=(0, 12))

        tk.Label(window, text="Quét Barcode Máy NG:", font=("Arial", 12)).grid(row=1, column=0, sticky=tk.W, padx=12, pady=6)
        check_entry = tk.Entry(window, textvariable=check_var, font=("Arial", 12))
        check_entry.grid(row=1, column=1, sticky=tk.EW, padx=(0, 12), pady=6)
        self.approval_check_entry = check_entry

        detail_frame = tk.LabelFrame(window, text="Thông tin máy NG", padx=10, pady=8)
        detail_frame.grid(row=2, column=0, columnspan=2, sticky=tk.NSEW, padx=12, pady=6)
        detail_frame.columnconfigure(0, weight=1)
        detail_label = tk.Label(detail_frame, textvariable=detail_var, justify=tk.LEFT, anchor=tk.NW, wraplength=820)
        detail_label.grid(row=0, column=0, sticky=tk.NSEW)

        input_frame = tk.Frame(window, padx=12, pady=6)
        input_frame.grid(row=3, column=0, columnspan=2, sticky=tk.NSEW)
        input_frame.columnconfigure(1, weight=1)

        tk.Label(input_frame, text="Người xác nhận:", font=("Arial", 12)).grid(row=0, column=0, sticky=tk.W, padx=(0, 8),
                                                                         pady=6)
        operator_entry = tk.Entry(
            input_frame,
            textvariable=operator_var,
            font=("Arial", 12),
            width=40,
        )
        operator_entry.grid(row=0, column=1, sticky=tk.EW, pady=6)
        self.approval_operator_entry = operator_entry

        if self.approval_card_error:
            tk.Label(
                input_frame,
                text=f"Loi doc the: {self.approval_card_error}",
                font=("Arial", 10),
                fg="red",
                wraplength=700,
                justify=tk.LEFT,
            ).grid(row=1, column=1, sticky=tk.W, pady=(0, 6))

        tk.Label(input_frame, text="Lý do:", font=("Arial", 12)).grid(row=2, column=0, sticky=tk.W, padx=(0, 8), pady=6)
        reason_combo = ttk.Combobox(
            input_frame,
            textvariable=reason_var,
            values=APPROVAL_REASONS,
            state="readonly",
            width=80,
        )
        reason_combo.grid(row=2, column=1, sticky=tk.EW, pady=6)
        self.approval_reason_combo = reason_combo

        def set_approve_button_enabled(enabled):
            approve_button = approve_button_holder["button"]
            if approve_button is not None:
                approve_button.configure(state=tk.NORMAL if enabled else tk.DISABLED)

        def set_selected_approval(display):
            selected_check_var.set(display)
            row = self.approval_rows_by_display.get(display)
            if row is None:
                detail_var.set("Vui lòng chọn máy NG cần xác nhận")
                set_approve_button_enabled(False)
                return
            detail_var.set(self.format_approval_detail(row))
            set_approve_button_enabled(True)

        def clear_approval_selection(message):
            selected_check_var.set("")
            detail_var.set(message)
            set_approve_button_enabled(False)

        def apply_approval_search():
            check_search_after_id["id"] = None
            query = check_var.get().strip().lower()
            if not query:
                clear_approval_selection(
                    "Nhap barcode hoac thong tin may NG cần xác nhận."
                    if display_values else
                    "Không có máy NG phù hợp với điều kiện lọc"
                )
                return

            matches = [display for display in display_values if query in display.lower()]
            if not matches:
                clear_approval_selection("Không tìm thấy máy NG")
                return

            set_selected_approval(matches[0])

        def schedule_approval_search(*_args):
            after_id = check_search_after_id["id"]
            if after_id is not None:
                window.after_cancel(after_id)
            check_search_after_id["id"] = window.after(200, apply_approval_search)

        def refresh_approval_rows():
            rows = query_approvable_ng_checks(
                production_date=self.approval_date_var.get().strip(),
                shift=self.approval_shift_var.get().strip(),
            )
            self.approval_rows_by_display = {}
            display_values.clear()
            for row in rows:
                display = self.build_approval_display(row)
                self.approval_rows_by_display[display] = row
                display_values.append(display)
            check_var.set("")
            clear_approval_selection(
                "Nhap barcode hoac thong tin may NG cần xác nhận."
                if display_values else
                "Khong co may NG da hoan tat cần xác nhận trong ngay/ca dang loc."
            )

        def approve_selected(close_after_success=False):
            row = self.approval_rows_by_display.get(selected_check_var.get())
            approved_by = operator_var.get().strip()
            approved_reason = reason_var.get().strip()
            if row is None:
                messagebox.showerror("Chưa chọn máy NG", "Chua chon may NG cần xác nhận.", parent=window)
                return
            if not approved_by:
                messagebox.showerror("Thiếu thông tin người xác nhận", "Chưa chọn người xác nhận", parent=window)
                return
            self.latest_approval_operator = approved_by
            if not approved_reason:
                messagebox.showerror("Chưa có lý do xác nhận", "Vui lòng chọn lý do xác nhận máy NG", parent=window)
                return
            try:
                approve_ng_check_to_ok(
                    row["id"],
                    approved_by=approved_by,
                    approved_reason=approved_reason,
                )
                refresh_approval_rows()
                if self.statistics_window is not None and self.statistics_window.winfo_exists():
                    self.search_statistics()
                self.update_current_shift_summary()
                if close_after_success:
                    self.close_approval_window()
                    return
                messagebox.showinfo("Thành công", "Đã xác nhận máy NG", parent=window)
            except Exception as exc:
                messagebox.showerror("Loi approve", str(exc), parent=window)

        check_var.trace_add("write", schedule_approval_search)
        approval_date_combo.bind("<<ComboboxSelected>>", lambda _event=None: refresh_approval_rows())
        approval_shift_combo.bind("<<ComboboxSelected>>", lambda _event=None: refresh_approval_rows())
        reason_combo.bind("<<ComboboxSelected>>", lambda _event=None: approve_selected(close_after_success=True))

        button_frame = tk.Frame(window, padx=12, pady=10)
        button_frame.grid(row=4, column=0, columnspan=2, sticky=tk.E)
        tk.Button(button_frame, text="Tải lại", width=12, command=refresh_approval_rows).grid(row=0, column=0,
                                                                                              padx=(0, 8))
        approve_button_holder["button"] = tk.Button(
            button_frame,
            text="Approve",
            width=14,
            command=approve_selected,
            state=tk.DISABLED,
        )
        approve_button_holder["button"].grid(row=0, column=1, padx=(0, 8))
        tk.Button(button_frame, text="Đóng", width=12, command=self.close_approval_window).grid(row=0, column=2)

        refresh_approval_rows()
        window.after(0, self.focus_approval_check_entry)
        return "break"

    def open_statistics_window(self, event=None):
        if self.statistics_window is not None and self.statistics_window.winfo_exists():
            self.statistics_window.lift()
            self.statistics_window.focus_force()
            return "break"

        window = tk.Toplevel(self)
        window.title("Thống kê IS1200 Cell2")
        window.geometry("1500x650")
        window.minsize(1100, 500)
        window.protocol("WM_DELETE_WINDOW", self.close_statistics_window)
        self.statistics_window = window
        self.set_current_shift_statistics_filter()

        window.rowconfigure(1, weight=1)
        window.columnconfigure(0, weight=1)

        search_frame = tk.Frame(window, padx=10, pady=10)
        search_frame.grid(row=0, column=0, sticky=tk.EW)
        for col in (1, 3, 5):
            search_frame.columnconfigure(col, weight=1)

        tk.Label(search_frame, text="Barcode:", font=("Arial", 12)).grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        barcode_entry = tk.Entry(search_frame, textvariable=self.statistics_barcode_var, font=("Arial", 12))
        barcode_entry.grid(row=0, column=1, sticky=tk.EW, padx=(0, 12))
        barcode_entry.bind("<Return>", self.search_statistics)

        recent_dates = get_recent_production_dates()
        tk.Label(search_frame, text="Tu ngay:", font=("Arial", 12)).grid(row=0, column=2, sticky=tk.W, padx=(0, 6))
        date_from_combo = ttk.Combobox(
            search_frame,
            textvariable=self.statistics_date_from_var,
            values=recent_dates,
            state="readonly",
            width=14,
        )
        date_from_combo.grid(row=0, column=3, sticky=tk.W, padx=(0, 12))
        date_from_combo.bind("<<ComboboxSelected>>", self.search_statistics)

        tk.Label(search_frame, text="Den ngay:", font=("Arial", 12)).grid(row=0, column=4, sticky=tk.W, padx=(0, 6))
        date_to_combo = ttk.Combobox(
            search_frame,
            textvariable=self.statistics_date_to_var,
            values=recent_dates,
            state="readonly",
            width=14,
        )
        date_to_combo.grid(row=0, column=5, sticky=tk.W, padx=(0, 12))
        date_to_combo.bind("<<ComboboxSelected>>", self.search_statistics)

        tk.Label(search_frame, text="Ca:", font=("Arial", 12)).grid(row=1, column=0, sticky=tk.W, pady=(8, 0),
                                                                    padx=(0, 6))
        shift_combo = ttk.Combobox(
            search_frame,
            textvariable=self.statistics_shift_var,
            values=("Tat ca", "ca_ngay", "ca_dem"),
            state="readonly",
            width=14,
        )
        shift_combo.grid(row=1, column=1, sticky=tk.W, pady=(8, 0), padx=(0, 12))
        shift_combo.bind("<<ComboboxSelected>>", self.search_statistics)

        tk.Label(search_frame, text="Ket qua:", font=("Arial", 12)).grid(row=1, column=2, sticky=tk.W, pady=(8, 0),
                                                                         padx=(0, 6))
        status_combo = ttk.Combobox(
            search_frame,
            textvariable=self.statistics_filter_status_var,
            values=("Tat ca", "PENDING", "OK", "NG", "ERROR"),
            state="readonly",
            width=14,
        )
        status_combo.grid(row=1, column=3, sticky=tk.W, pady=(8, 0), padx=(0, 12))
        status_combo.bind("<<ComboboxSelected>>", self.search_statistics)

        tk.Button(search_frame, text="Loc", width=10, command=self.search_statistics).grid(row=1, column=4, pady=(8, 0),
                                                                                           padx=(0, 8))
        tk.Button(search_frame, text="Xoa loc", width=10, command=self.clear_statistics_search).grid(row=1, column=5,
                                                                                                     sticky=tk.W,
                                                                                                     pady=(8, 0))

        table_frame = tk.Frame(window, padx=10)
        table_frame.grid(row=1, column=0, sticky=tk.NSEW)
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        columns = (
            "stt",
            "barcode",
            "check_no",
            "shift",
            "final_status",
            "approved_by",
            "approved_at",
            "approved_reason",
            "created_at",
            "updated_at",
        )
        tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=18)
        y_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
        x_scroll = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        headings = {
            "stt": "STT",
            "barcode": "Barcode",
            "check_no": "Lan",
            "shift": "Ca",
            "final_status": "Tong",
            "approved_by": "Operator",
            "approved_at": "Approve time",
            "approved_reason": "Approve reason",
            "created_at": "Created",
            "updated_at": "Updated",
        }
        widths = {
            "stt": 50,
            "barcode": 160,
            "check_no": 55,
            "shift": 85,
            "final_status": 75,
            "approved_by": 150,
            "approved_at": 145,
            "approved_reason": 260,
            "created_at": 145,
            "updated_at": 145,
        }
        for column in columns:
            tree.heading(column, text=headings[column])
            tree.column(
                column,
                width=widths[column],
                minwidth=50,
                anchor=tk.CENTER if column == "stt" else tk.W,
                stretch=column in {"barcode", "approved_reason"},
            )

        tree.grid(row=0, column=0, sticky=tk.NSEW)
        y_scroll.grid(row=0, column=1, sticky=tk.NS)
        x_scroll.grid(row=1, column=0, sticky=tk.EW)
        self.statistics_tree = tree

        summary_frame = tk.Frame(window, padx=10, pady=6)
        summary_frame.grid(row=2, column=0, sticky=tk.EW)
        summary_frame.columnconfigure(3, weight=1)
        tk.Label(summary_frame, textvariable=self.statistics_current_shift_var, font=("Arial", 12, "bold")).grid(row=0,
                                                                                                                 column=0,
                                                                                                                 sticky=tk.W,
                                                                                                                 padx=(
                                                                                                                 0, 20))
        tk.Label(summary_frame, textvariable=self.statistics_current_ok_var, font=("Arial", 12, "bold"),
                 fg="green").grid(row=0, column=1, sticky=tk.W, padx=(0, 20))
        tk.Label(summary_frame, textvariable=self.statistics_current_ng_var, font=("Arial", 12, "bold"), fg="red").grid(
            row=0, column=2, sticky=tk.W)

        status_label = tk.Label(window, textvariable=self.statistics_status_var, anchor=tk.W, padx=10, pady=6)
        status_label.grid(row=3, column=0, sticky=tk.EW)

        self.search_statistics()
        return "break"

    def close_statistics_window(self):
        if self.statistics_window is not None and self.statistics_window.winfo_exists():
            self.statistics_window.destroy()
        self.statistics_window = None
        self.statistics_tree = None

    def clear_statistics_search(self):
        self.statistics_barcode_var.set("")
        self.set_current_shift_statistics_filter()
        self.search_statistics()

    def search_statistics(self, event=None):
        barcode = self.statistics_barcode_var.get().strip()
        date_from = self.statistics_date_from_var.get().strip()
        date_to = self.statistics_date_to_var.get().strip()
        shift = self.statistics_shift_var.get().strip()
        final_status = self.statistics_filter_status_var.get().strip()
        try:
            rows = query_statistics_checks(
                barcode=barcode,
                date_from=date_from,
                date_to=date_to,
                shift=shift,
                final_status=final_status,
            )
            self.update_current_shift_summary()
        except Exception as exc:
            messagebox.showerror("Loi tim kiem thong ke", str(exc), parent=self.statistics_window)
            return "break"

        if self.statistics_tree is None:
            raise RuntimeError("Khong tim thay bang hien thi thong ke de cap nhat ket qua")

        for item in self.statistics_tree.get_children():
            self.statistics_tree.delete(item)

        for index, row in enumerate(rows, start=1):
            self.statistics_tree.insert(
                "",
                tk.END,
                values=(
                    index,
                    row["barcode"],
                    row["check_no"],
                    row["shift"] or "",
                    row["final_status"],
                    row["approved_by"] or "",
                    row["approved_at"] or "",
                    row["approved_reason"] or "",
                    row["created_at"] or "",
                    row["updated_at"] or "",
                ),
            )

        self.statistics_status_var.set(
            f"So dong: {len(rows)} | barcode={barcode or 'Tat ca'} | "
            f"ngay={date_from or '...'}..{date_to or '...'} | ca={shift} | status={final_status}"
        )
        return "break"

    def Init_load_orb(self):
        try:
            paths = {
                "cam0_vt1": r"anhgoc\cam0vt1.jpg",
                "cam0_vt2": r"anhgoc\cam0vt2.jpg",
                "cam1_vt1": r"anhgoc\cam1vt1.jpg",
                "cam1_vt2": r"anhgoc\cam1vt2.jpg",
                "cam2_vt1": r"anhgoc\cam2vt1.jpg",
                "cam2_vt2": r"anhgoc\cam2vt2.jpg",
                "cam3_vt1": r"anhgoc\cam3vt1.jpg",
                "cam3_vt2": r"anhgoc\cam3vt2.jpg",
                "cam4_vt1": r"anhgoc\cam4vt1.jpg",
                "cam5_vt1": r"anhgoc\cam5vt1.jpg",
                "cam5_vt2": r"anhgoc\cam5vt2.jpg",
                "cam6_vt1": r"anhgoc\cam6vt1.jpg",
                "cam7_vt1": r"anhgoc\cam7vt1.jpg",
                "cam24_vt1": r"anhgoc\cam24vt1.jpg",

                "cam0vt2pm": r"orb_pm/cam0vt2.jpg",
                "cam1vt1pm": r"orb_pm/cam1vt1.jpg",
                "cam2vt2pm": r"orb_pm/cam2vt2.jpg",
                "cam3vt1pm": r"orb_pm/cam3vt1.jpg",
                "cam4vt1pm": r"orb_pm/cam4vt1.jpg",
                "cam5vt2pm": r"orb_pm/cam5vt2.jpg",
                "cam6vt1pm": r"orb_pm/cam6vt1.jpg",
                "cam7vt1pm": r"orb_pm/cam7vt1.jpg", }
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {name: executor.submit(self.load_orrigin_image_orb, path) for name, path in paths.items()}
                for name, future in futures.items():
                    img, kp, des = future.result()
                    setattr(self, f"anh_goc_{name}", img)
                    setattr(self, f"kp_{name}", kp)
                    setattr(self, f"des_{name}", des)
        except Exception as exc:
            self.log_event("ERROR", "ORB_REFERENCE_LOAD_ERROR", f"Loi load anh ORB/reference: {exc}")
            print(traceback.format_exc())

    def load_orrigin_image_orb(self, path):
        ref_img = cv2.imread(path)
        ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
        kp1, des1 = self.orb.detectAndCompute(ref_gray, None)
        return ref_img, kp1, des1

    def Init_orb(self):
        self.orb = cv2.ORB_create(nfeatures=500, fastThreshold=10, edgeThreshold=15)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def compute_orb_dxdy(self, gray_ref, gray_new, roi_large):
        zones = []
        for zone in roi_large:
            x, y, w, h = zone["xywh"]
            ref_zone = gray_ref[y:y + h, x:x + w]
            new_zone = gray_new[y:y + h, x:x + w]
            kp1, des1 = self.orb.detectAndCompute(ref_zone, None)
            kp2, des2 = self.orb.detectAndCompute(new_zone, None)
            if des1 is None or des2 is None:
                zone["dxdy"] = (0.0, 0.0)
                continue
            matches = self.bf.match(des1, des2)
            if len(matches) < 20:
                zone["dxdy"] = (0.0, 0.0)
                continue
            dxs, dys = [], []
            for m in matches:
                x1, y1 = kp1[m.queryIdx].pt
                x2, y2 = kp2[m.trainIdx].pt
                dxs.append(x2 - x1)
                dys.append(y2 - y1)
            zone["dxdy"] = (float(np.median(dxs)), float(np.median(dys)))
            zones.append(zone)
        return zones

    def draw_orb_zones(self, img, zones, cam):
        for z in zones:
            x, y, w, h = z["xywh"]
            dx, dy = z.get("dxdy", (0.0, 0.0))
            color = (0, 255, 255) if abs(dx) < 1 and abs(dy) < 1 else (255, 255, 0)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, f"CAM{cam} dx={dx:.1f}, dy={dy:.1f}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    def warmup_yolo_openvino_fast(self, model, name, index, total):
        try:
            if not isinstance(model, YOLO):
                return
            t0 = time.time()
            try:
                ov_model = model.model.model
                dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
                ov_model(dummy)
            except Exception:
                dummy = np.zeros((224, 224, 3), dtype=np.uint8)
                model.predict(dummy, imgsz=224, verbose=False)
            cost = round(time.time() - t0, 3)
            percent = int((index + 1) * 100 / total)
            print(f"[WARMUP] {name:12s} | {index + 1}/{total} | {percent}% | {cost}s")
        except Exception as e:
            self.log_event("ERROR", "MODEL_WARMUP_ERROR", f"{name}: {e}")
            print(f"[WARMUP-ERROR] {name}: {e}")

    def warmup_all_models(self):
        print("🔥 WARMUP FAST MODE")
        starttime = time.time()
        all_models = [
            ("model_CAM0_0", self.model_CAM0_0),
            ("model_CAM0_1", self.model_CAM0_1),
            ("model_CAM0VT1_2", self.model_CAM0VT1_2),
            ("model_CAM1_0", self.model_CAM1_0),
            ("model_CAM1VT1_1", self.model_CAM1VT1_1),
            ("model_CAM2_0", self.model_CAM2_0),
            ("model_CAM2VT1_1", self.model_CAM2VT1_1),
            ("model_CAM2VT1_4", self.model_CAM2VT1_4),
            ("model_CAM2VT2_5", self.model_CAM2VT2_5),
            ("model_CAM2_2", self.model_CAM2_2),
            ("model_CAM2_3", self.model_CAM2_3),
            ("model_CAM3_0", self.model_CAM3_0),
            ("model_CAM3_1", self.model_CAM3_1),
            ("model_CAM4_0", self.model_CAM4_0),
            ("model_CAM4_1", self.model_CAM4_1),
            ("model_CAM4_2", self.model_CAM4_2),

            ("model_CAM5_1", self.model_CAM5_1),

            ("model_CAM5VT2_0", self.model_CAM5VT2_0),
            ("model_CAM5VT2_1", self.model_CAM5VT2_1),
            ("model_CAM5VT2_2", self.model_CAM5VT2_2),

            ("model_CAM6_0", self.model_CAM6_0),
            ("model_CAM6_1", self.model_CAM6_1),
            ("model_CAM7_0", self.model_CAM7_0),
            ("model_CAM24VT1_0", self.model_CAM24VT1_0),
            ("model_CAM24VT1_1", self.model_CAM24VT1_1),

            ("model_CAM0_0_PM", self.model_CAM0_0_PM),
            ("model_CAM0_1_PM", self.model_CAM0_1_PM),
            ("model_CAM1_0_PM", self.model_CAM1_0_PM),
            ("model_CAM2_3_PM", self.model_CAM2_3_PM),
            ("model_CAM3_0_PM", self.model_CAM3_0_PM),
            ("model_CAM3_1_PM", self.model_CAM3_1_PM),
            ("model_CAM4_0_PM", self.model_CAM4_0_PM),
            ("model_CAM5_0_PM", self.model_CAM5_0_PM),
            ("model_CAM5_1_PM", self.model_CAM5_1_PM),
            ("model_CAM6_0_PM", self.model_CAM6_0_PM),
            ("model_CAM7_0_PM", self.model_CAM7_0_PM),
            ("model_CAM7_1_PM", self.model_CAM7_1_PM),
        ]
        all_models = [(n, m) for n, m in all_models if isinstance(m, YOLO)]
        total = len(all_models)
        with ThreadPoolExecutor(max_workers=2) as exe:
            futures = [exe.submit(self.warmup_yolo_openvino_fast, m, n, i, total) for i, (n, m) in
                       enumerate(all_models)]
            for f in as_completed(futures):
                f.result()
        print("✅ WARMUP DONE")
        print(f'thoigian={time.time() - starttime:.2f}s')

    def load_model_patchcore(self, model_path):
        try:
            model = PatchCore(device=self.DEVICE)
            model.load(model_path)
            model.eval()
            return model
        except Exception as e:
            self.log_event("ERROR", "PATCHCORE_LOAD_ERROR", f"{model_path}: {e}")
            print(f"Load patchcore failed: {e}")
            return None

    def Init_load_all_models_patchcore(self):
        model_paths = {
            "model_CAM1vt1_D1_patchcore": r"mode_patchcore/cam1_vt1_d1.pth",
            "model_CAM4vt1_D2_patchcore": r"mode_patchcore/cam4_vt1_d2.pth",
            "model_CAM0vt2_D1_patchcore": r"mode_patchcore/cam0_vt2_d1.pth",
            "model_CAM0vt2_D11_patchcore": r"mode_patchcore/cam0_vt2_d11.pth",
        }
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {key: executor.submit(self.load_model_patchcore, path) for key, path in model_paths.items()}
            for key, future in futures.items():
                try:
                    model = future.result()
                    setattr(self, key, model if isinstance(model, PatchCore) else None)
                    print(f"{key} {'loaded ✅' if model else 'load FAILED'}")
                except Exception as e:
                    print(f"{key} ERROR: {e}")
                    setattr(self, key, None)

    def load_coordinates(self, path):
        with open(path) as f:
            lines = f.readlines()
            return [json.loads(line.strip()) for line in lines]

    def Init_load_toado(self):
        try:
            toado_paths = {
                'toado_CAM0_VT1': r"point_config/cam0vt1.txt",
                'toado_CAM1_VT1': r"point_config/cam1vt1.txt",
                'toado_CAM2_VT1': r"point_config/cam2vt1.txt",
                'toado_CAM3_VT1': r"point_config/cam3vt1.txt",
                'toado_CAM4_VT1': r"point_config/cam4vt1.txt",
                'toado_CAM5_VT1': r"point_config/cam5vt1.txt",
                'toado_CAM6_VT1': r"point_config/cam6vt1.txt",
                'toado_CAM7_VT1': r"point_config/cam7vt1.txt",
                'toado_CAM24_VT1': r"point_config/cam24vt1.txt",

                'toado_CAM0_VT2': r"point_config/cam0vt2.txt",
                'toado_CAM1_VT2': r"point_config/cam1vt2.txt",
                'toado_CAM2_VT2': r"point_config/cam2vt2.txt",
                'toado_CAM3_VT2': r"point_config/cam3vt2.txt",
                'toado_CAM5_VT2': r"point_config/cam5vt2.txt",

                'toado_CAM0_VT2_PM': r"point_config_PM/cam0vt2.txt",
                'toado_CAM1_VT1_PM': r"point_config_PM/cam1vt1.txt",
                'toado_CAM2_VT2_PM': r"point_config_PM/cam2vt2.txt",
                'toado_CAM3_VT1_PM': r"point_config_PM/cam3vt1.txt",
                'toado_CAM4_VT1_PM': r"point_config_PM/cam4vt1.txt",
                'toado_CAM5_VT2_PM': r"point_config_PM/cam5vt2.txt",
                'toado_CAM6_VT1_PM': r"point_config_PM/cam6vt1.txt",
                'toado_CAM7_VT1_PM': r"point_config_PM/cam7vt1.txt", }
            with ThreadPoolExecutor(max_workers=12) as executor:
                futures = {key: executor.submit(self.load_coordinates, path) for key, path in toado_paths.items()}
                for key, future in futures.items():
                    setattr(self, key, future.result())
                    print(f"{key} loaded ✅")
            print("Init tọa độ OK ✅")
        except Exception as exc:
            self.log_event("ERROR", "POINT_CONFIG_LOAD_ERROR", f"Loi load point_config/toado: {exc}")
            print(traceback.format_exc())

    def load_model(self, model_path):
        return YOLO(model_path, task='classify')

    def Init_load_all_models(self):
        model_paths = {
            'model_CAM0_0': r'model/openvinos/cam0_0_openvino_model',
            'model_CAM0_1': r'model/openvinos/cam0_1_openvino_model',
            'model_CAM0VT1_2': r'model/openvinos/cam0vt1_2_openvino_model',
            'model_CAM1_0': r'model/openvinos/cam1_0_openvino_model',
            'model_CAM1VT1_1': r'model/openvinos/cam1vt1_1_openvino_model',
            'model_CAM2_0': r'model/openvinos/cam2_0_openvino_model',
            'model_CAM2VT1_1': r'model/openvinos/cam2vt1_1_openvino_model',
            'model_CAM2VT1_4': r'model/openvinos/cam2vt1_4_openvino_model',
            'model_CAM2VT2_5': r'model/openvinos/cam2vt2_5_openvino_model',
            'model_CAM2_2': r'model/openvinos/cam2_2_openvino_model',
            'model_CAM2_3': r'model/openvinos/cam2_3_openvino_model',
            'model_CAM3_0': r'model/openvinos/cam3_0_openvino_model',
            'model_CAM3_1': r'model/openvinos/cam3_1_openvino_model',
            'model_CAM4_0': r'model/openvinos/cam4_0_openvino_model',
            'model_CAM4_1': r'model/openvinos/cam4_1_openvino_model',
            'model_CAM4_2': r'model/openvinos/cam4_2_openvino_model',

            'model_CAM5VT1_0': r'model/openvinos/cam5vt1_0_openvino_model',
            'model_CAM5_1': r'model/openvinos/cam5_1_openvino_model',

            'model_CAM5VT2_0': r'model/openvinos/cam5vt2_0_openvino_model',
            'model_CAM5VT2_1': r'model/openvinos/cam5vt2_1_openvino_model',
            'model_CAM5VT2_2': r'model/openvinos/cam5vt2_2_openvino_model',

            'model_CAM6_0': r'model/openvinos/cam6_0_openvino_model',
            'model_CAM6_1': r'model/openvinos/cam6_0_openvino_model',
            'model_CAM7_0': r"model/openvinos/cam7_0_openvino_model",
            'model_CAM24VT1_0': r'model/openvinos/cam24vt1_0_openvino_model',
            'model_CAM24VT1_1': r'model/openvinos/cam24vt1_1_openvino_model',

            'model_CAM0_0_PM': r'model_PM/openvinos/cam0_0_openvino_model',
            'model_CAM0_1_PM': r'model_PM/openvinos/cam0_1_openvino_model',
            'model_CAM1_0_PM': r'model_PM/openvinos/cam1_0_openvino_model',
            'model_CAM2_3_PM': r'model_PM/openvinos/cam2_3_openvino_model',
            'model_CAM3_0_PM': r'model_PM/openvinos/cam3_0_openvino_model',
            'model_CAM3_1_PM': r'model_PM/openvinos/cam3_1_openvino_model',
            'model_CAM4_0_PM': r'model_PM/openvinos/cam4_0_openvino_model',
            'model_CAM5_0_PM': r'model_PM/openvinos/cam5_0_openvino_model',
            'model_CAM5_1_PM': r'model_PM/openvinos/cam5_1_openvino_model',
            'model_CAM6_0_PM': r'model_PM/openvinos/cam6_0_openvino_model',
            'model_CAM7_0_PM': r'model_PM/openvinos/cam7_0_openvino_model',
            'model_CAM7_1_PM': r'model_PM/openvinos/cam7_1_openvino_model',

        }
        with ThreadPoolExecutor(max_workers=30) as executor:
            futures = {key: executor.submit(self.load_model, path) for key, path in model_paths.items()}
            for key, future in futures.items():
                try:
                    model = future.result()
                    setattr(self, key, model if isinstance(model, YOLO) else None)
                    print(f"{key} {'loaded ✅' if isinstance(model, YOLO) else 'load FAILED'}")
                except Exception as e:
                    self.log_event("ERROR", "MODEL_LOAD_ERROR", f"{key}: {e}")
                    print(f"{key} ERROR: {e}")
                    setattr(self, key, None)
        print("Init models OK")

    def save_total_check(self):
        data = {
            "total_check": self.qty_all,
            "qty_ok": self.qty_ok,
            "qty_ng": self.qty_ng,
            "last_reset_date": self.last_reset_date.strftime("%Y-%m-%d")
        }
        with open("point_config/config.json", "w") as f:
            json.dump(data, f)

    def _new_cycle_id(self):
        return f"IS1200-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{uuid.uuid4().hex[:6]}"

    def prepare_cluster_cycle(self, barcode, check_no):
        """Tạo cycle_id tại PC1 và reset trạng thái đồng bộ trước khi phát START_CYCLE."""
        cycle_id = self._new_cycle_id()
        with self.cycle_lock:
            self.current_cycle_id = cycle_id
            self.cycle_context[cycle_id] = {
                "barcode": barcode,
                "check_no": check_no,
                "market": self.market_mode,
                "created_at": datetime.now(),
                "raw_frames": {},
                "ng_by_cam": {},
                "ng_events": {},
                "archive_paths": {},
                "archive_pending": set(),
            }
            # Giữ các cycle gần nhất để ảnh đến trễ vẫn map đúng barcode.
            while len(self.cycle_context) > 50:
                oldest = next(iter(self.cycle_context))
                if oldest == cycle_id:
                    break
                self.cycle_context.pop(oldest, None)

        with self.cluster_done_lock:
            self.pc1_local_done = False
            self.pc1_local_has_ng = False
            self.pc2_cycle_done = False
            self.pc3_cycle_done = False
            self.remote_cycle_has_ng = {"PC2": False, "PC3": False}
            self._cluster_finalize_fired = False
        with self.cluster_ng_lock:
            self.cluster_ng_frames = {}
        return cycle_id

    def get_cycle_context(self, cycle_id):
        with self.cycle_lock:
            return self.cycle_context.get(cycle_id)

    def send_start_cycle(self, barcode, cycle_id):
        """PC1 phát barcode một lần; ảnh về sau chỉ mang cycle_id, không lặp barcode."""
        payload = json.dumps({
            "type": "START_CYCLE",
            "cycle_id": cycle_id,
            "barcode": barcode,
            "market": self.market_mode,
        }, ensure_ascii=False)
        self.send_direct_all(payload)

    def on_image_received(self, pc_id, cam, vitri, kind, is_ng, frame_bgr,
                          cycle_id=None, ng_points=None):
        """Nhận full-size RAW/PROC từ PC2/PC3 và lưu tập trung trên PC1."""
        try:
            if pc_id not in ("PC2", "PC3"):
                print(f"[PC1] Bỏ ảnh từ pc lạ: {pc_id}")
                return
            ctx = self.get_cycle_context(cycle_id)
            if ctx is None:
                print(f"[PC1] Bỏ ảnh không map được cycle: pc={pc_id} cycle={cycle_id}")
                return
            barcode = ctx["barcode"]

            if kind == "raw":
                self.executor_save.submit(self.save_picture, cam, frame_bgr.copy(), vitri, barcode)
                # Giữ RAW trong RAM đến khi proc metadata NG đến để dựng ErrorArchive.
                self._register_ng_camera(
                    cycle_id, pc_id, cam, vitri,
                    raw_frame=frame_bgr, ng_details=None
                )
                return

            if kind != "proc":
                print(f"[PC1] kind ảnh không hỗ trợ: {kind}")
                return

            with self.latest_proc_lock:
                self.latest_proc_frames[pc_id][(cam, vitri)] = frame_bgr.copy()

            if is_ng:
                self.executor_save.submit(self.save_picture_ng, cam, frame_bgr.copy(), vitri, barcode)
                if cycle_id == self.current_cycle_id:
                    key = f"{pc_id}_CAM{cam}_VT{vitri}"
                    with self.cluster_ng_lock:
                        self.cluster_ng_frames[key] = frame_bgr.copy()

                details = list(ng_points or [])
                if not details:
                    print(
                        f"[PC1] CẢNH BÁO: {pc_id} CAM{cam} VT{vitri} báo NG nhưng không có ng_points; "
                        f"không thể tạo ErrorArchive/DB chi tiết cho camera này."
                    )
                self._register_ng_camera(
                    cycle_id, pc_id, cam, vitri,
                    raw_frame=None, ng_details=details
                )
        except Exception:
            print(traceback.format_exc())

    def on_cycle_done_received(self, pc_id, cycle_id=None, has_ng=None):
        """Nhận kết quả worker. CYCLE_DONE cũ không được phép chốt cycle mới."""
        try:
            if cycle_id != self.current_cycle_id:
                print(
                    f"[PC1] CYCLE_DONE cũ/không khớp, bỏ qua: "
                    f"pc={pc_id} cycle={cycle_id} active={self.current_cycle_id}"
                )
                return
            with self.cluster_done_lock:
                if pc_id == "PC2":
                    self.pc2_cycle_done = True
                    self.remote_cycle_has_ng["PC2"] = bool(has_ng)
                elif pc_id == "PC3":
                    self.pc3_cycle_done = True
                    self.remote_cycle_has_ng["PC3"] = bool(has_ng)
                else:
                    return
            self._maybe_finalize_cluster(cycle_id)
        except Exception:
            print(traceback.format_exc())

    def _maybe_finalize_cluster(self, cycle_id):
        with self.cluster_done_lock:
            all_done = self.pc1_local_done and self.pc2_cycle_done and self.pc3_cycle_done
            should_fire = (
                cycle_id == self.current_cycle_id
                and all_done
                and not self._cluster_finalize_fired
            )
            if should_fire:
                self._cluster_finalize_fired = True
        if should_fire:
            self.ui_queue.put({"type": "cluster_finalize", "cycle_id": cycle_id})

    def _finalize_cluster_cycle(self, cycle_id):
        """Chốt kết quả 3 PC sau khi đủ PC1 local + PC2 + PC3."""
        if cycle_id != self.current_cycle_id:
            return
        with self.cluster_done_lock:
            cluster_ng = (
                self.pc1_local_has_ng
                or self.remote_cycle_has_ng.get("PC2", False)
                or self.remote_cycle_has_ng.get("PC3", False)
            )

        with self.cluster_ng_lock:
            frames_snapshot = dict(self.cluster_ng_frames)
        with self.ng_frames_lock:
            for key, frame in self.ng_frames.items():
                frames_snapshot[f"PC1_{key}"] = frame.copy()

        # Ghi DB chi tiết sau khi worker đã ACK hết ảnh và ErrorArchive đã được dựng.
        try:
            self._flush_cycle_ng_events_to_db(cycle_id)
        except Exception:
            print("[PC1] Lỗi ghi DB inspection_ng_events:")
            print(traceback.format_exc())
        finally:
            with self.cycle_lock:
                ctx = self.cycle_context.get(cycle_id)
                if ctx is not None:
                    ctx["raw_frames"].clear()
                    ctx["ng_by_cam"].clear()
                    ctx["archive_pending"].clear()

        if cluster_ng:
            self.qty_ng += 1
            result = "NG"
        else:
            self.qty_ok += 1
            result = "OK"
        self.qty_all += 1
        self.ghifile(self.qty_ok, self.qty_ng, self.qty_all)
        self.ui_queue.put({"type": "counter", "ok": self.qty_ok, "ng": self.qty_ng, "all": self.qty_all})
        self.ui_queue.put({"type": "final_result", "result": result})

        if frames_snapshot:
            grid_img = self.build_ng_grid(frames_snapshot)
            if grid_img is not None:
                self.last_cluster_grid_img = grid_img.copy()
                self.ui_queue.put({"type": "ng_grid", "frame": grid_img})
        else:
            self.last_cluster_grid_img = None

        print(
            f"[PC1] CLUSTER DONE cycle={cycle_id} result={result} "
            f"PC1_NG={self.pc1_local_has_ng} PC2_NG={self.remote_cycle_has_ng.get('PC2')} "
            f"PC3_NG={self.remote_cycle_has_ng.get('PC3')}"
        )

    def _make_ng_detail(self, point, newbox):
        """Chuẩn hóa metadata lỗi; TAG thiếu -> NAME, LEVEL thiếu/sai -> 0."""
        point_no = int(point.get("POINT", 0))
        name = str(point.get("NAME") or f"D{point_no}")
        tag = str(point.get("TAG") or name)
        try:
            level = int(point.get("LEVEL", 0) or 0)
        except (TypeError, ValueError):
            level = 0
        x, y, size = newbox
        return {
            "point": point_no,
            "name": name,
            "tag": tag,
            "level": level,
            "x": int(x),
            "y": int(y),
            "size": int(size),
        }

    @staticmethod
    def _safe_path_part(value):
        text = str(value or "UNKNOWN")
        return re.sub(r'[<>:"/\\|?*]+', '_', text).strip() or "UNKNOWN"

    def _register_ng_camera(self, cycle_id, pc_id, cam, vitri, raw_frame=None, ng_details=None):
        """Ghép RAW + metadata NG theo cycle/camera rồi dựng ErrorArchive khi đủ dữ liệu."""
        if not cycle_id:
            return
        new_ui_rows = []
        key = (str(pc_id), int(cam), int(vitri))
        with self.cycle_lock:
            ctx = self.cycle_context.get(cycle_id)
            if ctx is None:
                return
            if raw_frame is not None:
                ctx["raw_frames"][key] = raw_frame.copy()
            if ng_details is not None:
                ctx["ng_by_cam"][key] = list(ng_details)
                for detail in ng_details:
                    point_no = int(detail.get("point", 0))
                    name = str(detail.get("name") or f"D{point_no}")
                    tag = str(detail.get("tag") or name)
                    try:
                        level = int(detail.get("level", 0) or 0)
                    except (TypeError, ValueError):
                        level = 0
                    event_key = (str(pc_id), int(cam), int(vitri), point_no)
                    is_new = event_key not in ctx["ng_events"]
                    ctx["ng_events"][event_key] = {
                        "cycle_id": cycle_id,
                        "barcode": ctx["barcode"],
                        "check_no": int(ctx.get("check_no") or 1),
                        "pc": str(pc_id),
                        "cam": int(cam),
                        "vitri": int(vitri),
                        "point": point_no,
                        "name": name,
                        "tag": tag,
                        "level": level,
                        "image_path": ctx["archive_paths"].get(key, ""),
                        "created_at": ctx["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    if is_new and cycle_id == self.current_cycle_id and str(pc_id) != "PC1":
                        new_ui_rows.append({
                            "text": f"{tag} - {pc_id} CAM{cam} VT{vitri} (D{point_no}, L{level})",
                            "pc_id": str(pc_id), "cam": int(cam), "vitri": int(vitri),
                            "point": point_no, "tag": tag, "level": level,
                        })

        for item in new_ui_rows:
            payload = {"type": "ng_point"}
            payload.update(item)
            self.ui_queue.put(payload)
        self._try_save_error_archive(cycle_id, key)

    def _try_save_error_archive(self, cycle_id, key):
        with self.cycle_lock:
            ctx = self.cycle_context.get(cycle_id)
            if ctx is None:
                return None
            if ctx["archive_paths"].get(key):
                return ctx["archive_paths"][key]
            if key in ctx["archive_pending"]:
                return None
            raw = ctx["raw_frames"].get(key)
            details = ctx["ng_by_cam"].get(key)
            if raw is None or not details:
                return None
            ctx["archive_pending"].add(key)
            barcode = ctx["barcode"]
            created_at = ctx["created_at"]
            raw_copy = raw.copy()
            detail_copy = [dict(x) for x in details]

        pc_id, cam, vitri = key
        try:
            path = self.save_error_archive(
                cycle_id, barcode, pc_id, cam, vitri,
                raw_copy, detail_copy, created_at
            )
        except Exception as exc:
            self.log_event("ERROR", "ERRORARCHIVE_SAVE_ERROR", f"cycle={cycle_id} key={key}: {exc}")
            print(f"[PC1] Lỗi tạo ErrorArchive cycle={cycle_id} {key}:")
            print(traceback.format_exc())
            path = ""

        with self.cycle_lock:
            ctx = self.cycle_context.get(cycle_id)
            if ctx is None:
                return path or None
            ctx["archive_pending"].discard(key)
            # Giải phóng frame full-size ngay sau khi đã thử tạo archive để không giữ RAM nhiều cycle.
            ctx["raw_frames"].pop(key, None)
            ctx["ng_by_cam"].pop(key, None)
            if path:
                ctx["archive_paths"][key] = path
                for event_key, event in ctx["ng_events"].items():
                    if event_key[:3] == key:
                        event["image_path"] = path
        return path or None

    def save_error_archive(self, cycle_id, barcode, pc_id, cam, vitri,
                           raw_frame, ng_details, created_at=None):
        """Lưu ảnh full-size chỉ vẽ ROI NG đỏ; tuyệt đối không vẽ ROI OK xanh."""
        if raw_frame is None or getattr(raw_frame, "size", 0) == 0:
            raise ValueError("raw_frame ErrorArchive rỗng")
        if not ng_details:
            return ""

        created_at = created_at or datetime.now()
        shift_info = ShiftSchedule.get_shift_info(created_at)
        save_dir = os.path.join(
            self.ERROR_ARCHIVE_DIR,
            shift_info["date"],
            shift_info["shift"],
            self._safe_path_part(barcode),
        )
        os.makedirs(save_dir, exist_ok=True)

        archive = raw_frame.copy()
        h, w = archive.shape[:2]
        for detail in ng_details:
            x = max(0, min(int(detail.get("x", 0)), max(0, w - 2)))
            y = max(0, min(int(detail.get("y", 0)), max(0, h - 2)))
            size = max(1, int(detail.get("size", 1)))
            x2 = min(max(x + 1, x + size), w - 1)
            y2 = min(max(y + 1, y + size), h - 1)
            cv2.rectangle(archive, (x, y), (x2, y2), (0, 0, 255), 5)

        filename = (
            f"{self._safe_path_part(pc_id)}_CAM{int(cam)}_VT{int(vitri)}_"
            f"{self._safe_path_part(cycle_id)}.jpg"
        )
        full_path = os.path.join(save_dir, filename)
        if not cv2.imwrite(full_path, archive):
            raise IOError(f"cv2.imwrite ErrorArchive thất bại: {full_path}")
        print(f"[ErrorArchive] Saved: {full_path}")
        return full_path

    def _flush_cycle_ng_events_to_db(self, cycle_id):
        with self.cycle_lock:
            ctx = self.cycle_context.get(cycle_id)
            if ctx is None:
                return 0
            events = [dict(event) for event in ctx["ng_events"].values()]
        if not events:
            return 0
        missing = [e for e in events if not e.get("image_path")]
        if missing:
            self.log_event(
                "WARNING", "ERRORARCHIVE_MISSING_IMAGE",
                f"{len(missing)}/{len(events)} NG event chua co ErrorArchive; van ghi DB"
            )
            print(
                f"[PC1] CẢNH BÁO: {len(missing)}/{len(events)} NG event chưa có ErrorArchive "
                f"(thường do RAW truyền lỗi); vẫn ghi DB để không mất lịch sử lỗi."
            )
        count = insert_ng_events(events)
        print(f"[PC1] Đã ghi {count} NG event vào DB cho cycle={cycle_id}")
        return count

    def show_pc_cam_image(self, pc_id, cam, vitri):
        with self.latest_proc_lock:
            frame = self.latest_proc_frames.get(pc_id, {}).get((cam, vitri))
        if frame is None:
            self.widget_result_check.label_image_1.configure(
                image='', text=f"{pc_id} CAM{cam} VT{vitri}\\nChưa có ảnh",
                font=("Arial", 26), fg='gray'
            )
            self.last_display_mode = "text"
            return
        im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rs_im = cv2.resize(im, (1000, 528))
        imgtk = ImageTk.PhotoImage(Image.fromarray(rs_im))
        self.widget_result_check.label_image_1.configure(image=imgtk, text='')
        self.widget_result_check.label_image_1.imgtk = imgtk
        self.last_display_imgtk = imgtk
        self.last_display_mode = "cam"

    def _replace_bottom_view(self, widget):
        try:
            self.widget_buttom.destroy()
        except Exception:
            pass
        self.widget_buttom = widget
        self.widget_buttom.grid(row=2, column=0, sticky=tk.N + tk.S + tk.E + tk.W)

    def show_view_pc1(self):
        self.current_view = "PC1"
        self._replace_bottom_view(Buttom_frame(self, pm_mode=False))
        if self.last_cluster_grid_img is not None:
            self.ui_queue.put({"type": "ng_grid", "frame": self.last_cluster_grid_img.copy()})
        else:
            self.widget_result_check.label_image_1.configure(
                image='', text="PC1 - bấm camera để xem ảnh mới nhất", font=("Arial", 25), fg='gray'
            )

    def show_view_pc2(self):
        self.current_view = "PC2"
        self._replace_bottom_view(RemotePCViewFrame(self, self, "PC2"))
        self.widget_result_check.label_image_1.configure(
            image='', text="PC2 - bấm camera để xem ảnh mới nhất", font=("Arial", 25), fg='gray'
        )
        self.last_display_mode = "text"

    def show_view_pc3(self):
        self.current_view = "PC3"
        self._replace_bottom_view(RemotePCViewFrame(self, self, "PC3"))
        self.widget_result_check.label_image_1.configure(
            image='', text="PC3 - bấm camera để xem ảnh mới nhất", font=("Arial", 25), fg='gray'
        )
        self.last_display_mode = "text"

    def open_error_archive_manager(self):
        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "error_archive_manager.py")
        if not os.path.exists(script_path):
            messagebox.showerror("ErrorArchive", f"Không tìm thấy chương trình quản lý lỗi:\\n{script_path}")
            return
        try:
            subprocess.Popen([sys.executable, script_path], cwd=os.path.dirname(script_path))
        except Exception as exc:
            messagebox.showerror("ErrorArchive", f"Không mở được chương trình quản lý lỗi:\\n{exc}")

    def load_checkpoints(self):
        folder_path = "point_config"
        for file_name in os.listdir(folder_path):
            if file_name.endswith(".txt"):
                with open(os.path.join(folder_path, file_name), "r", encoding="utf-8") as f:
                    content = f.read()
                    self.total_points += len(re.findall(r"\{.*?\}", content))

    def thuchien(self, event=None):
        try:
            self.start = True
            self.start_time = time.time()
            self.widget_result_check.label_image_1.configure(text="Starting check", image='')
            self.widget_result_check.label2.configure(text="NONE", bg='yellow')
            self.widget_station_infor.label_5.configure(text=self.databacode, fg='blue')
            self.widget_result_check.listNGbox.delete(0, tk.END)
            self.ng_list_items.clear()
            self.list_ng.clear()
            self.so_cam_da_chup = 0
            self.chup_vi_tri = 0
            self.step_cam = 0
            with self.vt2_dispatch_lock:
                self.vt2_dispatched = False
            self.xl = 0
            self.ng = 0
            self.lanxl = 0
            self.lankt = 0
            self.dem = 0
            self.kq_ng = 0
            self.pointcheck = 0
            self.stop = True
            self.gui_kqdocbarcode = False
            with self.allow_put_lock:
                self.allow_put = True
            self.queue_put_count_vt1 = 0
            self.queue_put_count_vt2 = 0
            self.current_cam_idx = 0
            self.lable_ng.clear()
            self.ng_cams.clear()
            self.ng_frames = {}
            self.ng_cam_keys_pm = set()
            # ✅ Reset trạng thái hiển thị khi bắt đầu chu kỳ mới
            self.last_display_imgtk = None
            self.last_ng_imgtk = None
            self.last_display_mode = None
            with self.futures_lock:
                self.process_futures.clear()
            while not self.queue_xl_anh.empty():
                try:
                    self.queue_xl_anh.get_nowait()
                except Exception:
                    pass
            self.executor_control.submit(self.process_camera_1)
        except Exception:
            print(traceback.format_exc())

    def process_camera_1(self):
        try:
            print("\n===== PROCESS CAMERA 1 =====")
            self.queue_put_count_vt1 = 0
            with self.futures_lock:
                self.process_futures.clear()

            if len(self.list_ng) > 0:
                self.list_ng.clear()

            modelCAM0_VT1 = (self.model_CAM0_0, self.model_CAM0_1, self.model_CAM0VT1_2)
            modelCAM1_VT1 = (self.model_CAM1_0, self.model_CAM1vt1_D1_patchcore, self.model_CAM1VT1_1)
            modelCAM2_VT1 = (self.model_CAM2_0, self.model_CAM2VT1_1, self.model_CAM2VT1_4)
            modelCAM3_VT1 = (self.model_CAM3_0,)
            modelCAM4_VT1 = (self.model_CAM4_0, self.model_CAM4_1, self.model_CAM4_2,)
            modelCAM5_VT1 = (self.model_CAM5VT1_0, )
            modelCAM6_VT1 = (self.model_CAM6_0, self.model_CAM6_1)
            modelCAM7_VT1 = (self.model_CAM7_0,)
            modelCAM24_VT1 = (self.model_CAM24VT1_0, self.model_CAM24VT1_1)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 0, self.cap0, 1, self.toado_CAM0_VT1, self.anh_goc_cam0_vt1,
                self.ORB_ROI_cam0vt1, *modelCAM0_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 1, self.cap1, 1, self.toado_CAM1_VT1, self.anh_goc_cam1_vt1,
                self.ORB_ROI_cam1vt1, *modelCAM1_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 2, self.cap2, 1, self.toado_CAM2_VT1, self.anh_goc_cam2_vt1,
                self.ORB_ROI_cam2vt1, *modelCAM2_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 3, self.cap3, 1, self.toado_CAM3_VT1, self.anh_goc_cam3_vt1,
                self.ORB_ROI_cam3vt1, *modelCAM3_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 4, self.cap4, 1, self.toado_CAM4_VT1, self.anh_goc_cam4_vt1,
                self.ORB_ROI_cam4vt1, *modelCAM4_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 5, self.cap5, 1, self.toado_CAM5_VT1, self.anh_goc_cam5_vt1,
                self.ORB_ROI_cam5vt1, *modelCAM5_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 6, self.cap6, 1, self.toado_CAM6_VT1, self.anh_goc_cam6_vt1,
                self.ORB_ROI_cam6vt1, *modelCAM6_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 7, self.cap7, 1, self.toado_CAM7_VT1, self.anh_goc_cam7_vt1,
                self.ORB_ROI_cam7vt1, *modelCAM7_VT1
            ))

            futures.append(self.executor_control.submit(
                self.capture_and_process, 24, self.cap24, 1, self.toado_CAM24_VT1, self.anh_goc_cam24_vt1,
                self.ORB_ROI_cam24vt1, *modelCAM24_VT1
            ))

            # Dung so future thuc te, khong hard-code 9 (CAM24 hien dang tat).
            expected_vt1 = len(futures)
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                print(f"✅ VT1 cam done {done}/{expected_vt1}")

            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt1 >= expected_vt1:
                        break

                if time.time() - t0 > 2:
                    self.log_event(
                        "ERROR", "VT1_CAPTURE_QUEUE_TIMEOUT",
                        f"PC1 VT1 chi put {self.queue_put_count_vt1}/{expected_vt1} frame sau 2 giay"
                    )
                    print("⚠ timeout wait VT1 put")
                    break

                time.sleep(0.001)

            print("🚀 VT1 queue ready -> AI")

            # Báo mạch VT1 READY NGAY, rồi mới dispatch AI background.
            # Serial chạy thread riêng nên không thể xếp hàng sau YOLO/PatchCore.
            self.step_cam = 1
            self.guithVT1 = True
            self._start_serial_worker(self.guibangduocVT1, "VT1_READY")
            print("[VT1] READY serial worker started -> dispatch AI background")
            self.xl_queue()
        except:
            print(traceback.format_exc())

    def process_camera_1_pm(self):
        try:
            print("\n===== PROCESS CAMERA 1 PM =====")
            self.queue_put_count_vt1 = 0
            with self.futures_lock:
                self.process_futures.clear()

            if len(self.list_ng) > 0:
                self.list_ng.clear()

            modelCAM1_VT1_PM = (self.model_CAM1_0_PM,)
            modelCAM3_VT1_PM = (self.model_CAM3_0_PM,self.model_CAM3_1_PM,)
            modelCAM4_VT1_PM = (self.model_CAM4_0_PM,)
            modelCAM6_VT1_PM = (self.model_CAM6_0_PM,)
            modelCAM7_VT1_PM = (self.model_CAM7_0_PM, self.model_CAM7_1_PM)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 1, self.cap1, 1, self.toado_CAM1_VT1_PM, self.anh_goc_cam1vt1pm,
                self.ORB_ROI_LARGE_CAM1_VT1_PM, *modelCAM1_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 3, self.cap3, 1, self.toado_CAM3_VT1_PM, self.anh_goc_cam3vt1pm,
                self.ORB_ROI_LARGE_CAM3_VT1_PM, *modelCAM3_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 4, self.cap4, 1, self.toado_CAM4_VT1_PM, self.anh_goc_cam4vt1pm,
                self.ORB_ROI_LARGE_CAM4_VT1_PM, *modelCAM4_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 6, self.cap6, 1, self.toado_CAM6_VT1_PM, self.anh_goc_cam6vt1pm,
                self.ORB_ROI_LARGE_CAM6_VT1_PM, *modelCAM6_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 7, self.cap7, 1, self.toado_CAM7_VT1_PM, self.anh_goc_cam7vt1pm,
                self.ORB_ROI_LARGE_CAM7_VT1_PM, *modelCAM7_VT1_PM
            ))

            # đợi capture xong
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                print(f"✅ VT1 cam done {done}/8")

            # ---- CHỜ ĐỦ 3 ẢNH ĐƯỢC PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt1 >= 5:
                        break

                if time.time() - t0 > 2:
                    print("⚠ timeout wait VT1 put")
                    break

                time.sleep(0.001)

            print("🚀 VT1 queue ready -> AI")

            # Báo mạch VT1 READY NGAY, rồi mới dispatch AI background.
            # Serial chạy thread riêng nên không thể xếp hàng sau YOLO/PatchCore.
            self.step_cam = 1
            self.guithVT1 = True
            self._start_serial_worker(self.guibangduocVT1, "VT1_READY")
            print("[VT1] READY serial worker started -> dispatch AI background")
            self.xl_queue()
        except:
            print(traceback.format_exc())

    def process_camera_2(self):
        try:
            print("\n===== PROCESS CAMERA 2 =====")

            self.queue_put_count_vt2 = 0

            modelCAM0_VT2 = (
                self.model_CAM0_0, self.model_CAM0_1, self.model_CAM0vt2_D1_patchcore, self.model_CAM0vt2_D11_patchcore)
            modelCAM1_VT2 = (self.model_CAM1_0,)
            modelCAM2_VT2 = (self.model_CAM2_2, self.model_CAM2_3, self.model_CAM2VT2_5)
            modelCAM3_VT2 = (self.model_CAM3_1,)
            modelCAM5_VT2 = (self.model_CAM5_1, self.model_CAM5VT2_0, self.model_CAM5VT2_1, self.model_CAM5VT2_2)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 0, self.cap0, 2, self.toado_CAM0_VT2, self.anh_goc_cam0_vt2,
                self.ORB_ROI_cam0vt2, *modelCAM0_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 1, self.cap1, 2, self.toado_CAM1_VT2, self.anh_goc_cam1_vt2,
                self.ORB_ROI_cam1vt2, *modelCAM1_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 2, self.cap2, 2, self.toado_CAM2_VT2, self.anh_goc_cam2_vt2,
                self.ORB_ROI_cam2vt2, *modelCAM2_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 3, self.cap3, 2, self.toado_CAM3_VT2, self.anh_goc_cam3_vt2,
                self.ORB_ROI_cam3vt2, *modelCAM3_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 5, self.cap5, 2, self.toado_CAM5_VT2, self.anh_goc_cam5_vt2,
                self.ORB_ROI_cam5vt2, *modelCAM5_VT2
            ))

            done = 0
            for future in as_completed(futures):
                future.result()
                done += 1
                print(f"✅ VT2 cam done {done}/5")

            # ⬇️ CHỈ SAU KHI 4 CAM XONG

            print("queue size before wait:", self.queue_xl_anh.qsize())

            # ---- CHỜ ĐỦ 4 PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt2 >= 5:
                        break

                if time.time() - t0 > 3:
                    print("⚠ timeout wait VT2 put")
                    break

                time.sleep(0.001)

            print("🚀 VT2 queue ready -> AI")

            # ====== QUAN TRỌNG ======
            # KHÓA TRƯỚC – không nhận ảnh mới
            with self.allow_put_lock:
                self.allow_put = False

            # xử lý AI toàn bộ
            self.xl_queue()

            # chờ queue rỗng có timeout
            t1 = time.time()
            while not self.queue_xl_anh.empty():
                if time.time() - t1 > 3:
                    print("⚠ timeout clear queue")
                    break

                self.xl_queue()
                time.sleep(0.001)

            # FINISH CHU KỲ
            self.finish_one_cycle()
        except:
            print(traceback.format_exc())

    def process_camera_2_pm(self):
        try:
            print("\n===== PROCESS CAMERA 2 PM=====")

            self.queue_put_count_vt2 = 0

            modelCAM0_VT2_PM = (self.model_CAM0_0_PM, self.model_CAM0_1_PM,)
            modelCAM2_VT2_PM = (self.model_CAM2_3_PM,)
            modelCAM5_VT2_PM = (self.model_CAM5_0_PM,self.model_CAM5_1_PM,)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 0, self.cap0, 2,
                self.toado_CAM0_VT2_PM, self.anh_goc_cam0vt2pm, self.ORB_ROI_LARGE_CAM0_VT2_PM, *modelCAM0_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 2, self.cap2, 2,
                self.toado_CAM2_VT2_PM, self.anh_goc_cam2vt2pm, self.ORB_ROI_LARGE_CAM2_VT2_PM, *modelCAM2_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 5, self.cap5, 2,
                self.toado_CAM5_VT2_PM, self.anh_goc_cam5vt2pm, self.ORB_ROI_LARGE_CAM5_VT2_PM, *modelCAM5_VT2_PM
            ))

            done = 0
            for future in as_completed(futures):
                future.result()
                done += 1
                print(f"✅ VT2 cam done {done}/5")

            # ⬇️ CHỈ SAU KHI 8 CAM XONG

            print("queue size before wait:", self.queue_xl_anh.qsize())

            # ---- CHỜ ĐỦ 8 PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt2 >= 3:
                        break

                if time.time() - t0 > 3:
                    print("⚠ timeout wait VT2 put")
                    break

                time.sleep(0.001)

            print("🚀 VT2 queue ready -> AI")

            # ====== QUAN TRỌNG ======
            # KHÓA TRƯỚC – không nhận ảnh mới
            with self.allow_put_lock:
                self.allow_put = False

            # xử lý AI toàn bộ
            self.xl_queue()

            # chờ queue rỗng có timeout
            t1 = time.time()
            while not self.queue_xl_anh.empty():
                if time.time() - t1 > 3:
                    print("⚠ timeout clear queue")
                    break

                self.xl_queue()
                time.sleep(0.001)

            # FINISH CHU KỲ
            self.finish_one_cycle()
            self.lankt += 1
            print(f"Sau finish_one_cycle lan{self.lankt}: threads = {threading.active_count()}")
        except:
            print(traceback.format_exc())

    def finish_one_cycle(self):
        print('finish_one_cycle - PC1 local')
        t0 = time.time()
        while not self.queue_xl_anh.empty():
            if time.time() - t0 > 3:
                print("⚠ timeout wait queue in finish")
                break
            time.sleep(0.002)

        with self.futures_lock:
            futures = list(self.process_futures)
        for future in as_completed(futures):
            future.result()

        self.step_cam = 0
        self.stop = False
        self.initProcess.barcode = False
        self.databacode = False
        self.mocam = True
        self.gui_kq = True

        local_has_ng = len(self.list_ng) > 0
        if local_has_ng:
            # PLC của PC1 vẫn nhận kết quả LOCAL như flow IS1200 cũ.
            self._start_serial_worker(self.guikqng, "RESULT_NG")
        else:
            self._start_serial_worker(self.guikqok, "RESULT_OK")

        with self.cluster_done_lock:
            self.pc1_local_has_ng = local_has_ng
            self.pc1_local_done = True
        cycle_id = self.current_cycle_id
        self._maybe_finalize_cluster(cycle_id)
        self.process_futures.clear()

    def xl_queue(self):
        print(">>> enter xl_queue")
        while True:
            try:
                args = self.queue_xl_anh.get_nowait()
            except Empty:
                print(">>> xl_queue done")
                break
            cam = args[1] if len(args) > 1 else -1
            vitri = args[2] if len(args) > 2 else -1
            started_at = time.monotonic()
            future = self.executor_process.submit(self.process_image, *args)
            future.add_done_callback(
                lambda f, cam=cam, vitri=vitri, started_at=started_at:
                self._on_process_future_done(f, cam, vitri, started_at)
            )
            with self.futures_lock:
                self.process_futures.append(future)

    def select_model(self, cam, vitri, point, models):
        current_model = None
        model_type = None
        if self.PM:
            print('che do pm')
            if vitri == 1:
                print('vttttttttttttttttttttttttttt1')
                try:
                    if cam == 1:
                        current_model = models[0]
                        model_type = "yolo"

                    if cam == 3:
                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [3]:
                            current_model = models[1]
                            model_type = "yolo"

                    if cam == 4:
                        current_model = models[0]
                        model_type = "yolo"

                    if cam == 6:
                        current_model = models[0]
                        model_type = "yolo"

                    if cam == 7:
                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [1]:
                            current_model = models[1]
                            model_type = "yolo"
                except:
                    print(traceback.format_exc())

            if vitri == 2:
                try:
                    if cam == 0:
                        if point["POINT"] in [6]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [11]:
                            current_model = models[1]
                            model_type = "yolo"
                    if cam == 2:
                        current_model = models[0]
                        model_type = "yolo"
                    if cam == 5:
                        if point["POINT"] in [1]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [2]:
                            current_model = models[1]
                            model_type = "yolo"
                except:
                    print(traceback.format_exc())
        if not self.PM:
            if vitri == 1:
                print('vttttttttttttttttttttttttttt1')
                try:
                    if cam == 0:
                        # print('cam0')
                        if point["POINT"] in [0, 2, 3, 4, 5]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [1, 6, 7, 8, 9]:
                            current_model = models[1]
                            model_type = "yolo"

                        if point["POINT"] in [10, 11, 12]:
                            current_model = models[2]
                            model_type = "yolo"

                    if cam == 1:
                        # print('cam1')
                        if point["POINT"] == 0:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] == 1:
                            current_model = models[1]
                            model_type = "patchcore"

                        if point["POINT"] in [3]:
                            current_model = models[2]
                            model_type = "yolo"

                    if cam == 2:
                        # print('cam2')
                        if point["POINT"] in [2, 4, 16, 17]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [3, 5, 6, 7]:
                            current_model = models[1]
                            model_type = "yolo"

                        if point["POINT"] in [8, 9, 10]:
                            current_model = models[2]
                            model_type = "yolo"

                    if cam == 3:
                        # print('cam3')
                        if point["POINT"] in [3, 0]:
                            current_model = models[0]
                            model_type = "yolo"

                    if cam == 4:
                        # print('cam4')
                        if point["POINT"] in [0, 3]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [1, 4, 6]:
                            current_model = models[1]
                            model_type = "yolo"

                        if point["POINT"] in [5, 2]:
                            current_model = models[2]
                            model_type = "yolo"

                    if cam == 5:
                        # print('cam5')
                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = "yolo"

                    if cam == 6:
                        # print('cam6')
                        if point["POINT"] in [0, 1, 2, 3]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [4]:
                            current_model = models[1]
                            model_type = "yolo"

                    if cam == 7:
                        # print('cam7')
                        if point["POINT"] in [0, 1, 2]:
                            current_model = models[0]
                            model_type = "yolo"

                    if cam == 24:
                        # print('cam24')
                        if point["POINT"] in [2, 5, 8, 9]:
                            current_model = models[0]
                            model_type = "yolo"

                        if point["POINT"] in [0, 3, 4]:
                            current_model = models[1]
                            model_type = "yolo"

                except:
                    print(traceback.format_exc())

            if vitri == 2:
                print('vttttttttttttttttttttttttttt2')
                if cam == 0:
                    # print('cam0')
                    if point["POINT"] in [1, 2, 3, 6, 9, 7, 8]:
                        current_model = models[0]
                        model_type = "yolo"

                        # if point["POINT"] == 1:
                        #     current_model = models[2]
                        #     model_type = "patchcore"

                    if point["POINT"] in [0, 4, 5, 10, 11]:
                        current_model = models[1]
                        model_type = "yolo"

                        # if point["POINT"] == 11:
                        #     current_model = models[3]
                        #     model_type = "patchcore7"

                if cam == 1:
                    # print('cam1')
                    if point["POINT"] in [2, 3, 4]:
                        current_model = models[0]
                        model_type = "yolo"

                if cam == 2:
                    # print('cam2')
                    if point["POINT"] in [0, 6, 8, 9, 18, 19]:
                        current_model = models[0]
                        model_type = "yolo"

                    if point["POINT"] in [10, 11, 7, 1, 12]:
                        current_model = models[1]
                        model_type = "yolo"

                    if point["POINT"] in [13, 14]:
                        current_model = models[2]
                        model_type = "yolo"

                if cam == 3:
                    if point["POINT"] in [1, 2, 3]:
                        current_model = models[0]
                        model_type = "yolo"

                if cam == 5:
                    # print('cam5')
                    if point["POINT"] in [0, 1, 2, 3, 4, 5, 6]:
                        current_model = models[0]
                        model_type = "yolo"
                    if point["POINT"] in [7, 10]:
                        current_model = models[1]
                        model_type = "yolo"
                    if point["POINT"] in [8]:
                        current_model = models[2]
                        model_type = "yolo"
                    if point["POINT"] in [0, 4]:
                        current_model = models[3]
                        model_type = "yolo"

        return current_model, model_type

    def process_single_point(self, frame, cam, vitri, point, zones, models):
        try:
            with self.camera_counter_lock:
                self.pointcheck += 1
            self.ui_queue.put({"type": "progress", "current": self.pointcheck, "total": self.total_points})

            cx = point["X"] + point["SIZE"] / 2
            cy = point["Y"] + point["SIZE"] / 2
            dx, dy = 0.0, 0.0
            for z in zones:
                zx, zy, zw, zh = z["xywh"]
                if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                    dx, dy = z["dxdy"]
                    break

            new_x = int(point["X"] + dx)
            new_y = int(point["Y"] + dy)
            h, w = frame.shape[:2]
            new_x = max(0, min(new_x, w - point["SIZE"]))
            new_y = max(0, min(new_y, h - point["SIZE"]))
            newbox = (new_x, new_y, point["SIZE"])

            crop_image = frame[new_y:new_y + point["SIZE"], new_x:new_x + point["SIZE"]].copy()
            crop_image_224 = cv2.resize(crop_image, (224, 224))
            if crop_image.size == 0:
                return None

            self.executor_save.submit(self.save_crop_all, cam, crop_image_224, vitri, point['POINT'])
            current_model, model_type = self.select_model(cam, vitri, point, models)
            if current_model is None:
                print("KHONG CO MODEL CHO CAM-POINT-vitri", cam, point["POINT"], vitri)
                return None

            if model_type == "yolo":
                results = current_model.predict(crop_image, imgsz=224)
                probs = results[0].probs.data.cpu().numpy()
                _class = int(np.argmax(probs))
                _prob = round(float(probs[_class]), 4)
                _name = results[0].names[_class]
                print(f'cam{cam}_D{point["POINT"]}_acc={_prob}')
                return (point, crop_image_224, _name, _prob, vitri, newbox, model_type)

            elif model_type == "patchcore":
                if current_model.memory_bank is None:
                    print("PatchCore chưa load!")
                    return None
                img_cvt = cv2.cvtColor(crop_image_224, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_cvt)
                img_tensor = self.transform(img_pil).unsqueeze(0).to(self.DEVICE)
                score, anomaly_map = current_model.predict(img_tensor)
                print(f'[PATCHCORE] cam{cam}_P{point["POINT"]} score={score}')
                _name = "NG" if score > point['THRESHOLD'] else "OK"
                _prob = score if _name == "NG" else 1 - score
                return (point, crop_image_224, _name, _prob, vitri, newbox, model_type)

        except Exception as e:
            print(f"Point {point['POINT']} error: {e}")
            return None

    def process_image(self, frame, cam, vitri, toado, anhgoc, roi_large, *models):
        print(f'Processing image from camera {cam}.')
        cycle_id = self.current_cycle_id
        processed_frame = frame.copy()
        gray_ref = cv2.cvtColor(anhgoc, cv2.COLOR_BGR2GRAY)
        gray_new = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        zones = self.compute_orb_dxdy(gray_ref, gray_new, roi_large)
        self.draw_orb_zones(processed_frame, zones, cam)

        futures = []
        for point in toado:
            future = self.executor_point.submit(self.process_single_point, frame, cam, vitri, point, zones, models)
            futures.append(future)
            if "NUTSO" in point:
                self.so_nut_an[point["NUTSO"]] = processed_frame

        local_results = []
        for future in as_completed(futures):
            result = future.result()
            if result:
                local_results.append(result)

        cam_has_ng = False
        ng_details = []
        for point, crop_image, _name, _prob, result_vitri, newbox, model_type in local_results:
            point_is_ng = self.draw_result_on_frame(
                processed_frame, crop_image, point, _name, _prob, result_vitri, cam, newbox, model_type
            )
            if point_is_ng:
                cam_has_ng = True
                ng_details.append(self._make_ng_detail(point, newbox))

        cv2.putText(processed_frame, f'CAM {cam} VT{vitri}', (950, 100),
                    cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), 2)

        with self.latest_proc_lock:
            self.latest_proc_frames["PC1"][(cam, vitri)] = processed_frame.copy()

        if self.PM or cam_has_ng:
            with self.ng_frames_lock:
                self.ng_frames[f"CAM{cam}_VT{vitri}"] = processed_frame.copy()

        if cam_has_ng:
            self.ng_cam_keys_pm.add(f"CAM{cam}_VT{vitri}")
            print(f'cam {cam} VT{vitri} NGGGGGGGGG')
            self.executor_save.submit(self.save_picture_ng, cam, processed_frame.copy(), vitri)
            self._register_ng_camera(
                cycle_id, "PC1", cam, vitri,
                raw_frame=frame, ng_details=ng_details
            )

        resized = cv2.resize(processed_frame, (1050, 500), interpolation=cv2.INTER_AREA)
        self.ui_queue.put({"type": "image", "frame": resized})

    def build_ng_grid(self, ng_frames_dict):
        """Lưới NG cân đối theo căn bậc hai: 16 ảnh => 4x4 như L1200_C6."""
        OUTPUT_W, OUTPUT_H = 1000, 528
        if not ng_frames_dict:
            return None
        items = sorted(ng_frames_dict.items())
        n = len(items)

        def _draw_label(img, text):
            scale = 0.9 if n <= 4 else 0.55
            thickness = 2 if n <= 4 else 1
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            cv2.rectangle(img, (3, 3), (min(tw + 14, img.shape[1] - 2), th + 14), (0, 0, 0), -1)
            cv2.putText(img, text, (7, th + 9), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (0, 0, 255), thickness, cv2.LINE_AA)

        if n == 1:
            cam_label, frame = items[0]
            full = cv2.resize(frame, (OUTPUT_W, OUTPUT_H), interpolation=cv2.INTER_AREA)
            cv2.rectangle(full, (0, 0), (OUTPUT_W - 1, OUTPUT_H - 1), (0, 0, 255), 4)
            _draw_label(full, cam_label)
            return full

        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        cell_w = max(1, OUTPUT_W // cols)
        cell_h = max(1, OUTPUT_H // rows)
        grid = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)

        for idx, (cam_label, frame) in enumerate(items):
            row_idx = idx // cols
            col_idx = idx % cols
            x0 = col_idx * cell_w
            y0 = row_idx * cell_h
            cell = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), (0, 0, 255), 2)
            _draw_label(cell, cam_label)
            grid[y0:y0 + cell_h, x0:x0 + cell_w] = cell

        return cv2.resize(grid, (OUTPUT_W, OUTPUT_H), interpolation=cv2.INTER_AREA)

    def build_all_grid(self, all_frames_dict):
        OUTPUT_W, OUTPUT_H = 1000, 528
        if not all_frames_dict:
            return None

        items = sorted(all_frames_dict.items())
        n = len(items)

        COLS = 4
        rows = (n + COLS - 1) // COLS
        CELL_W = OUTPUT_W // COLS
        CELL_H = OUTPUT_H // rows

        # ✅ Lấy danh sách key của cam NG để so sánh
        with self.ng_frames_lock:
            ng_keys = set()
            for point, crop_image, _name, _prob, vitri, newbox, model_type in []:
                pass
        # ✅ Cách đúng: dựa vào list_ng — nếu cam có trong ng_cams thì là NG
        # Key NG là những cam đã được lưu vì cam_has_ng = True
        # → Ta cần phân biệt: frame nào được lưu do PM (tất cả) vs do NG
        # → Thêm 1 set riêng để track

        grid = np.zeros((rows * CELL_H, COLS * CELL_W, 3), dtype=np.uint8)

        for idx, (cam_label, frame) in enumerate(items):
            row_idx = idx // COLS
            col_idx = idx % COLS
            x0 = col_idx * CELL_W
            y0 = row_idx * CELL_H

            cell = cv2.resize(frame, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)

            # ✅ Xác định cam này OK hay NG
            is_ng = cam_label in self.ng_cam_keys_pm  # set mới cần thêm

            border_color = (0, 0, 255) if is_ng else (0, 255, 0)
            cv2.rectangle(cell, (0, 0), (CELL_W - 1, CELL_H - 1), border_color, 3)
            cv2.putText(cell, cam_label, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # ✅ Vẽ tích V hoặc X góc trên phải
            icon_x = CELL_W - 50
            icon_y = 10
            if is_ng:
                # X đỏ
                cv2.line(cell, (icon_x, icon_y), (icon_x + 35, icon_y + 35), (0, 0, 255), 4)
                cv2.line(cell, (icon_x + 35, icon_y), (icon_x, icon_y + 35), (0, 0, 255), 4)
            else:
                # V xanh
                cv2.polylines(cell,
                              [np.array([[icon_x, icon_y + 18], [icon_x + 12, icon_y + 33], [icon_x + 35, icon_y]],
                                        np.int32)],
                              False, (0, 255, 0), 4)

            grid[y0:y0 + CELL_H, x0:x0 + CELL_W] = cell

        final = cv2.resize(grid, (OUTPUT_W, OUTPUT_H), interpolation=cv2.INTER_AREA)
        return final

    def ui_loop(self):
        try:
            while not self.ui_queue.empty():
                data = self.ui_queue.get_nowait()
                if data["type"] == "progress":
                    self.widget_station_infor.label_7.config(text=f'{data["current"]}/{data["total"]}', fg='blue')
                elif data["type"] == "image":
                    if self.current_view == "PC1":
                        self.update_image(data["frame"])
                elif data["type"] == "counter":
                    if "ok" in data: self.widget_station_infor.label_11.config(text=data["ok"])
                    if "ng" in data: self.widget_station_infor.label_12.config(text=data["ng"])
                    if "all" in data: self.widget_station_infor.label_13.config(text=data["all"])
                elif data["type"] == "ng_point":
                    self.widget_result_check.listNGbox.insert(tk.END, data["text"])
                    self.ng_list_items.append(dict(data))
                elif data["type"] == "button_ng":
                    # ✅ FIX: đổi màu button từ main thread (thread-safe với Tkinter)
                    widget = getattr(self.widget_buttom, data["attr"], None)
                    if widget:
                        self.widget_buttom.set_cam_button_color(widget, 'violet', 'red')
                elif data["type"] == "cluster_finalize":
                    self._finalize_cluster_cycle(data.get("cycle_id"))
                elif data["type"] == "final_result":
                    result = data["result"]
                    self.widget_result_check.label2.configure(
                        text=result, bg='red' if result == 'NG' else 'green'
                    )
                elif data["type"] == "ng_confirm_wait":
                    self.widget_result_check.label3.configure(
                        text="NG - VUI LÒNG QUẸT THẺ XÁC NHẬN",
                        bg='#ffcc00', fg='red'
                    )
                elif data["type"] == "ng_confirm_invalid_card":
                    self.widget_result_check.label3.configure(
                        text="THẺ KHÔNG CÓ TRONG DANH SÁCH - QUẸT LẠI",
                        bg='red', fg='white'
                    )
                elif data["type"] == "ng_confirm_error":
                    self.widget_result_check.label3.configure(
                        text="LỖI XÁC NHẬN NG - QUẸT LẠI / KIỂM TRA KẾT NỐI",
                        bg='red', fg='white'
                    )
                    print(f"[NG RFID UI] {data.get('message', '')}")
                elif data["type"] == "ng_confirm_success":
                    self.widget_result_check.label3.configure(
                        text=f"ĐÃ XÁC NHẬN NG: {data.get('name', '')}",
                        bg='#12A150', fg='white'
                    )
                elif data["type"] == "ng_confirm_still_waiting":
                    self.widget_result_check.label3.configure(
                        text="CHƯA XÁC NHẬN NG - VUI LÒNG QUẸT THẺ",
                        bg='#ffcc00', fg='red'
                    )
                elif data["type"] == "ng_grid":
                    grid_frame = data["frame"]
                    self.last_cluster_grid_img = grid_frame.copy()
                    if self.current_view == "PC1":
                        image = cv2.cvtColor(grid_frame, cv2.COLOR_BGR2RGB)
                        im_pil = Image.fromarray(image)
                        imgtk = ImageTk.PhotoImage(image=im_pil)
                        self.widget_result_check.label_image_1.imgtk = imgtk
                        self.widget_result_check.label_image_1.configure(image=imgtk, text='')
                        self.last_ng_imgtk = imgtk
                        self.last_display_imgtk = imgtk
                        self.last_display_mode = "ng_grid"
                elif data["type"] == "START CHECK":
                    if self.current_view == "PC1":
                        self.widget_result_check.label_image_1.configure(text="START CHECK", image='')
                    self.widget_result_check.label2.configure(text="NONE", bg='blue')
                    self.widget_result_check.label3.configure(
                        text="XEM MÀN HÌNH / LỖI NG", bg='yellow', fg='black'
                    )
                    self.doimau()
                    # self.widget_station_infor.label_5.config(text=data.get("barcode", ""))
                    # self.widget_result_check.listNGbox.delete(0, tk.END)
                elif data["type"] == "barcodeng":
                    if self.current_view == "PC1":
                        self.widget_result_check.label_image_1.configure(text="DOC BARCODE NG", image='')

                elif data["type"] == "hienthibarcode":
                    barcode = data["barcode"]
                    self.widget_station_infor.label_5.config(text=barcode)

                elif data["type"] == "statistics_refresh_summary":
                    if self.statistics_window is not None and self.statistics_window.winfo_exists():
                        self.update_current_shift_summary()

                elif data["type"] == "close_approval_window":
                    self.close_approval_window()

                elif data["type"] == "approval_card_error":
                    messagebox.showerror("Loi doc the xac nhan", data["message"])

                elif data["type"] == "rfid_reader_disconnected":
                    # Khong popup lap lien tuc. Neu dang cho NG thi hien canh bao ngay tren man hinh.
                    if self._is_ng_confirmation_waiting():
                        self.widget_result_check.label3.configure(
                            text="MẤT KẾT NỐI ĐẦU ĐỌC THẺ - ĐANG TỰ KẾT NỐI LẠI",
                            bg='red', fg='white'
                        )

                elif data["type"] == "worker_connection_lost":
                    pc_id = data.get("pc", "WORKER")
                    messagebox.showerror(
                        "MAT KET NOI WORKER",
                        f"PC1 khong nhan heartbeat tu {pc_id} hon 2 giay.\nHay kiem tra chuong trinh {pc_id}, cap mang va switch."
                    )

                elif data["type"] == "camera_error_popup":
                    cam_id = data["cam_id"]
                    attempts = data["attempts"]
                    if not self.camera_popup_showing:
                        self.camera_popup_showing = True
                        msg = (
                            f"⚠️  CAM {cam_id} KHÔNG KẾT NỐI ĐƯỢC!\n\n"
                            f"Đã thử {attempts} lần nhưng thất bại.\n"
                            f"Vui lòng kiểm tra dây cáp USB và camera."
                        )

                        def _show_popup(m=msg):
                            messagebox.showerror("LỖI CAMERA", m)
                            self.camera_popup_showing = False

                        self.after(0, _show_popup)

                elif data["type"] == "pm_ng":
                    self.widget_result_check.label_image_1.configure(text="PM CAMERA NG \nHAY PM LAI", image='')

                elif data["type"] == "camera_startup_error":
                    # ✅ Popup ngay khi khởi động — camera không mở được từ đầu
                    cam_ids = data["cam_ids"]
                    if not self.camera_popup_showing:
                        self.camera_popup_showing = True
                        cam_list = ", ".join([f"CAM {c}" for c in cam_ids])
                        msg = (
                            f"⚠️  KHÔNG MỞ ĐƯỢC CAMERA KHI KHỞI ĐỘNG!\n\n"
                            f"Camera lỗi: {cam_list}\n\n"
                            f"Vui lòng kiểm tra:\n"
                            f"  • Dây cáp USB đã cắm chưa?\n"
                            f"  • Camera có bị chiếm bởi ứng dụng khác không?\n\n"
                            f"Hệ thống sẽ tự thử kết nối lại liên tục."
                        )

                        def _show_startup_popup(m=msg):
                            messagebox.showerror("LỖI KHỞI ĐỘNG CAMERA", m)
                            self.camera_popup_showing = False

                        self.after(0, _show_startup_popup)
        except Exception as e:
            print("UI loop error:", e)
        self.after(20, self.ui_loop)

    def update_image(self, frame):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(image)
        imgtk = ImageTk.PhotoImage(image=im_pil)
        self.widget_result_check.label_image_1.imgtk = imgtk
        self.widget_result_check.label_image_1.configure(image=imgtk, text='')
        # ✅ Lưu lại ảnh camera vừa hiển thị — không ghi đè last_ng_imgtk
        self.last_display_imgtk = imgtk
        if self.last_display_mode != "ng_grid":
            self.last_display_mode = "cam"

    def draw_result_on_frame(self, frame, crop_image, point, _name, _prop, vitri, cam, newbox, model_type):
        """Vẽ kết quả lên frame. Trả về True nếu điểm này là NG, False nếu OK."""
        x_new, y_new, size_new = newbox
        if model_type == 'yolo':
            is_ok = ('OK' in _name and _prop > point['THRESHOLD'])
        else:
            is_ok = ('OK' in _name)

        if is_ok:
            color = (0, 255, 0)
            if self.PM:
                if vitri == 1:
                    if (cam == 1 and point['POINT'] == 0) or \
                            (cam == 3 and point['POINT'] == 0) or \
                            (cam == 4 and point['POINT'] == 0) or \
                            (cam == 6 and point['POINT'] == 2) or \
                            (cam == 7 and point['POINT'] == 0):
                        color = (255, 0, 255)  # Cyan - PM đặc biệt
                    else:
                        color = (0, 255, 0)
                elif vitri == 2:
                    if (cam == 0 and point['POINT'] == 11) or \
                            (cam == 2 and point['POINT'] == 7) or \
                            (cam == 5 and point['POINT'] == 2):
                        color = (255, 0, 255)  # Cyan
                    else:
                        color = (0, 255, 0)

                cv2.rectangle(frame, (x_new, y_new), (x_new + size_new, y_new + size_new), color, 5)
                cv2.putText(frame, f"D_{point['POINT']}", (x_new, y_new - 10), cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
                return False  # ✅ OK → không phải NG

            else:
                color = (0, 255, 0)
                cv2.rectangle(frame, (x_new, y_new), (x_new + size_new, y_new + size_new), color, 5)
                cv2.putText(frame, f"D_{point['POINT']}", (x_new, y_new - 10), cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
                return False  # ✅ OK → không phải NG
        else:
            if point['NUTSO'] not in self.ng_cams:
                self.ng_cams.append(point['NUTSO'])

            self.executor_save.submit(self.save_crop_ng, cam, crop_image, vitri, point['POINT'], _name, _prop)
            color = (0, 0, 255)
            # ✅ FIX: đổi màu button qua ui_queue thay vì gọi trực tiếp từ worker thread
            attr_name = f"CAM{cam}_VT{vitri}"
            self.ui_queue.put({"type": "button_ng", "attr": attr_name})
            self.list_ng.append(crop_image)
            point_no = int(point.get("POINT", 0))
            name = str(point.get("NAME") or f"D{point_no}")
            tag = str(point.get("TAG") or name)
            label = f'{tag}_CAM{cam}_VT{vitri}'
            self.lable_ng.append(label)
            try:
                level = int(point.get("LEVEL", 0) or 0)
            except (TypeError, ValueError):
                level = 0
            self.ui_queue.put({
                "type": "ng_point",
                "text": f"{tag} - PC1 CAM{cam} VT{vitri} (D{point_no}, L{level})",
                "pc_id": "PC1", "cam": int(cam), "vitri": int(vitri),
                "point": point_no, "tag": tag, "level": level,
                "crop_frame": crop_image.copy(),
            })
            cv2.rectangle(frame, (x_new, y_new), (x_new + size_new, y_new + size_new), color, 5)
            cv2.putText(frame, f"D_{point['POINT']}", (x_new, y_new - 10), cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
            return True  # ✅ NG

    def save_picture(self, cam, frame, vitri, barcode=None):
        try:
            if frame is None or frame.size == 0:
                return
            base_path = self.SAVE_ALL_DIR
            now = datetime.now()
            current_time = now.time()
            if dt_time(7, 0) <= current_time <= dt_time(19, 45):
                shift = "ca_ngay"
            elif current_time >= dt_time(20, 0) or current_time <= dt_time(6, 30):
                shift = "ca_dem"
            else:
                shift = "ngoai_ca"
            if shift == "ca_dem" and current_time <= dt_time(6, 30):
                save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                save_date = now.strftime("%Y-%m-%d")
            save_path = os.path.join(base_path, save_date, shift, f"cam{cam}", f"vitri{vitri}")
            os.makedirs(save_path, exist_ok=True)
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            barcode_for_file = barcode or self.current_barcode or self.databacode or "UNKNOWN"
            filename = f"{barcode_for_file}_{timestamp}.jpg"
            cv2.imwrite(os.path.join(save_path, filename), frame)
        except Exception as e:
            print(f"Lỗi lưu ảnh camera {cam}: {e}")

    def save_picture_ng(self, cam, frame, vitri, barcode=None):
        try:
            if frame is None or frame.size == 0:
                return
            base_path = self.SAVE_NG_DIR
            now = datetime.now()
            current_time = now.time()
            if dt_time(7, 0) <= current_time <= dt_time(19, 45):
                shift = "ca_ngay"
            elif current_time >= dt_time(20, 0) or current_time <= dt_time(6, 30):
                shift = "ca_dem"
            else:
                shift = "ngoai_ca"
            if shift == "ca_dem" and current_time <= dt_time(6, 30):
                save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                save_date = now.strftime("%Y-%m-%d")
            save_path = os.path.join(base_path, save_date, shift, f"cam{cam}", f"vitri{vitri}")
            os.makedirs(save_path, exist_ok=True)
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            barcode_for_file = barcode or self.current_barcode or self.databacode or "UNKNOWN"
            cv2.imwrite(os.path.join(save_path, f"{barcode_for_file}_{timestamp}.jpg"), frame)
        except Exception as e:
            print(f"Lỗi lưu ảnh NG camera {cam}: {e}")

    def save_crop_ng(self, cam, frame, vitri, point, _name, _prop):
        try:
            if frame is None or frame.size == 0:
                return
            base_path = self.SAVE_CROP_NG_DIR
            now = datetime.now()
            current_time = now.time()
            shift = "ca_ngay" if dt_time(7, 0) <= current_time <= dt_time(20, 0) else (
                "ca_dem" if current_time >= dt_time(21, 0) or current_time <= dt_time(6, 0) else "ngoai_ca")
            save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d") if shift == "ca_dem" and current_time <= dt_time(
                6, 0) else now.strftime("%Y-%m-%d")
            save_path = os.path.join(base_path, save_date, shift, f"cam{cam}", f"vitri{vitri}", f"D{point}")
            os.makedirs(save_path, exist_ok=True)
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            cv2.imwrite(os.path.join(save_path, f"{self.databacode}_{timestamp}_{_name}_{_prop}.png"), frame)
        except Exception as e:
            print(f"Lỗi save_crop_ng camera {cam}: {e}")

    def save_crop_all(self, cam, frame, vitri, point):
        try:
            if frame is None or frame.size == 0:
                return
            base_path = self.SAVE_CROP_ALL_DIR
            now = datetime.now()
            current_time = now.time()
            shift = "ca_ngay" if dt_time(7, 0) <= current_time <= dt_time(20, 0) else (
                "ca_dem" if current_time >= dt_time(21, 0) or current_time <= dt_time(6, 0) else "ngoai_ca")
            save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d") if shift == "ca_dem" and current_time <= dt_time(
                6, 0) else now.strftime("%Y-%m-%d")
            save_path = os.path.join(base_path, save_date, shift, f"cam{cam}", f"vitri{vitri}", f"D{point}")
            os.makedirs(save_path, exist_ok=True)
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            cv2.imwrite(os.path.join(save_path, f"{self.databacode}_{timestamp}.png"), frame)
        except Exception as e:
            print(f"Lỗi save_crop_all camera {cam}: {e}")

    def demtime(self):
        def update_timer():
            if self.stop:
                self.dem += 1
                self.update_label()
                self.after(1000, update_timer)

        update_timer()

    def update_label(self):
        self.widget_station_infor.label_6.configure(text=str(self.dem) + " s")

    def show_image_click_list(self, event):
        listbox = event.widget if event is not None else self.widget_result_check.listNGbox
        selected_index = listbox.curselection()
        if not selected_index:
            return
        i = selected_index[0]
        if i >= len(self.ng_list_items):
            return
        item = self.ng_list_items[i]
        crop = item.get("crop_frame")
        if crop is not None and getattr(crop, "size", 0) > 0:
            image = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
            selected_lang = listbox.get(i)
            cv2.imshow(selected_lang, image)
            cv2.waitKey(1)
            return
        pc_id = item.get("pc_id")
        cam = item.get("cam")
        vitri = item.get("vitri")
        if pc_id and cam is not None and vitri is not None:
            self.show_pc_cam_image(pc_id, int(cam), int(vitri))

    def bat_dau(self):
        try:
            self.thuchien()
        except Exception:
            print(traceback.format_exc())

    def kiemtra_VT1(self):
        try:
            if self.step_cam == 0:
                self.process_camera_1()
            else:
                print(' chua chup xong VT1')
        except Exception:
            print(traceback.format_exc())

    def kiemtra_VT2(self):
        try:
            if self.step_cam == 1:
                self.process_camera_2()
            else:
                print(' chua chup xong VT1 o vt 2')
        except Exception:
            print(traceback.format_exc())

    def guibarcodeok(self):
        while self.gui_kqdocbarcode:
            self._serial_write_safe(b'\x31')
            print(f'send 0x31 + {self.gui_kqdocbarcode}')
            time.sleep(0.3)

    def guibarcodeng(self):
        while self.gui_kqdocbarcode:
            self._serial_write_safe(b'\x32')
            print('send 0x32')
            time.sleep(0.3)

    def guibangduocVT1(self):
        print('guibangduocVT1')
        started = time.monotonic()
        timeout_logged = False
        while self.guithVT1:
            self._serial_write_safe(b'\x33', context="VT1_READY")
            if not timeout_logged and time.monotonic() - started >= 5.0:
                timeout_logged = True
                self.log_event(
                    "ERROR", "SERIAL_VT1_ACK_TIMEOUT",
                    "Da gui VT1_READY nhung khong nhan ACK 0x12 sau 5 giay"
                )
            time.sleep(0.3)

    def guibangduocVT2(self):
        while self.guithVT2:
            self._serial_write_safe(b'\x34')
            time.sleep(0.3)

    def guikqok(self):
        while self.gui_kq:
            self._serial_write_safe(b'\x35')
            print('send 0x35')
            time.sleep(0.3)

    def guikqng(self):
        while self.gui_kq:
            self._serial_write_safe(b'\x36')
            print('send 0x36')
            time.sleep(0.3)

    def read_serial(self):
        print('cho cum vao an start')
        while True:
            try:
                data = self._serial_read_safe(1)
                if self.PM:
                    if data == b'\x16':
                        print('pm ok')
                        self.da_pm_ok = True
                        data = 0

                    if data == b'\x17':
                        print('pm ng')
                        data = 0
                        self.ui_queue.put({"type": "pm_ng"})

                    if data == b'\x18':
                        data = 0
                        if self.da_pm_ok:
                            self.PM = False
                            self.executor_control.submit(self.send_direct_all, 'PM_OK')
                            self.show_run()

                if data == b'\x16':
                    print('RUN ok')
                    final_status = self.update_current_final_status("OK", data)
                    print(
                        f"Da update database RUN OK: barcode={self.current_barcode}, "
                        f"check_no={self.current_check_no}, serial_data={data!r}, final_status={final_status}"
                    )
                    if self.statistics_window is not None and self.statistics_window.winfo_exists():
                        self.ui_queue.put({"type": "statistics_refresh_summary"})
                    data = 0

                if data == b'\x17':
                    print('RUN ng')
                    final_status = self.update_current_final_status("NG", data)
                    print(
                        f"Da update database RUN NG: barcode={self.current_barcode}, "
                        f"check_no={self.current_check_no}, serial_data={data!r}, final_status={final_status}"
                    )
                    if self.statistics_window is not None and self.statistics_window.winfo_exists():
                        self.ui_queue.put({"type": "statistics_refresh_summary"})
                    # Sau khi DB da la NG, bat buoc cho user hop le quet the.
                    # Chi khi ghi ng_confirmed_by/ng_confirmed_at thanh cong moi gui 0x37.
                    self.start_ng_confirmation_wait(self.current_barcode, self.current_check_no)
                    data = 0
                    # self.open_approval_window()

                # if data == b'\x03':
                #     if self.mocam:
                # self.init_all_cameras()
                # self.mocam = False

                if data == b'\x10':
                    if self._is_ng_confirmation_waiting():
                        print("[NG RFID] Bo qua START 0x10 vi dang cho quet the xac nhan NG")
                        self.ui_queue.put({"type": "ng_confirm_still_waiting"})
                        data = 0
                        continue
                    try:
                        threading.Thread(target=self.doimau, daemon=True).start()
                        threading.Thread(target=self.check_barcode, daemon=True).start()
                        time.sleep(0.1)
                        self._serial_write_safe(b'\x30', context="START_ACK_0x30")
                        data = 0
                    except Exception:
                        print(traceback.format_exc())

                if data == b'\x40':
                    self.initProcess.close()
                    self.ui_queue.put({"type": "barcodeng"})
                    data = 0

                if data == b'\x41':
                    self.initProcess = ScanHome('COM3')
                    threading.Thread(target=self.check_barcode, daemon=True).start()
                    data = 0

                if self.gui_kqdocbarcode:
                    if data == b'\x11':
                        data = 0
                        self.gui_kqdocbarcode = False
                        barcode = self.databacode
                        if not self.PM:
                            check_no = self.create_inspection_check(barcode)
                            self.current_barcode = barcode
                            self.current_check_no = check_no
                        self.ui_queue.put({"type": "close_approval_window"})
                        cycle_id = self.prepare_cluster_cycle(barcode, check_no)
                        self.executor_control.submit(self.send_start_cycle, barcode, cycle_id)
                        print(f"[PC1] START_CYCLE cycle={cycle_id} barcode={barcode} check_no={check_no}")
                        self.dem = 0
                        self.ui_queue.put({"type": "START CHECK", "data": str(barcode)})
                        self.executor_control.submit(self.bat_dau)
                        self.stop = True
                        threading.Thread(target=self.demtime, daemon=True).start()

                if self.guithVT1:
                    if data == b'\x12':
                        print('[SERIAL] VT1 ACK received: 0x12')
                        data = 0
                        self.guithVT1 = False

                if data == b'\x13':
                    if self.guithVT1:
                        self.log_event(
                            "WARNING", "VT2_TRIGGER_WITHOUT_VT1_ACK",
                            "Nhan trigger VT2 0x13 trong khi van dang cho ACK VT1 0x12; dung resend VT1"
                        )
                        self.guithVT1 = False
                    print("0x13")
                    data = 0
                    self._dispatch_vt2_once()

                if self.guithVT2:
                    if data == b'\x14':
                        data = 0
                        self.guithVT2 = False

                if self.gui_kq:
                    if data == b'\x15':
                        data = 0
                        self.gui_kq = False
            except Exception:
                print(traceback.format_exc())

    def doimau(self):
        self.widget_buttom._clear_cam_button_highlight()
        cam_vt_list = [(0, 1), (1, 1), (2, 1), (3, 1),
                       (4, 1), (5, 1), (6, 1), (7, 1), (24, 1),
                       (0, 2), (1, 2), (2, 2), (3, 2), (5, 2)]
        for cam, vt in cam_vt_list:
            attr_name = f"CAM{cam}_VT{vt}"
            widget = getattr(self.widget_buttom, attr_name, None)
            if widget:
                self.widget_buttom.set_cam_button_color(widget, 'green', 'yellow')

    def check_barcode(self):
        try:
            print("\n========== NEW BARCODE CYCLE ==========")

            # Không cho phép dùng barcode chu kỳ trước
            self.databacode = None
            self.current_barcode = None
            self.gui_kqdocbarcode = False

            # 1. Mở COM3 nếu chưa mở
            if not self.initProcess.getSerial():
                self.log_event("ERROR", "BARCODE_COM3_OPEN_FAILED", "Khong mo duoc COM3 barcode")
                print("❌ Không mở được COM3")
                return

            # 2. XÓA dữ liệu cũ TRƯỚC khi bật scan
            self.initProcess.clearBuffer()

            # 3. Đặt scanner về continuous
            self.initProcess.send("continues_mode")

            # 4. Bật scan
            self.initProcess.send("scan_enable")

            # 5. Chờ barcode PHÁT SINH SAU thời điểm clear
            barcode = self.initProcess.readBarcode(timeout=15)

            print(
                f"[BARCODE RETURN] "
                f"{repr(barcode)}"
            )

            if not barcode:
                self.log_event("ERROR", "BARCODE_READ_TIMEOUT", "Khong nhan duoc barcode moi trong 15 giay")
                print("❌ Không nhận được barcode mới")
                return

            # 6. Đây mới là barcode của sản phẩm hiện tại
            self.databacode = barcode
            self.current_barcode = barcode

            print(
                f"✅ BARCODE CURRENT = "
                f"{barcode}"
            )

            self.ui_queue.put({
                "type": "hienthibarcode",
                "barcode": barcode
            })

            self.gui_kqdocbarcode = True

            # Giữ logic chương trình cũ
            self._start_serial_worker(self.guibarcodeok, "BARCODE_OK")

        except Exception as exc:
            self.log_event("ERROR", "BARCODE_RUNTIME_ERROR", f"Loi barcode runtime: {exc}")
            print(traceback.format_exc())

    def _handle_read_fail(self):
        """Xử lý khi đọc thất bại"""
        self.databacode = "NOREAD_" + datetime.now().strftime("%H%M%S_%f")[:-3]
        self.ui_queue.put({
            "type": "hienthibarcode",
            "barcode": self.databacode
        })
        self.gui_kqdocbarcode = True
        print('✅ Gửi barcode thành công')
        self._start_serial_worker(self.guibarcodeok, "BARCODE_OK")
        # Có thể gửi thông báo lỗi về UI nếu cần
        # self.ui_queue.put({"type": "barcode_error", "message": "Không đọc được"})

    def send_direct_all(self, message):
        for ip, port in self.client_list:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(3)
                sock.connect((ip, port))
                sock.send(message.encode('utf-8'))
                print(f"✅ Đã gửi '{message}' tới {ip}:{port}")
                sock.close()
            except Exception as e:
                self.log_event("ERROR", "PC1_COMMAND_SEND_FAILED", f"Gui lenh toi {ip}:{port} that bai: {e} | message={message[:160]}")
                print(f"❌ Lỗi gửi tới {ip}:{port} -> {e}")

    def switch_cam(self, event=None):
        if self.current_view != "PC1":
            return
        self.widget_result_check.listNGbox.selection_clear(0, tk.END)
        if self.ng_cams is not None and len(self.ng_cams) == 0:
            self.ng_cams = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        if not self.ng_cams:
            return
        ng = sorted(self.ng_cams)
        try:
            pos = ng.index(self.current_cam_idx)
            next_pos = (pos + 1) % len(ng)
        except ValueError:
            next_pos = 0
        self.current_cam_idx = ng[next_pos]
        if hasattr(self.widget_buttom, "_show_cam"):
            self.widget_buttom._show_cam(self.current_cam_idx)

    def handle_space_switch_cam(self, event=None):
        self.switch_cam(event)
        return "break"

    def print_running_threads(self):
        threads = threading.enumerate()
        print(f"🧵 Số luồng đang chạy: {len(threads)}")


app_ui = Main_Application()
if __name__ == '__main__':
    central_log_thread = threading.Thread(target=app_ui.central_log_server_loop, daemon=True)
    central_log_thread.start()
    heartbeat_watchdog_thread = threading.Thread(target=app_ui.worker_heartbeat_watchdog_loop, daemon=True)
    heartbeat_watchdog_thread.start()

    thread_nhan = threading.Thread(target=app_ui.read_serial, daemon=True)
    thread_nhan.start()
    thread_approval_card = threading.Thread(target=app_ui.read_approval_card_serial, daemon=True)
    thread_approval_card.start()
    app_ui.bind("<KeyPress-o>", app_ui.open_statistics_window)
    app_ui.bind("<KeyPress-O>", app_ui.open_statistics_window)
    app_ui.bind("<F1>", app_ui.open_approval_window)
    app_ui.bind("<space>", app_ui.handle_space_switch_cam)
    app_ui.protocol("WM_DELETE_WINDOW", app_ui.on_closing)
    app_ui.mainloop()
