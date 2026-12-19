import copy
import json
import image_transfer
import os
import queue
import re
import shutil
import socket
import sys
import threading
import time
import tkinter as tk
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from datetime import datetime, time as dt_time, timedelta
from queue import Empty
from tkinter import messagebox

import cv2
import numpy as np
import serial
import torch
from PIL import Image, ImageTk
from comgrab3 import enumerate_cameras
from patchcore.models.patchcore224 import PatchCore
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))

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
FAX_ONLY_CAM18_VT2_POINTS = {34, 35}

# ================== THIET LAP MARKET - DE TU SUA ==================
# (cam, vt) -> tap POINT CAN BO QUA theo thi truong.
# Them vd: MARKET_DISABLED_POINTS[MARKET_1199][(17, 1)] = {4, 5}
# Luu y: id POINT la so nguyen, dung {20}, KHONG dung set(20)/{"20"}.
MARKET_DISABLED_POINTS = {
    MARKET_1199: {
        (18, 2): {31}
    },
}

# Camera can anh goc + toa do rieng + ORB_ROI khai bao THANG TRONG CODE.
# Gia su CAM17_VT2 la vi tri can doi. Neu la VT1, sua key + duong dan +
# ten bien orb_roi_attr sang cam17vt1_1199 (xem huong dan).
# Khong can thu muc orb_config, khong can JSON ORB ngoai.
MARKET_CAMERA_PROFILES = {
    MARKET_1199: {
        (17, 2): {
            "reference": "anhgoc/cam17vt2_1199.jpg",
            "coordinates": "point_config/cam17vt2_1199.txt",
            "orb_roi_attr": "ORB_ROI_cam17vt2_1199",  # khai bao o __init__ gan ORB_ROI_cam17vt2
        },
        (26, 1): {
            "reference": "anhgoc/cam26vt1_1199.jpg",
            "coordinates": "point_config/cam26vt1_1199.txt",
            "orb_roi_attr": "ORB_ROI_cam26vt1_1199",  # khai bao o __init__ gan ORB_ROI_cam17vt2
        },
    },
}
# ================================================================


class ResultCheck(tk.Frame):
    def __init__(self, parent, pm_mode):
        super().__init__(parent)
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
        if self.pm_mode:
            self.label_image_1 = tk.Label(
                self, text="CHẾ ĐỘ PM MÁY\nHÃY CHO MÁY PM VÀO!! ", font=("Arial", 50),
                fg='blue', borderwidth=1, relief='solid'
            )
        else:
            self.label_image_1 = tk.Label(
                self, text="ĐÃ PM MÁY OK\nBẮT ĐẦU CHẠY.", font=("Arial", 50),
                fg='blue', borderwidth=1, relief='solid')
        self.label_image_1.grid(row=0, column=0, rowspan=4, columnspan=3, sticky=tk.NSEW)

        self.label1 = tk.Label(self, text="RESULT", font=("Arial Bold", 15),
                               borderwidth=1, relief='solid', bg='yellow')
        self.label1.grid(row=0, column=3, sticky=tk.NSEW)

        self.label2 = tk.Label(self, text="None", font=("Arial", 50), bg='orange')
        self.label2.grid(row=1, column=3, sticky=tk.NSEW)

        self.label3 = tk.Label(self, text="NG POINT", font=("Arial Bold", 15),
                               borderwidth=1, relief='solid', bg='yellow')
        self.label3.grid(row=2, column=3, sticky=tk.NSEW)

        self.listNGbox = tk.Listbox(
            self, selectmode=tk.SINGLE, bg='pink', borderwidth=1,
            relief='solid', height=15, selectbackground='red',
            exportselection=False
        )
        self.listNGbox.grid(row=3, column=3, sticky=tk.NSEW)

        self.scroll = tk.Scrollbar(self, orient=tk.VERTICAL, borderwidth=1, relief='solid')
        self.listNGbox['yscrollcommand'] = self.scroll.set
        self.scroll.grid(row=3, column=3, sticky=tk.NS + tk.E)


class StationInfor(tk.Frame):
    def __init__(self, parent, pm_mode):
        super().__init__(parent, bd=2, relief="groove")
        self.grid()
        self.pm_mode = pm_mode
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
        self.label_4 = tk.Label(self, text="IS1200_Cell2_PC2", font=("bold", 20), fg='black')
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

        ##################################### VT1 ###########################
        self.CAM12_VT1 = tk.Button(self, text="CAM12_VT1", command=self.hienthiCAM12_VT1, **btn_style)
        self.CAM12_VT1.grid(column=0, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM13_VT1 = tk.Button(self, text="CAM13_VT1", command=self.hienthiCAM13_VT1, **btn_style)
        self.CAM13_VT1.grid(column=1, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM14_VT1 = tk.Button(self, text="CAM14_VT1", command=self.hienthiCAM14_VT1, **btn_style)
        self.CAM14_VT1.grid(column=2, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM15_VT1 = tk.Button(self, text="CAM15_VT1", command=self.hienthiCAM15_VT1, **btn_style)
        self.CAM15_VT1.grid(column=3, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM16_VT1 = tk.Button(self, text="CAM16_VT1", command=self.hienthiCAM16_VT1, **btn_style)
        self.CAM16_VT1.grid(column=4, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM17_VT1 = tk.Button(self, text="CAM17_VT1", command=self.hienthiCAM17_VT1, **btn_style)
        self.CAM17_VT1.grid(column=5, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM18_VT1 = tk.Button(self, text="CAM18_VT1", command=self.hienthiCAM18_VT1, **btn_style)
        self.CAM18_VT1.grid(column=6, row=0, sticky=tk.NSEW, padx=3, pady=3)

        ########################### VT2 ###########################
        self.CAM14_VT2 = tk.Button(self, text="CAM14_VT2", command=self.hienthiCAM14_VT2, **btn_style)
        self.CAM14_VT2.grid(column=0, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM15_VT2 = tk.Button(self, text="CAM15_VT2", command=self.hienthiCAM15_VT2, **btn_style)
        self.CAM15_VT2.grid(column=1, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM17_VT2 = tk.Button(self, text="CAM17_VT2", command=self.hienthiCAM17_VT2, **btn_style)
        self.CAM17_VT2.grid(column=2, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM18_VT2 = tk.Button(self, text="CAM18_VT2", command=self.hienthiCAM18_VT2, **btn_style)
        self.CAM18_VT2.grid(column=3, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM19_VT2 = tk.Button(self, text="CAM19_VT2", command=self.hienthiCAM19_VT2, **btn_style)
        self.CAM19_VT2.grid(column=4, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM26_VT1 = tk.Button(self, text="CAM26_VT1", command=self.hienthiCAM26_VT1, **btn_style)
        self.CAM26_VT1.grid(column=5, row=1, sticky=tk.NSEW, padx=3, pady=3)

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
            0: "CAM12_VT1",
            1: "CAM13_VT1",
            2: "CAM14_VT1",
            3: "CAM15_VT1",
            4: "CAM16_VT1",
            5: "CAM17_VT1",
            6: "CAM18_VT1",
            7: "CAM14_VT2",
            8: "CAM15_VT2",
            9: "CAM17_VT2",
            10: "CAM18_VT2",
            11: "CAM19_VT2",
            12: "CAM26_VT1",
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

    def hienthiCAM12_VT1(self):
        self._show_cam(0)

    def hienthiCAM13_VT1(self):
        self._show_cam(1)

    def hienthiCAM14_VT1(self):
        self._show_cam(2)

    def hienthiCAM15_VT1(self):
        self._show_cam(3)

    def hienthiCAM16_VT1(self):
        self._show_cam(4)

    def hienthiCAM17_VT1(self):
        self._show_cam(5)

    def hienthiCAM18_VT1(self):
        self._show_cam(6)

    def hienthiCAM14_VT2(self):
        self._show_cam(7)

    def hienthiCAM15_VT2(self):
        self._show_cam(8)

    def hienthiCAM17_VT2(self):
        self._show_cam(9)

    def hienthiCAM18_VT2(self):
        self._show_cam(10)

    def hienthiCAM19_VT2(self):
        self._show_cam(11)

    def hienthiCAM26_VT1(self):
        self._show_cam(12)

    # ──────────────────────────────────────────────
    # Nút XEM ẢNH NG — grid tổng hợp tất cả camera NG
    # ──────────────────────────────────────────────

    def hienthi_anh_ng(self):
        """Hiển thị grid ảnh tổng hợp — PM: tất cả cam, RUN: chỉ cam NG."""
        self._clear_cam_button_highlight()
        try:
            with app_ui.ng_frames_lock:
                ng_snapshot = dict(app_ui.ng_frames)

            if not ng_snapshot:
                app_ui.widget_result_check.label_image_1.configure(
                    image='', text="Không có ảnh trong lần kiểm tra này",
                    font=("Arial", 30), fg='gray'
                )
                app_ui.last_display_mode = "text"
                return

            # ✅ PM mode → build_all_grid (tất cả cam, viền xanh/đỏ)
            # ✅ RUN mode → build_ng_grid (chỉ cam NG)
            if app_ui.PM:
                grid_img = app_ui.build_all_grid(ng_snapshot)
            else:
                grid_img = app_ui.build_ng_grid(ng_snapshot)

            if grid_img is None:
                return

            image = cv2.cvtColor(grid_img, cv2.COLOR_BGR2RGB)
            im_pil = Image.fromarray(image)
            imgtk = ImageTk.PhotoImage(image=im_pil)
            app_ui.widget_result_check.label_image_1.configure(image=imgtk, text='')
            app_ui.widget_result_check.label_image_1.imgtk = imgtk

            app_ui.last_display_imgtk = imgtk
            app_ui.last_ng_imgtk = imgtk
            app_ui.last_display_mode = "ng_grid"
        except Exception:
            print(traceback.format_exc())


class Main_Application(tk.Tk):
    SAVE_ALL_DIR = r"E:\save_all_file"

    def _init_runtime_monitoring(self):
        # PC_ID is set before this method is called.
        self.log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        try:
            os.makedirs(self.log_dir, exist_ok=True)
        except Exception:
            pass
        self._log_file_lock = threading.Lock()
        self.master_log_port = 23459
        self.master_link_stop_event = threading.Event()
        self.master_link_ever_connected = False
        self.master_link_connected = False
        self.master_link_lost_reported = False
        self.master_link_seq = 0
        self.master_log_queue = queue.Queue(maxsize=500)
        self.serial_reconnect_lock = threading.Lock()
        self.serial_connected_once = False
        self.serial_error_reported = False

    def _write_local_log(self, level, code, message):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        level = str(level or "INFO").upper()
        code = str(code or "GENERAL")
        message = str(message or "").replace("\r", " ").replace("\n", " | ")
        line = f"[{ts}][{self.PC_ID}] - [{level}][{code}] {message}"
        print(line)
        try:
            path = os.path.join(self.log_dir, f"IS1200_Cell2_{self.PC_ID}_{datetime.now().strftime('%Y-%m-%d')}.log")
            with self._log_file_lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            pass
        return line

    def _queue_remote_log(self, level, code, message):
        payload = {
            "type": "LOG", "pc": self.PC_ID,
            "level": str(level or "INFO").upper(),
            "code": str(code or "GENERAL"),
            "message": str(message or ""),
            "ts": datetime.now().isoformat(timespec="milliseconds"),
        }
        try:
            self.master_log_queue.put_nowait(payload)
        except queue.Full:
            try:
                self.master_log_queue.get_nowait()
            except Exception:
                pass
            try:
                self.master_log_queue.put_nowait(payload)
            except Exception:
                pass

    def log_event(self, level, code, message, source=None, send_remote=True):
        self._write_local_log(level, code, message)
        if send_remote:
            self._queue_remote_log(level, code, message)

    @staticmethod
    def _socket_send_json_line(sock, payload):
        sock.sendall((json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))

    def _notify_master_lost(self):
        if self.master_link_lost_reported:
            return
        self.master_link_lost_reported = True
        self.master_link_connected = False
        self.log_event(
            "ERROR", "PC1_HEARTBEAT_LOST",
            f"Khong nhan phan hoi heartbeat tu PC1 {self.PC1_IP}:{self.master_log_port}",
            send_remote=False,
        )
        try:
            self.ui_queue.put({"type": "master_connection_lost"})
        except Exception:
            pass

    def _notify_master_restored(self):
        was_lost = self.master_link_lost_reported
        self.master_link_lost_reported = False
        self.master_link_connected = True
        if was_lost:
            self.log_event("INFO", "PC1_HEARTBEAT_RESTORED", "Ket noi heartbeat toi PC1 da phuc hoi")

    def master_heartbeat_loop(self):
        """Persistent TCP heartbeat every 0.5s. Startup before PC1 is intentionally silent."""
        sock = None
        misses = 0
        recv_buffer = bytearray()
        while not self.master_link_stop_event.is_set():
            cycle_started = time.monotonic()
            if sock is None:
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(0.4)
                    sock.connect((self.PC1_IP, self.master_log_port))
                    self.master_link_connected = True
                    first_connect = not self.master_link_ever_connected
                    self.master_link_ever_connected = True
                    misses = 0
                    recv_buffer.clear()
                    if first_connect:
                        self._write_local_log("INFO", "PC1_HEARTBEAT_CONNECTED", f"Connected {self.PC1_IP}:{self.master_log_port}")
                    else:
                        self._notify_master_restored()
                except Exception:
                    try:
                        if sock is not None:
                            sock.close()
                    except Exception:
                        pass
                    sock = None
                    if self.master_link_ever_connected:
                        self._notify_master_lost()
                    time.sleep(0.5)
                    continue

            try:
                self.master_link_seq += 1
                seq = self.master_link_seq
                self._socket_send_json_line(sock, {
                    "type": "PING", "pc": self.PC_ID, "seq": seq,
                    "ts": datetime.now().isoformat(timespec="milliseconds"),
                })

                # Flush a bounded number of log records per heartbeat so heartbeat is never starved.
                sent_records = []
                for _ in range(20):
                    try:
                        item = self.master_log_queue.get_nowait()
                    except Empty:
                        break
                    try:
                        self._socket_send_json_line(sock, item)
                        sent_records.append(item)
                    except Exception:
                        try:
                            self.master_log_queue.put_nowait(item)
                        except Exception:
                            pass
                        raise

                got_pong = False
                deadline = time.monotonic() + 0.42
                while time.monotonic() < deadline and not got_pong:
                    remaining = max(0.02, deadline - time.monotonic())
                    sock.settimeout(remaining)
                    try:
                        chunk = sock.recv(4096)
                    except socket.timeout:
                        break
                    if not chunk:
                        raise ConnectionError("PC1 closed heartbeat socket")
                    recv_buffer.extend(chunk)
                    while b"\n" in recv_buffer:
                        raw, _, rest = recv_buffer.partition(b"\n")
                        recv_buffer = bytearray(rest)
                        if not raw.strip():
                            continue
                        try:
                            payload = json.loads(raw.decode("utf-8", errors="replace"))
                        except Exception:
                            continue
                        if str(payload.get("type") or "").upper() == "PONG" and payload.get("seq") == seq:
                            got_pong = True
                            break
                if got_pong:
                    misses = 0
                    self.master_link_connected = True
                else:
                    misses += 1
                    if misses >= 3:
                        raise TimeoutError("3 heartbeat PONG lien tiep bi mat")
            except Exception:
                try:
                    sock.close()
                except Exception:
                    pass
                sock = None
                misses = 0
                if self.master_link_ever_connected:
                    self._notify_master_lost()

            elapsed = time.monotonic() - cycle_started
            if elapsed < 0.5:
                time.sleep(0.5 - elapsed)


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
            print(f"[MARKET] PC2 khôi phục: {MARKET_DISPLAY.get(market, market)}")
            return market
        except FileNotFoundError:
            return DEFAULT_MARKET
        except Exception:
            print("[MARKET] PC2 lỗi đọc market_state.json:")
            print(traceback.format_exc())
            return DEFAULT_MARKET

    def save_market_mode(self):
        tmp_path = MARKET_STATE_FILE + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"market": self.market_mode}, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, MARKET_STATE_FILE)
        except Exception:
            print("[MARKET] PC2 lỗi lưu market_state.json:")
            print(traceback.format_exc())
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def _market_reference_path_cam18(self, market=None):
        market = self.market_mode if market is None else self._normalize_market(market)
        if market == MARKET_1200_FAX:
            preferred = os.path.join("anhgoc", "cam18vt2_fax.jpg")
        else:
            preferred = os.path.join("anhgoc", "cam18vt2_fax.jpg")
        legacy = os.path.join("anhgoc", "cam18vt2.jpg")
        if os.path.exists(preferred):
            return preferred
        if os.path.exists(legacy):
            print(f"[MARKET][WARNING] Thiếu {preferred}; tạm dùng ảnh cũ {legacy}")
            return legacy
        return preferred

    @staticmethod
    def _market_profile_attrs(cam, vt):
        prefix = f"cam{cam}_vt{vt}"
        return (f"anh_goc_{prefix}", f"kp_{prefix}", f"des_{prefix}",
                f"toado_CAM{cam}_VT{vt}", f"ORB_ROI_cam{cam}vt{vt}")

    def _ensure_market_base_profiles(self):
        """Giu tai nguyen mac dinh de tra ve 1200 ma khong bi nhiem data 1199."""
        if hasattr(self, "_market_base_profiles"):
            return
        defaults = {}
        keys = {key for items in MARKET_CAMERA_PROFILES.values() for key in items}
        for cam, vt in keys:
            attrs = self._market_profile_attrs(cam, vt)
            vals = tuple(getattr(self, attr) for attr in attrs)
            if vals[0] is None or not isinstance(vals[3], list) or not isinstance(vals[4], list):
                raise ValueError(f"CAM{cam}_VT{vt}: anh goc / toa do / ORB mac dinh chua tai duoc")
            defaults[(cam, vt)] = vals
        self._market_base_profiles = defaults

    def _load_market_profile(self, market, cam, vt, config):
        """Load reference + coordinates, lay ORB_ROI da khai bao trong chuong trinh."""
        path_ref = config["reference"]
        path_points = config["coordinates"]
        roi_attr = config["orb_roi_attr"]
        for path in (path_ref, path_points):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"MARKET={market} CAM{cam}_VT{vt}: thieu {path}")
        image, kp, des = self.load_orrigin_image_orb(path_ref)
        if image is None or des is None or not len(kp):
            raise ValueError(f"MARKET={market} CAM{cam}_VT{vt}: anh goc khong co ORB dac trung: {path_ref}")
        coords = self.load_coordinates(path_points)
        if not isinstance(coords, list) or not coords:
            raise ValueError(f"MARKET={market} CAM{cam}_VT{vt}: danh sach toa do trong/rong: {path_points}")
        for point in coords:
            if not isinstance(point, dict) or not all(field in point for field in ("POINT", "X", "Y", "SIZE")):
                raise ValueError(f"MARKET={market} CAM{cam}_VT{vt}: POINT khong hop le trong {path_points}")
            int(point["POINT"])
            if int(point["SIZE"]) <= 0:
                raise ValueError(f"MARKET={market} CAM{cam}_VT{vt}: SIZE khong hop le trong {path_points}")

        # vung ORB config duoc khai bao duoi __init__, gan ORB_ROI_cam17vt2.
        roi_raw = getattr(self, roi_attr, None)
        if not isinstance(roi_raw, list) or not roi_raw:
            raise ValueError(f"MARKET={market} CAM{cam}_VT{vt}: chua khai bao vung ORB {roi_attr} trong code")
        zones = []
        img_h, img_w = image.shape[:2]
        for index, zone in enumerate(roi_raw, 1):
            if not isinstance(zone, dict) or not isinstance(zone.get("xywh"), (tuple, list)) or len(zone["xywh"]) != 4:
                raise ValueError(f"{roi_attr}: vung ORB {index} phai co xywh gom 4 so")
            x, y, w, h = (int(value) for value in zone["xywh"])
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > img_w or y + h > img_h:
                raise ValueError(f"{roi_attr}: vung ORB {index} vuot anh ({img_w}x{img_h})")
            zones.append({"name": str(zone.get("name") or f"Vung {index}"), "xywh": (x, y, w, h)})
        print(f"[MARKET] {market} CAM{cam}_VT{vt}: {path_ref}, {len(coords)} POINT, {len(zones)} vung ORB (trong code)")
        return (image, kp, des, coords, zones)

    def is_point_enabled_for_market(self, cam, vitri, point):
        point_id = int(point.get("POINT", -1))
        if int(cam) == 18 and int(vitri) == 2 and point_id in FAX_ONLY_CAM18_VT2_POINTS:
            return self.market_mode == MARKET_1200_FAX
        disabled = MARKET_DISABLED_POINTS.get(self.market_mode, {}).get((int(cam), int(vitri)), set())
        return point_id not in disabled

    def update_market_total_points(self):
        # 133 = tong POINT nen cua PC2 voi toa do 1200.
        base_total = 133
        adjustment = 0
        for key, defaults in getattr(self, "_market_base_profiles", {}).items():
            attr = self._market_profile_attrs(*key)[3]
            current_coords = getattr(self, attr, defaults[3]) or []
            adjustment += len(current_coords) - len(defaults[3])
        total = base_total + adjustment
        if self.market_mode != MARKET_1200_FAX:
            total -= sum(int(point.get("POINT", -1)) in FAX_ONLY_CAM18_VT2_POINTS
                         for point in (getattr(self, "toado_CAM18_VT2", []) or []))
        for (cam, vt), disabled in MARKET_DISABLED_POINTS.get(self.market_mode, {}).items():
            coords = getattr(self, f"toado_CAM{cam}_VT{vt}", []) or []
            total -= sum(int(point.get("POINT", -1)) in disabled for point in coords)
        self.total_points = max(0, total)
        print(f"[MARKET] PC2 total_points={self.total_points} market={self.market_mode}")

    def _update_market_ui(self):
        display = MARKET_DISPLAY.get(self.market_mode, self.market_mode)
        try:
            self.title(f"IS1200_Cell2_PC2 - RUN MODE - MARKET: {display}")
        except Exception:
            pass
        try:
            if hasattr(self, "widget_station_infor") and self.widget_station_infor.winfo_exists():
                self.widget_station_infor.label_4.config(text=f"IS1200_PC2 | {display}")
        except Exception:
            pass

    def apply_market_mode(self, market, persist=True, reload_reference=True):
        """Doi market nhu 1 transaction: tai du data truoc, sau do moi commit."""
        market = self._normalize_market(market)
        old_market = getattr(self, "market_mode", DEFAULT_MARKET)
        if reload_reference and hasattr(self, "orb"):
            if getattr(self, "market_assets_ready", False) and getattr(self, "_applied_resource_market", None) == market:
                return True
            try:
                self._ensure_market_base_profiles()
                desired_cam18 = self._market_reference_path_cam18(market)
                if (getattr(self, "_active_cam18_ref_path", None) == desired_cam18
                        and getattr(self, "anh_goc_cam18_vt2", None) is not None):
                    cam18_payload = (self.anh_goc_cam18_vt2, self.kp_cam18_vt2, self.des_cam18_vt2)
                else:
                    cam18_payload = self.load_orrigin_image_orb(desired_cam18)
                    if cam18_payload[0] is None:
                        raise ValueError(f"CAM18_VT2: khong load duoc {desired_cam18}")

                prepared_profiles = {}
                overrides = MARKET_CAMERA_PROFILES.get(market, {})
                for key, default_data in self._market_base_profiles.items():
                    spec = overrides.get(key)
                    prepared_profiles[key] = (self._load_market_profile(market, *key, spec)
                                              if spec else default_data)
            except Exception as exc:
                self.market_assets_ready = False
                self.log_event("ERROR", "MARKET_PROFILE_LOAD_FAILED",
                               f"Khong the doi sang market={market}; GIU market={old_market}; {exc}")
                return False

            # Commit chi khi TOAN BO du lieu da nap thanh cong.
            self.anh_goc_cam18_vt2, self.kp_cam18_vt2, self.des_cam18_vt2 = cam18_payload
            self._active_cam18_ref_path = desired_cam18
            for key, payload in prepared_profiles.items():
                attrs = self._market_profile_attrs(*key)
                for attr, value in zip(attrs, payload):
                    # zones mutate dxdy during ORB alignment; never mutate normal template.
                    setattr(self, attr, copy.deepcopy(value) if attr.startswith("ORB_ROI_") else value)
            self._applied_resource_market = market
            self.market_assets_ready = True

        self.market_mode = market
        if hasattr(self, "total_points"):
            self.update_market_total_points()
        if persist:
            self.save_market_mode()
        if hasattr(self, "ui_queue"):
            self.ui_queue.put({"type": "market_changed", "market": market})
        else:
            self._update_market_ui()
        if old_market != market:
            print(f"[MARKET] PC2 -> {MARKET_DISPLAY.get(market, market)}")
        return True

    def _warn_market_profile_startup(self):
        if not getattr(self, "market_assets_ready", False):
            messagebox.showerror("LỖI CẤU HÌNH THỊ TRƯỜNG",
                                 "PC2 chưa tải được đủ ảnh gốc / tọa độ / vùng ORB. "
                                 "Đã khóa START_CYCLE để tránh kiểm tra sai thị trường. "
                                 "Xem log MARKET_PROFILE_LOAD_FAILED.", parent=self)

    SAVE_NG_DIR = r"E:\save_file_ng"
    SAVE_CROP_ALL_DIR = r"E:\save_crop_all"
    SAVE_CROP_NG_DIR = r"E:\save_crop_ng"

    def __init__(self):
        super().__init__()
        self.PC_ID = "PC2"
        self._init_runtime_monitoring()
        self.title("Giao Dien Inside 2025")
        self.geometry('1200x900')
        self.grid()
        self.state("zoomed")
        self.rowconfigure(0, minsize=100, weight=1)
        self.rowconfigure(1, minsize=500, weight=1)
        self.rowconfigure(2, minsize=100, weight=1)
        self.columnconfigure(0, minsize=800, weight=1)
        # RUN-ONLY + MARKET: khôi phục thị trường lần cuối trước khi dựng UI.
        self.PM = False
        self.da_pm_ok = True
        self.market_mode = self.load_market_mode()
        self.show_run()

        self.so_cam_da_chup = 0
        self.camera_counter_lock = threading.Lock()
        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.xl = 0
        self.ng = 0
        self.lanxl = 0
        self.lankt = 0
        self.barcodes = None
        self.databacode = None
        self.current_cam_idx = 0
        self.queue_xl_anh = queue.Queue()
        self.results_queue = queue.Queue()
        self.ui_queue = queue.Queue()
        self.frame_lock = threading.Lock()
        self.latest_frames = {cam: None for cam in [12, 13, 14, 15, 16, 17, 18, 19, 26]}
        self.xoafile()
        self.camera_running = True
        self.list_ng = []
        self.ng_cams = []
        self.so_nut_an = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        self.stop = False
        self.kq_ng = False
        # self.server_ip = '10.255.129.101'  # IP server
        self.server_ip = '192.168.50.10'  # IP server
        self.server_port = 12345
        self.listen_port = 23456  # Port để chờ server gửi trực tiếp
        # Phase 2-4: PC2 là worker, PC1 là máy master/image server
        self.PC_ID = "PC2"
        self.PC1_IP = self.server_ip
        self.current_cycle_id = None
        self.processing_cycle_id = None
        self.image_send_lock = threading.Lock()
        self.image_send_futures = []

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.CAM_LOCATION_REF = {
            "cam12": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(5)#USB(1)#USBMI(0)",#
            "cam13": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(1)#USBMI(0)",#
            "cam14": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(2)#USBMI(0)",#
            "cam15": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(9)#USBMI(0)",#
            "cam16": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(10)#USBMI(0)",#
            "cam17": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(4)#USBMI(0)",#
            "cam18": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(6)#USBMI(0)",#
            "cam19": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(3)#USBMI(0)",#
            "cam26": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(8)#USBMI(0)",  #
        }
        self.map_cam()
        self.orb = cv2.ORB_create(500)
        self.start = False

        # ✅ FIX: Khai báo TẤT CẢ biến liên quan đến camera_reader
        #         TRƯỚC KHI gọi init_all_cameras() để tránh AttributeError
        #         khi thread reader khởi động và truy cập các thuộc tính này
        self.camera_error_flags = {}
        self.current_camera_errors = set()

        self.MAX_RECONNECT = 3
        self.camera_popup_showing = False

        cam_list = [12, 13, 14, 15, 16, 17, 18, 19, 26]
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

        self.last_reset_date = datetime.now().date()
        self.total_points = 133
        self.update_market_total_points()
        # Executor architecture: keep control/camera/image/point/save workloads isolated.
        # This prevents nested ThreadPool starvation where process_image waits for
        # process_single_point tasks queued behind itself in the same pool.
        self.executor_control = ThreadPoolExecutor(max_workers=6, thread_name_prefix="PC2-CTRL")
        self.executor_camera = ThreadPoolExecutor(max_workers=10, thread_name_prefix="PC2-CAM")
        self.executor_process = ThreadPoolExecutor(max_workers=10, thread_name_prefix="PC2-IMG")
        self.executor_point = ThreadPoolExecutor(max_workers=4, thread_name_prefix="PC2-POINT")
        self.executor_save = ThreadPoolExecutor(max_workers=8, thread_name_prefix="PC2-SAVE")
        # Backward-compatible aliases for any legacy/non-critical code path.
        self.executor = self.executor_control
        self.executor_ai = self.executor_camera
        self.after(20, self.ui_loop)
        self.Init_orb()
        self.Init_load_orb()

        self.ORB_ROI_cam12vt1 = [
            {"name": "Frame_1", "xywh": (558, 536, 589, 454)},
            {"name": "Frame_2", "xywh": (1025, 271, 451, 428)},
            {"name": "Frame_3", "xywh": (548, 27, 477, 509)}
        ]
        self.ORB_ROI_cam13vt1 = [
            {"name": "Frame_1", "xywh": (12, 196, 676, 432)},
            {"name": "Frame_2", "xywh": (481, 484, 915, 582)},
        ]
        self.ORB_ROI_cam14vt1 = [
            {"name": "Frame_1", "xywh": (470, 46, 534, 474)},
            {"name": "Frame_2", "xywh": (699, 732, 613, 298)},
            {"name": "Frame_3", "xywh": (1268, 342, 429, 584)},
        ]
        self.ORB_ROI_cam14vt2 = [
            {"name": "Frame_1", "xywh": (739, 734, 342, 258)},
            {"name": "Frame_2", "xywh": (483, 83, 595, 633)},
        ]
        self.ORB_ROI_cam15vt1 = [
            {"name": "Frame_1", "xywh": (28, 274, 878, 710)},
            {"name": "Frame_2", "xywh": (885, 27, 762, 976)},
        ]
        self.ORB_ROI_cam15vt2 = [
            {"name": "Frame_1", "xywh": (993, 316, 502, 755)},
            # {"name": "Frame_2", "xywh": (619, 87, 426, 250)},
            {"name": "Frame_2", "xywh": (758, 136, 331, 232)},
        ]
        self.ORB_ROI_cam16vt1 = [
            {"name": "Frame_1", "xywh": (107, 477, 314, 337)},
            {"name": "Frame_2", "xywh": (323, 477, 956, 337)},
            {"name": "Frame_3", "xywh": (1227, 479, 328, 337)},
            {"name": "Frame_4", "xywh": (1630, 672, 254, 256)}
        ]
        self.ORB_ROI_cam17vt1 = [
            {"name": "Frame_2", "xywh": (924, 169, 632, 514)},
            {"name": "Frame_2", "xywh": (250, 507, 1167, 538)},
            {"name": "Frame_3", "xywh": (1176, 25, 661, 1049)}
        ]
        self.ORB_ROI_cam17vt2 = [
            {"name": "Frame_2", "xywh": (740, 364, 848, 606)},
            {"name": "Frame_2", "xywh": (119, 633, 246, 344)},
            {"name": "Frame_3", "xywh": (116, 30, 180, 180)}
        ]

        self.ORB_ROI_cam26vt1 = [
            {"name": "Frame_2", "xywh": (50, 433, 252, 180)}
        ]

        # ================== ORB ROI RIENG - THI TRUONG 1199 ==================
        # Chi su dung cho CAM17_VT2 khi market_mode == MARKET_1199.
        # QUAN TRONG: hien tai tam de RONG vi chua co toa do ORB thuc te cua 1199.
        # Hay ve ROI tren anh 1199 roi them cac dong theo mau ben duoi.
        # Khong tu dong dung lai ROI 1200: thieu vung => PC2 chan START_CYCLE.
        self.ORB_ROI_cam17vt2_1199 = [
            {"name": "Frame_1", "xywh": (85, 33, 555, 388)},
            {"name": "Frame_1", "xywh": (98, 611, 511, 303)},
            {"name": "Frame_1", "xywh": (699, 290, 409, 608)},
            {"name": "Frame_1", "xywh": (1127, 273, 589, 360)},
            {"name": "Frame_1", "xywh": (1125, 668, 589, 394)},
            {"name": "Frame_1", "xywh": (442, 787, 10, 290)},
        ]

        self.ORB_ROI_cam26vt1_1199 = [
            {"name": "Frame_2", "xywh": (471, 195, 829, 585)}
        ]
        # ================================================================

        self.ORB_ROI_cam18vt1 = [
            {"name": "Frame_1", "xywh": (0, 33, 996, 735)},
            {"name": "Frame_2", "xywh": (1338, 88, 565, 789)},
            {"name": "Frame_3", "xywh": (531, 780, 1039, 271)},
        ]
        self.ORB_ROI_cam18vt2 = [
            {"name": "Frame_1", "xywh": (143, 532, 12, 14)},
            {"name": "Frame_2", "xywh": (172, 515, 1109, 549)},
            {"name": "Frame_3", "xywh": (1002, 53, 265, 621)},
            {"name": "Frame_4", "xywh": (1223, 21, 335, 676)},
            {"name": "Frame_5", "xywh": (183, 38, 772, 481)},
            {"name": "Frame_6", "xywh": (1195, 693, 657, 362)}
        ]
        self.ORB_ROI_cam19vt2 = [
            {"name": "Frame_1", "xywh": (226, 423, 476, 325)},
            {"name": "Frame_2", "xywh": (631, 447, 494, 598)},
        ]

        self.ORB_ROI_LARGE_CAM12_VT1_PM = [
            {"name": "VÙNG1", "xywh": (561, 538, 858, 515)}
        ]
        self.ORB_ROI_LARGE_CAM13_VT1_PM = [
            {"name": "VÙNG1", "xywh": (56, 222, 516, 378)},
        ]
        self.ORB_ROI_LARGE_CAM14_VT1_PM = [
            {"name": "VÙNG1", "xywh": (439, 634, 930, 357)}
        ]
        self.ORB_ROI_LARGE_CAM15_VT1_PM = [
            {"name": "VÙNG1", "xywh": (19, 612, 689, 328)},
            # {"name": "VÙNG2", "xywh": (99, 753, 313, 234)}
        ]
        self.ORB_ROI_LARGE_CAM16_VT1_PM = [
            {"name": "VÙNG1", "xywh": (1692, 668, 223, 314)},
            {"name": "VÙNG2", "xywh": (776, 489, 532, 368)}
        ]
        self.ORB_ROI_LARGE_CAM17_VT1_PM = [
            {"name": "VÙNG1", "xywh": (1338, 117, 552, 288)},
            {"name": "VÙNG2", "xywh": (1675, 702, 216, 361)}
        ]
        self.ORB_ROI_LARGE_CAM18_VT2_PM = [
            {"name": "VÙNG1", "xywh": (87, 751, 1618, 294)},
        ]
        self.ORB_ROI_LARGE_CAM19_VT2_PM = [
            {"name": "VÙNG1", "xywh": (275, 392, 489, 374)},
            {"name": "VÙNG4", "xywh": (788, 590, 376, 416)},
        ]
        # self.load_checkpoints()

        # Vung ORB mac dinh da duoc khai bao day du o tren: moi ap dung profile.
        if not self.apply_market_mode(self.market_mode, persist=False, reload_reference=True):
            self.after(900, self._warn_market_profile_startup)

        # === DASHBOARD READY ================================================
        self.DASHBOARD_IP = "192.168.50.10"
        self.DASHBOARD_EVENT_PORT = 6200
        self.APP_PC_ID = "PC2"

        self.app_ready = False
        self._dashboard_event_seq = 0
        self._ready_heartbeat_started = False
        # Chỉ READY sau khi toàn bộ __init__ đã xong và mainloop bắt đầu.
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

        menubar = tk.Menu(self)

        mode_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        mode_menu.add_command(
            label="RUN MODE",
            command=self.show_run

        )

        menubar.add_cascade(
            label="MODE",
            menu=mode_menu
        )

        self.config(menu=menubar)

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

        self.clear_ui()

        self.config(menu="")

        self.widget_station_infor = StationInfor(self, pm_mode=False)
        self.widget_station_infor.grid(
            row=0,
            column=0,
            sticky=tk.N + tk.S + tk.E + tk.W
        )

        self.widget_result_check = ResultCheck(self, pm_mode=False)
        self.widget_result_check.grid(
            row=1,
            column=0,
            sticky=tk.N + tk.S + tk.E + tk.W
        )
        self.bind_result_check_events()

        self.widget_buttom = Buttom_frame(self, pm_mode=False)
        self.widget_buttom.grid(
            row=2,
            column=0,
            sticky=tk.N + tk.S + tk.E + tk.W
        )

        self._update_market_ui()
        print(f"RUN MODE | MARKET={MARKET_DISPLAY.get(self.market_mode, self.market_mode)}")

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
        duongdan2 = self.SAVE_CROP_NG_DIR
        duongdan3 = self.SAVE_CROP_ALL_DIR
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

        cam_indices = [self.cam12, self.cam13, self.cam14, self.cam15,
                       self.cam16, self.cam17, self.cam18, self.cam19, self.cam26]

        with ThreadPoolExecutor(max_workers=7) as executor:
            results = list(executor.map(self.Init_camera, cam_indices))

        self.cap12, self.cap13, self.cap14, self.cap15, \
        self.cap16, self.cap17, self.cap18, self.cap19, self.cap26 = results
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
        for idx, (cam_so, cap) in enumerate(zip([12, 13, 14, 15, 16, 17, 18, 19, 26], results)):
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
        for i in [12, 13, 14, 15, 16, 17, 18, 19, 26]:  # ← Sửa ở đây
            cap = getattr(self, f"cap{i}", None)
            if cap is not None:
                try:
                    cap.release()
                except:
                    pass
                setattr(self, f"cap{i}", None)

    def capture_and_process(self, cam_so, cap, vitri, toado, anhgoc, roi_large, *models):
        try:
            print(f"[CAP] cam {cam_so} vt{vitri}")
            if cap is None:
                self.show_camera_error([f"CAM{cam_so} mất kết nối"])
                return

            MAX_BLACK_RETRY = 10
            RETRY_DELAY = 0.20
            MAX_WAIT_RECONNECT = 18  # tăng thời gian chờ

            black_count = 0
            frame1 = None

            for attempt in range(1, MAX_BLACK_RETRY + 1):
                with self.frame_lock:
                    frame1 = self.latest_frames.get(cam_so)

                if frame1 is None or self.is_black_image(frame1, threshold=20):
                    black_count += 1
                    print(f"[CAM {cam_so}] ⚫ Black frame #{black_count}/{MAX_BLACK_RETRY}")

                    if black_count >= MAX_BLACK_RETRY:
                        print(f"[CAM {cam_so}] Đen liên tục → Force Reconnect")
                        self.force_reconnect_camera(cam_so)

                        # ==================== CHỜ FRAME MỚI SAU RECONNECT ====================
                        print(f"[CAM {cam_so}] Đang chờ frame ổn định sau reconnect...")
                        waited = 0.0
                        stable_frame = None
                        max_attempts = int(MAX_WAIT_RECONNECT / 0.3)

                        for i in range(max_attempts):
                            time.sleep(0.3)  # delay vừa phải
                            waited += 0.3

                            with self.frame_lock:
                                temp_frame = self.latest_frames.get(cam_so)

                            if temp_frame is None:
                                continue

                            if self.is_black_image(temp_frame, threshold=20):
                                print(f"[CAM {cam_so}] Vẫn đen (lần {i + 1})")
                                continue

                            if self.is_too_bright(temp_frame, threshold=230):
                                print(f"[CAM {cam_so}] Frame quá sáng")
                                continue

                            # Đã có frame tốt
                            stable_frame = temp_frame.copy()
                            print(f"[CAM {cam_so}] ✅ Frame ổn định sau {waited:.1f}s")
                            break

                        if stable_frame is None:
                            print(f"❌ [CAM {cam_so}] TIMEOUT - Không lấy được ảnh mới sau reconnect")
                            self.show_camera_error([f"CAM{cam_so} timeout: không có frame hợp lệ"])
                            return  # Quan trọng: Dừng, không xử lý ảnh cũ

                        frame1 = stable_frame
                        break
                    else:
                        time.sleep(RETRY_DELAY)
                        continue

                # Frame tốt ngay từ đầu
                print(f"[CAM {cam_so}] ✅ Frame OK")
                break

            # Kiểm tra cuối cùng
            if frame1 is None or self.is_black_image(frame1, threshold=20) or self.is_too_bright(frame1, 230):
                print(f"❌ [CAM {cam_so}] Không có frame hợp lệ → BỎ QUA")
                self.show_camera_error([f"CAM{cam_so} không có ảnh hợp lệ"])
                return

            # ====================== TIẾP TỤC XỬ LÝ ======================
            if cam_so in [13, 15, 18, 19]:
                frame = cv2.rotate(frame1, cv2.ROTATE_180)
            else:
                frame = frame1

            # Gửi ảnh RAW full-size về PC1; không gửi crop/barcode trong gói ảnh.
            cycle_id = self.processing_cycle_id
            image_future = self.executor_save.submit(
                image_transfer.send_image, self.PC1_IP, cam_so, vitri,
                self.PC_ID, "raw", False, frame.copy(), cycle_id=cycle_id, wait_ack=True
            )
            self._track_image_future(image_future)

            with self.allow_put_lock:
                if not self.allow_put:
                    return

            self.queue_xl_anh.put((frame, cam_so, vitri, toado, anhgoc, roi_large, cycle_id, *models))

            with self.queue_put_lock:
                if vitri == 1:
                    self.queue_put_count_vt1 += 1
                else:
                    self.queue_put_count_vt2 += 1

        except Exception as e:
            self.log_event("ERROR", "CAMERA_CAPTURE_RUNTIME_ERROR", f"CAM{cam_so} VT{vitri}: {e}")
            print(f"[capture_and_process] CAM{cam_so} ERROR: {e}")
            traceback.print_exc()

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
            self.show_reconnect_failed_popup(cam_id)

    # ──────────────────────────────────────────────
    # ON CLOSING
    # ──────────────────────────────────────────────

    def on_closing(self):
        """Đóng app — set camera_running=False để tất cả reader thread tự thoát"""
        print("🛑 Shutting down application...")
        self.master_link_stop_event.set()
        self.camera_running = False
        self.guithVT1 = False
        self.guithVT2 = False
        self.gui_kq = False
        self.gui_kqdocbarcode = False

        time.sleep(0.5)

        for i in [12, 13, 14, 15, 16, 17, 18, 19, 26]:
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
        self.cam12 = resolved.get("cam12", -1)
        self.cam13 = resolved.get("cam13", -1)
        self.cam14 = resolved.get("cam14", -1)
        self.cam15 = resolved.get("cam15", -1)
        self.cam16 = resolved.get("cam16", -1)
        self.cam17 = resolved.get("cam17", -1)
        self.cam18 = resolved.get("cam18", -1)
        self.cam19 = resolved.get("cam19", -1)
        self.cam26 = resolved.get("cam26", -1)
        print(
            f'{self.cam12},{self.cam13},{self.cam14},{self.cam15},{self.cam16},{self.cam17},{self.cam18},{self.cam19},{self.cam26}')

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
        self.qty_ok = data.get("ok", 0)
        self.qty_ng = data.get("ng", 0)
        self.qty_all = data.get("all", 0)
        self.widget_station_infor.label_11.config(text=self.qty_ok)
        self.widget_station_infor.label_12.config(text=self.qty_ng)
        self.widget_station_infor.label_13.config(text=self.qty_all)
        with open("sanluong.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def ghifile(self, ok, ng, all):
        data = {"ok": ok, "ng": ng, "all": all}
        with open("sanluong.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def Init_load_orb(self):
        try:
            paths = {
                "cam12_vt1": r"anhgoc\cam12vt1.jpg",
                "cam13_vt1": r"anhgoc\cam13vt1.jpg",
                "cam14_vt1": r"anhgoc\cam14vt1.jpg",
                "cam14_vt2": r"anhgoc\cam14vt2.jpg",
                "cam15_vt1": r"anhgoc\cam15vt1.jpg",
                "cam15_vt2": r"anhgoc\cam15vt2.jpg",
                "cam16_vt1": r"anhgoc\cam16vt1.jpg",
                "cam17_vt1": r"anhgoc\cam17vt1.jpg",
                "cam17_vt2": r"anhgoc\cam17vt2.jpg",
                "cam18_vt1": r"anhgoc\cam18vt1.jpg",
                "cam18_vt2": self._market_reference_path_cam18(),
                "cam19_vt2": r"anhgoc\cam19vt2.jpg",

                "cam26_vt1": r"anhgoc\cam26vt1.jpg",

                "cam12vt1pm": r"anh_PM/cam12vt1.jpg",
                "cam13vt1pm": r"anh_PM/cam13vt1.jpg",
                "cam14vt1pm": r"anh_PM/cam14vt1.jpg",
                "cam15vt1pm": r"anh_PM/cam15vt1.jpg",
                "cam16vt1pm": r"anh_PM/cam16vt1.jpg",
                "cam17vt1pm": r"anh_PM/cam17vt1.jpg",
                "cam18vt2pm": r"anh_PM/cam18vt2.jpg",
                "cam19vt2pm": r"anh_PM/cam19vt2.jpg", }

            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = {
                    name: executor.submit(self.load_orrigin_image_orb, path)
                    for name, path in paths.items()
                }
                # Lấy kết quả từ từng thread
                for name, future in futures.items():
                    img, kp, des = future.result()
                    setattr(self, f"anh_goc_{name}", img)
                    setattr(self, f"kp_{name}", kp)
                    setattr(self, f"des_{name}", des)
                    if name == "cam18_vt2":
                        self._active_cam18_ref_path = paths[name]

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
            ("model_CAM12_0", self.model_CAM12_0),
            ("model_CAM12_1", self.model_CAM12_1),
            ("model_CAM12VT1_2", self.model_CAM12VT1_2),
            ("model_CAM13_0", self.model_CAM13_0),
            ("model_CAM13_1", self.model_CAM13_1),
            ("model_CAM13_2", self.model_CAM13_2),
            ("model_CAM14_0", self.model_CAM14_0),
            ("model_CAM14_1", self.model_CAM14_1),
            ("model_CAM14VT2_2", self.model_CAM14VT2_2),
            ("model_CAM15_0", self.model_CAM15_0),
            ("model_CAM15_1", self.model_CAM15_1),
            ("model_CAM15_2", self.model_CAM15_2),
            ("model_CAM15_3", self.model_CAM15_3),
            ("model_CAM15VT2_4", self.model_CAM15VT2_4),
            ("model_CAM16_0", self.model_CAM16_0),
            ("model_CAM16_1", self.model_CAM16_1),
            ("model_CAM16_2", self.model_CAM16_2),
            ("model_CAM16vt1_3", self.model_CAM16vt1_3),
            ("model_CAM16vt1_4", self.model_CAM16vt1_4),
            ("model_CAM17_0", self.model_CAM17_0),
            ("model_CAM17_1", self.model_CAM17_1),
            ("model_CAM17_2", self.model_CAM17_2),
            ("model_CAM17_3", self.model_CAM17_3),
            ("model_CAM17_4", self.model_CAM17_4),
            ("model_CAM17_5", self.model_CAM17_5),
            ("model_CAM17_6", self.model_CAM17_6),
            ("model_CAM17vt1_7", self.model_CAM17vt1_7),
            ("model_CAM17vt1_8", self.model_CAM17vt1_8),
            ("model_CAM18_0", self.model_CAM18_0),
            ("model_CAM18_1", self.model_CAM18_1),
            ("model_CAM18_2", self.model_CAM18_2),
            ("model_CAM18_3", self.model_CAM18_3),
            ("model_CAM18_4", self.model_CAM18_4),
            ("model_CAM18_5", self.model_CAM18_5),
            ("model_CAM18_6", self.model_CAM18_6),
            ("model_CAM18VT1_7", self.model_CAM18VT1_7),
            ("model_CAM18VT2_8", self.model_CAM18VT2_8),
            ("model_CAM18VT2_9", self.model_CAM18VT2_9),
            ("model_CAM26VT1_0", self.model_CAM26VT1_0),
            ("model_CAM19_0", self.model_CAM19_0),

            ("model_CAM12_0_PM", self.model_CAM12_0_PM),
            ("model_CAM12_1_PM", self.model_CAM12_1_PM),
            ("model_CAM13_1_PM", self.model_CAM13_1_PM),
            ("model_CAM13_2_PM", self.model_CAM13_2_PM),
            ("model_CAM14_0_PM", self.model_CAM14_0_PM),
            ("model_CAM14_1_PM", self.model_CAM14_1_PM),
            ("model_CAM15_0_PM", self.model_CAM15_0_PM),
            ("model_CAM15_1_PM", self.model_CAM15_1_PM),
            ("model_CAM16_0_PM", self.model_CAM16_0_PM),
            ("model_CAM16_1_PM", self.model_CAM16_1_PM),
            ("model_CAM17_2_PM", self.model_CAM17_2_PM),
            ("model_CAM17_3_PM", self.model_CAM17_3_PM),
            ("model_CAM18_5_PM", self.model_CAM18_5_PM),
            ("model_CAM18_6_PM", self.model_CAM18_6_PM),
            ("model_CAM19_0_PM", self.model_CAM19_0_PM),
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
            "model_CAM17vt1_D19_patchcore": r'save_mode_pathcore/cam17_vt1_d19.pth',
            "model_CAM12vt1_D9_patchcore": r'save_mode_pathcore/cam12_vt1_d9.pth',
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
                'toado_CAM12_VT1': r"point_config/cam12vt1.txt",
                'toado_CAM13_VT1': r"point_config/cam13vt1.txt",
                'toado_CAM14_VT1': r"point_config/cam14vt1.txt",
                'toado_CAM15_VT1': r"point_config/cam15vt1.txt",
                'toado_CAM16_VT1': r"point_config/cam16vt1.txt",
                'toado_CAM17_VT1': r"point_config/cam17vt1.txt",
                'toado_CAM18_VT1': r"point_config/cam18vt1.txt",
                'toado_CAM14_VT2': r"point_config/cam14vt2.txt",
                'toado_CAM15_VT2': r"point_config/cam15vt2.txt",
                'toado_CAM17_VT2': r"point_config/cam17vt2.txt",
                'toado_CAM18_VT2': r"point_config/cam18vt2.txt",
                'toado_CAM19_VT2': r"point_config/cam19vt2.txt",
                'toado_CAM26_VT1': r"point_config/cam26vt1.txt",

                'toado_CAM12_VT1_PM': r"point_config_PM/cam12vt1.txt",
                'toado_CAM13_VT1_PM': r"point_config_PM/cam13vt1.txt",
                'toado_CAM14_VT1_PM': r"point_config_PM/cam14vt1.txt",
                'toado_CAM15_VT1_PM': r"point_config_PM/cam15vt1.txt",
                'toado_CAM16_VT1_PM': r"point_config_PM/cam16vt1.txt",
                'toado_CAM17_VT1_PM': r"point_config_PM/cam17vt1.txt",
                'toado_CAM18_VT2_PM': r"point_config_PM/cam18vt2.txt",
                'toado_CAM19_VT2_PM': r"point_config_PM/cam19vt2.txt", }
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
            'model_CAM12_0': r'model/cam12_0_openvino_model',
            'model_CAM12_1': r'model/cam12_1_openvino_model',
            'model_CAM12VT1_2': r'model/cam12vt1_2_openvino_model',

            'model_CAM13_0': r'model/cam13_0_openvino_model',
            'model_CAM13_1': r'model/cam13_1_openvino_model',
            'model_CAM13_2': r'model/cam13_2_openvino_model',
            'model_CAM14_0': r'model/cam14_0_openvino_model',
            'model_CAM14_1': r'model/cam14_1_openvino_model',
            'model_CAM14VT2_2': r'model/cam14vt2_2_openvino_model',

            'model_CAM15_0': r'model/cam15_0_openvino_model',
            'model_CAM15_1': r'model/cam15_1_openvino_model',
            'model_CAM15_2': r'model/cam15_2_openvino_model',
            'model_CAM15_3': r'model/cam15_3_openvino_model',
            'model_CAM15VT2_4': r'model/cam15vt2_4_openvino_model',

            'model_CAM16_0': r'model/cam16_0_openvino_model',
            'model_CAM16_1': r'model/cam16_1_openvino_model',
            'model_CAM16_2': r'model/cam16_2_openvino_model',
            'model_CAM16vt1_3': r'model/cam16vt1_3_openvino_model',
            'model_CAM16vt1_4': r'model/cam16vt1_4_openvino_model',

            'model_CAM17_0': r'model/cam17_0_openvino_model',
            'model_CAM17_1': r'model/cam17_1_openvino_model',
            'model_CAM17_2': r'model/cam17_2_openvino_model',
            'model_CAM17_3': r'model/cam17_3_openvino_model',
            'model_CAM17_4': r'model/cam17_4_openvino_model',
            'model_CAM17_5': r'model/cam17_5_openvino_model',
            'model_CAM17_6': r'model/cam17_6_openvino_model',
            'model_CAM17vt1_7': r'model/cam17vt1_7_openvino_model',
            'model_CAM17vt1_8': r'model/cam17vt1_8_openvino_model',

            'model_CAM18_0': r'model/cam18_0_openvino_model',
            'model_CAM18_1': r'model/cam18_1_openvino_model',
            'model_CAM18_2': r'model/cam18_2_openvino_model',
            'model_CAM18_3': r'model/cam18_3_openvino_model',
            'model_CAM18_4': r'model/cam18_4_openvino_model',
            'model_CAM18_5': r'model/cam18_5_openvino_model',
            'model_CAM18_6': r'model/cam18_6_openvino_model',
            'model_CAM18VT1_7': r'model/cam18vt1_7_openvino_model',
            'model_CAM18VT2_8': r'model/cam18vt2_8_openvino_model',
            'model_CAM18VT2_9': r'model/cam18vt2_9_openvino_model',

            'model_CAM19_0': r'model/cam19_0_openvino_model',

            'model_CAM26VT1_0': r'model/cam26vt1_0_openvino_model',

            "model_CAM12_0_PM": r'model_PM/openvino/cam12_0_openvino_model',
            "model_CAM12_1_PM": r"model_PM/openvino/cam12_1_openvino_model",
            "model_CAM13_1_PM": r"model_PM/openvino/cam13_1_openvino_model",
            "model_CAM13_2_PM": r"model_PM/openvino/cam13_2_openvino_model",
            "model_CAM14_0_PM": r"model_PM/openvino/cam14_0_openvino_model",
            "model_CAM14_1_PM": r"model_PM/openvino/cam14_1_openvino_model",
            "model_CAM15_0_PM": r"model_PM/openvino/cam15_0_openvino_model",
            "model_CAM15_1_PM": r"model_PM/openvino/cam15_1_openvino_model",
            "model_CAM16_0_PM": r"model_PM/openvino/cam16_0_openvino_model",
            "model_CAM16_1_PM": r"model_PM/openvino/cam16_1_openvino_model",
            "model_CAM17_2_PM": r"model_PM/openvino/cam17_2_openvino_model",
            "model_CAM17_3_PM": r"model_PM/openvino/cam17_3_openvino_model",
            "model_CAM18_5_PM": r"model_PM/openvino/cam18_5_openvino_model",
            "model_CAM18_6_PM": r"model_PM/openvino/cam18_6_openvino_model",
            "model_CAM19_0_PM": r"model_PM/openvino/cam19_0_openvino_model",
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

    def load_checkpoints(self):
        folder_path = "point_config"
        for file_name in os.listdir(folder_path):
            if file_name.endswith(".txt"):
                with open(os.path.join(folder_path, file_name), "r", encoding="utf-8") as f:
                    content = f.read()
                    self.total_points += len(re.findall(r"\{.*?\}", content))

    def thuchien(self, event=None):
        try:
            # Snapshot cycle cho toàn bộ ảnh/kết quả của lượt này.
            self.processing_cycle_id = self.current_cycle_id
            self.start = True
            self.start_time = time.time()
            self.widget_result_check.label_image_1.configure(text="Starting check", image='')
            self.widget_result_check.label2.configure(text="NONE", bg='yellow')
            self.widget_station_infor.label_5.configure(text=self.databacode, fg='blue')
            self.widget_result_check.listNGbox.delete(0, tk.END)
            self.list_ng.clear()
            self.so_cam_da_chup = 0
            self.chup_vi_tri = 0
            self.step_cam = 0
            with self.vt2_dispatch_lock:
                self.vt2_dispatched = False
            self.xl = 0
            self.ng = 0
            self.lanxl = 0
            self.dem = 0
            self.kq_ng = 0
            self.pointcheck = 0
            self.current_cam_idx = 0
            self.ng_cams.clear()
            self.stop = True
            self.gui_kqdocbarcode = False
            with self.allow_put_lock:
                self.allow_put = True
            self.queue_put_count_vt1 = 0
            self.queue_put_count_vt2 = 0
            self.lable_ng.clear()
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

            modelCAM12_VT1 = (self.model_CAM12_0, self.model_CAM12_1, self.model_CAM12VT1_2,
                              self.model_CAM12vt1_D9_patchcore)
            modelCAM13_VT1 = (self.model_CAM13_0, self.model_CAM13_1, self.model_CAM13_2)
            modelCAM14_VT1 = (self.model_CAM14_0, self.model_CAM14_1)
            modelCAM15_VT1 = (self.model_CAM15_0, self.model_CAM15_1, self.model_CAM15_2)
            modelCAM16_VT1 = (self.model_CAM16_0, self.model_CAM16_1, self.model_CAM16_2, self.model_CAM16vt1_3,
                              self.model_CAM16vt1_4)
            modelCAM17_VT1 = (self.model_CAM17_0, self.model_CAM17_1, self.model_CAM17_2,
                              self.model_CAM17_3, self.model_CAM17vt1_7, self.model_CAM17vt1_8)
            modelCAM18_VT1 = (self.model_CAM18_0, self.model_CAM18_1, self.model_CAM18VT1_7)

            modelCAM26_VT1 = (self.model_CAM26VT1_0, )

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 12, self.cap12, 1, self.toado_CAM12_VT1, self.anh_goc_cam12_vt1,
                self.ORB_ROI_cam12vt1, *modelCAM12_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 13, self.cap13, 1, self.toado_CAM13_VT1, self.anh_goc_cam13_vt1,
                self.ORB_ROI_cam13vt1, *modelCAM13_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 14, self.cap14, 1, self.toado_CAM14_VT1, self.anh_goc_cam14_vt1,
                self.ORB_ROI_cam14vt1, *modelCAM14_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 15, self.cap15, 1, self.toado_CAM15_VT1, self.anh_goc_cam15_vt1,
                self.ORB_ROI_cam15vt1, *modelCAM15_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 16, self.cap16, 1, self.toado_CAM16_VT1, self.anh_goc_cam16_vt1,
                self.ORB_ROI_cam16vt1, *modelCAM16_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 17, self.cap17, 1, self.toado_CAM17_VT1, self.anh_goc_cam17_vt1,
                self.ORB_ROI_cam17vt1, *modelCAM17_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 18, self.cap18, 1, self.toado_CAM18_VT1, self.anh_goc_cam18_vt1,
                self.ORB_ROI_cam18vt1, *modelCAM18_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 26, self.cap26, 1, self.toado_CAM26_VT1, self.anh_goc_cam26_vt1,
                self.ORB_ROI_cam26vt1, *modelCAM26_VT1
            ))

            # đợi capture xong
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                print(f"✅ VT1 cam done {done}/7")

            # ---- CHỜ ĐỦ 3 ẢNH ĐƯỢC PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt1 >= 7:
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

    def process_camera_1_pm(self):
        try:
            print("\n===== PROCESS CAMERA 1 PM =====")
            self.queue_put_count_vt1 = 0
            with self.futures_lock:
                self.process_futures.clear()

            if len(self.list_ng) > 0:
                self.list_ng.clear()

            modelCAM12_VT1_PM = (self.model_CAM12_0_PM, self.model_CAM12_1_PM,)
            modelCAM13_VT1_PM = (self.model_CAM13_1_PM, self.model_CAM13_2_PM,)
            modelCAM14_VT1_PM = (self.model_CAM14_0_PM, self.model_CAM14_1_PM)
            modelCAM15_VT1_PM = (self.model_CAM15_0_PM, self.model_CAM15_1_PM,)
            modelCAM16_VT1_PM = (self.model_CAM16_0_PM, self.model_CAM16_1_PM)
            modelCAM17_VT1_PM = (self.model_CAM17_2_PM, self.model_CAM17_3_PM,)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 12, self.cap12, 1, self.toado_CAM12_VT1_PM,
                self.anh_goc_cam12vt1pm, self.ORB_ROI_LARGE_CAM12_VT1_PM, *modelCAM12_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 13, self.cap13, 1, self.toado_CAM13_VT1_PM,
                self.anh_goc_cam13vt1pm, self.ORB_ROI_LARGE_CAM13_VT1_PM, *modelCAM13_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 14, self.cap14, 1, self.toado_CAM14_VT1_PM,
                self.anh_goc_cam14vt1pm, self.ORB_ROI_LARGE_CAM14_VT1_PM, *modelCAM14_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 15, self.cap15, 1, self.toado_CAM15_VT1_PM,
                self.anh_goc_cam15vt1pm, self.ORB_ROI_LARGE_CAM15_VT1_PM, *modelCAM15_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 16, self.cap16, 1, self.toado_CAM16_VT1_PM,
                self.anh_goc_cam16vt1pm, self.ORB_ROI_LARGE_CAM16_VT1_PM, *modelCAM16_VT1_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 17, self.cap17, 1, self.toado_CAM17_VT1_PM,
                self.anh_goc_cam17vt1pm, self.ORB_ROI_LARGE_CAM17_VT1_PM, *modelCAM17_VT1_PM
            ))

            # đợi capture xong
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                print(f"✅ VT1 cam done {done}/7")

            # ---- CHỜ ĐỦ 3 ẢNH ĐƯỢC PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt1 >= 6:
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

            modelCAM14_VT2 = (self.model_CAM14_1, self.model_CAM14VT2_2)
            modelCAM15_VT2 = (self.model_CAM15_3, self.model_CAM15VT2_4)
            modelCAM17_VT2 = (self.model_CAM17_4, self.model_CAM17_5, self.model_CAM17_6)
            modelCAM18_VT2 = (self.model_CAM18_2, self.model_CAM18_3, self.model_CAM18_4, self.model_CAM18_5,
                              self.model_CAM18_6, self.model_CAM18VT2_8, self.model_CAM18VT2_9)
            modelCAM19_VT2 = (self.model_CAM19_0,)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 14, self.cap14, 2, self.toado_CAM14_VT2, self.anh_goc_cam14_vt2,
                self.ORB_ROI_cam14vt2, *modelCAM14_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 15, self.cap15, 2, self.toado_CAM15_VT2, self.anh_goc_cam15_vt2,
                self.ORB_ROI_cam15vt2, *modelCAM15_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 17, self.cap17, 2, self.toado_CAM17_VT2, self.anh_goc_cam17_vt2,
                self.ORB_ROI_cam17vt2, *modelCAM17_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 18, self.cap18, 2, self.toado_CAM18_VT2, self.anh_goc_cam18_vt2,
                self.ORB_ROI_cam18vt2, *modelCAM18_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 19, self.cap19, 2, self.toado_CAM19_VT2, self.anh_goc_cam19_vt2,
                self.ORB_ROI_cam19vt2, *modelCAM19_VT2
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

            # self.guithVT2 = True
            # self._start_serial_worker(self.guibangduocVT2, "VT2_READY")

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

    def process_camera_2_pm(self):
        try:
            print("\n===== PROCESS CAMERA 2 PM =====")

            self.queue_put_count_vt2 = 0

            modelCAM18_VT2_PM = (self.model_CAM18_5_PM, self.model_CAM18_6_PM,)
            modelCAM19_VT2_PM = (self.model_CAM19_0_PM,)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 18, self.cap18, 2, self.toado_CAM18_VT2_PM,
                self.anh_goc_cam18vt2pm, self.ORB_ROI_LARGE_CAM18_VT2_PM, *modelCAM18_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 19, self.cap19, 2, self.toado_CAM19_VT2_PM,
                self.anh_goc_cam19vt2pm, self.ORB_ROI_LARGE_CAM19_VT2_PM, *modelCAM19_VT2_PM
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
                    if self.queue_put_count_vt2 >= 2:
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

            # self.guithVT2 = True
            # self._start_serial_worker(self.guibangduocVT2, "VT2_READY")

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

    def _track_image_future(self, future):
        with self.image_send_lock:
            self.image_send_futures.append(future)

    def _wait_image_sends(self):
        """Đợi RAW/PROC của chu kỳ gửi xong trước khi phát CYCLE_DONE."""
        with self.image_send_lock:
            futures = list(self.image_send_futures)
            self.image_send_futures.clear()
        for future in futures:
            try:
                ok = future.result()
                if ok is False:
                    self.log_event("ERROR", "IMAGE_SEND_FAILED", "image_transfer.send_image tra ve False")
            except Exception as exc:
                self.log_event("ERROR", "IMAGE_SEND_FAILED", f"Gui anh tu PC2 ve PC1 that bai: {exc}")
                print(traceback.format_exc())

    def finish_one_cycle(self):
        print("finish_one_cycle - PC2")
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

        local_has_ng = len(self.list_ng) > 0
        cycle_id = self.processing_cycle_id

        # CYCLE_DONE chỉ được gửi sau khi mọi RAW/PROC đã gửi xong.
        self._wait_image_sends()
        try:
            cycle_done_ok = image_transfer.send_cycle_done(
                self.PC1_IP, self.PC_ID, cycle_id=cycle_id, has_ng=local_has_ng
            )
            if cycle_done_ok is False:
                self.log_event("ERROR", "CYCLE_DONE_SEND_FAILED", "image_transfer.send_cycle_done tra ve False")
        except Exception as exc:
            self.log_event("ERROR", "CYCLE_DONE_SEND_FAILED", f"PC2 gui CYCLE_DONE ve PC1 that bai: {exc}")

        self.step_cam = 0
        self.stop = False
        self.databacode = False
        self.mocam = True
        self.gui_kq = True

        if local_has_ng:
            self._start_serial_worker(self.guikqng, "RESULT_NG")
            result = "NG"
            self.qty_ng += 1
        else:
            self._start_serial_worker(self.guikqok, "RESULT_OK")
            result = "OK"
            self.qty_ok += 1

        with self.ng_frames_lock:
            frames_snapshot = dict(self.ng_frames)

        if local_has_ng:
            grid_img = self.build_ng_grid(frames_snapshot)
            if grid_img is not None:
                self.ui_queue.put({"type": "ng_grid", "frame": grid_img})

        self.qty_all += 1
        self.ui_queue.put({"type": "counter", "ok": self.qty_ok, "ng": self.qty_ng, "all": self.qty_all})
        self.ghifile(self.qty_ok, self.qty_ng, self.qty_all)
        self.ui_queue.put({"type": "final_result", "result": result})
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
        # MARKET FILTER: point_config vẫn giữ toàn bộ POINT; market quyết định POINT nào active.
        if not self.is_point_enabled_for_market(cam, vitri, point):
            return None, None

        current_model = None
        model_type = None
        if self.PM:
            if vitri == 1:
                print('vttttttttttttttttttttttttttt1')
                try:
                    if cam == 12:
                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [7]:
                            current_model = models[1]
                            model_type = "yolo"

                    if cam == 13:
                        if point["POINT"] in [1]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [2]:
                            current_model = models[1]
                            model_type = "yolo"

                    if cam == 14:
                        if point["POINT"] in [2]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [0]:
                            current_model = models[1]
                            model_type = "yolo"

                    if cam == 15:
                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [1]:
                            current_model = models[1]
                            model_type = "yolo"

                    if cam == 16:
                        if point["POINT"] in [30]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [0]:
                            current_model = models[1]
                            model_type = "yolo"

                    if cam == 17:
                        if point["POINT"] in [6]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [21]:
                            current_model = models[1]
                            model_type = "yolo"
                except:
                    print(traceback.format_exc())

            if vitri == 2:
                try:
                    if cam == 18:
                        if point["POINT"] in [7]:
                            current_model = models[0]
                            model_type = "yolo"
                        if point["POINT"] in [25]:
                            current_model = models[1]
                            model_type = "yolo"
                    if cam == 19:
                        current_model = models[0]
                        model_type = "yolo"
                except:
                    print(traceback.format_exc())
        if not self.PM:
            if vitri == 1:
                print('vttttttttttttttttttttttttttt1')
                try:
                    if cam == 12:
                        # print('cam12')
                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [1, 7]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [2, 5, 6, 13, 14]:
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [9]:
                            current_model = models[3]
                            model_type = 'patchcore'
                            
                    if cam == 13:
                        # print('cam13')
                        if point["POINT"] in [0, 4, 6, 7]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [1, 3, 8, 9]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [2, 5, 15, 16]:
                            current_model = models[2]
                            model_type = 'yolo'
                    if cam == 14:
                        # print('cam14')
                        if point["POINT"] in [1, 2, 3, 5]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [0, 6]:
                            current_model = models[1]
                            model_type = 'yolo'
                    if cam == 15:
                        # print('cam15')
                        if point["POINT"] in [0, 3, 4, 6, 12]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [1, 5, 8, 9, 13]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [2, 10, 11, 7]:
                            current_model = models[2]
                            model_type = 'yolo'
                    if cam == 16:
                        # print('cam16')
                        if point["POINT"] in [28, 30, 32, 33, 34, 35]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [0, 1, 29, 31]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [2, 26, 27]:
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [13, 14, 15, 16]:
                            current_model = models[3]
                            model_type = 'yolo'

                        if point["POINT"] in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
                            current_model = models[4]
                            model_type = 'yolo'
                    if cam == 17:
                        # print('cam17')
                        if point["POINT"] in [1, 20, 19]:#, 13, 14
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [0, 5]:#
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [3, 4, 12, 6, 9]:
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [18, 10, 21]:
                            current_model = models[3]
                            model_type = 'yolo'

                        if point["POINT"] in [7]:
                            current_model = models[4]
                            model_type = 'yolo'

                        if point["POINT"] in [2, 13, 14]:
                            current_model = models[5]
                            model_type = 'yolo'
                    if cam == 18:
                        # print('cam18')
                        if point["POINT"] in [1, 4, 6, 9, 11]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [0, 2, 5, 7, 8, 12]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [15]:
                            current_model = models[2]
                            model_type = 'yolo'

                    if cam == 26:
                        print('cam26')
                        if point["POINT"] in [1]:
                            current_model = models[0]
                            model_type = 'yolo'

                except:
                    print(traceback.format_exc())

            if vitri == 2:
                try:
                    if cam == 14:
                        # print('cam14_vt2')
                        if point["POINT"] in [0]:
                            current_model = models[0]
                            model_type = 'yolo'
                        if point["POINT"] in [1, 2, 3, 4]:
                            current_model = models[1]
                            model_type = 'yolo'

                    if cam == 15:
                        # print('cam15_vt2')
                        if point["POINT"] in [0, 1, 4, 5, 2]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [6]:
                            current_model = models[1]
                            model_type = 'yolo'

                    if cam == 17:
                        # print('cam17_vt2')
                        if point["POINT"] in [0, 3, 4, 5, 7]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [6, 9, 10]:#2
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [8]:
                            current_model = models[2]
                            model_type = 'yolo'
                    if cam == 18:
                        # print('cam18_vt2')
                        if point["POINT"] in [19, 21, 23, 1, 11, 15, 24]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [4, 5, 6, 17, 2]:#12
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [18, 22, 9]:#13
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [7, 20, 10, 26]:#14
                            current_model = models[3]
                            model_type = 'yolo'

                        if point["POINT"] in [0, 3, 8, 16, 25]:
                            current_model = models[4]
                            model_type = 'yolo'

                        if point["POINT"] in [30, 31, 32, 33]:
                            current_model = models[5]
                            model_type = 'yolo'

                        if point["POINT"] in [34, 35]:
                            current_model = models[6]
                            model_type = 'yolo'

                    if cam == 19:
                        if point["POINT"] in [1, 4, 5, 8]:
                            # print('cam19_vt2')
                            current_model = models[0]
                            model_type = 'yolo'

                except:
                    print(traceback.format_exc())

        return current_model, model_type

    def load_checkpoints(self):
        folder_path = "point_config"

        for file_name in os.listdir(folder_path):
            if file_name.endswith(".txt"):
                with open(os.path.join(folder_path, file_name), "r", encoding="utf-8") as f:
                    content = f.read()
                    self.total_points += len(re.findall(r"\{.*?\}", content))

    def process_single_point(self, frame, cam, vitri, point, zones, models):
        try:
            if not self.is_point_enabled_for_market(cam, vitri, point):
                return None

            with self.camera_counter_lock:
                self.pointcheck += 1

            # ==== UI progress ====
            self.ui_queue.put({
                "type": "progress",
                "current": self.pointcheck,
                "total": self.total_points
            })

            # ---- TÂM ROI REF ----
            cx = point["X"] + point["SIZE"] / 2
            cy = point["Y"] + point["SIZE"] / 2

            dx, dy = 0.0, 0.0

            # ---- TÌM ORB ZONE ----
            for z in zones:
                zx, zy, zw, zh = z["xywh"]
                if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                    dx, dy = z["dxdy"]
                    break

            # ---- APPLY DỊCH ----
            new_x = int(point["X"] + dx)
            new_y = int(point["Y"] + dy)

            h, w = frame.shape[:2]
            new_x = max(0, min(new_x, w - point["SIZE"]))
            new_y = max(0, min(new_y, h - point["SIZE"]))

            newbox = (new_x, new_y, point["SIZE"])

            crop_image = frame[
                         new_y:new_y + point["SIZE"],
                         new_x:new_x + point["SIZE"]
                         ].copy()

            crop_image_224 = cv2.resize(crop_image, (224, 224))

            if crop_image.size == 0:
                return None
            self.executor_save.submit(self.save_crop_all, cam, crop_image_224, vitri, point['POINT'])
            current_model, model_type = self.select_model(cam, vitri, point, models)
            if current_model is None:
                print("KHONG CO MODEL CHO CAM-POINT", cam, point["POINT"])
                return None

            # ====================================
            # ============ YOLO ==================
            # ====================================
            if model_type == "yolo":
                results = current_model.predict(crop_image, imgsz=224)
                probs = results[0].probs.data.cpu().numpy()
                _class = int(np.argmax(probs))
                _prob = round(float(probs[_class]), 4)
                _name = results[0].names[_class]
                print(f'cam{cam}_D{point["POINT"]}_acc={_prob}  {_name}')
                return point, crop_image_224, _name, _prob, vitri, newbox, model_type

            # ====================================
            # ========== PATCHCORE ===============
            # ====================================
            elif model_type == "patchcore":
                print('MODE PATCHCORE')

                if current_model.memory_bank is None:
                    print("PatchCore chưa load!")
                    return None

                img_cvt = cv2.cvtColor(crop_image_224, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_cvt)

                img_tensor = self.transform(img_pil).unsqueeze(0).to(self.DEVICE)

                score, anomaly_map = current_model.predict(img_tensor)

                print(f'[PATCHCORE] cam{cam}_P{point["POINT"]} score={score}')

                if score > point['THRESHOLD']:
                    _name = "NG"
                    _prob = score

                else:
                    _name = "OK"
                    _prob = 1 - score

                return point, crop_image_224, _name, _prob, vitri, newbox, model_type

        except Exception as e:
            print(f"Point {point['POINT']} error: {e}")
            return None

    def process_image(self, frame, cam, vitri, toado, anhgoc, roi_large, cycle_id, *models):
        print(f'Processing image from camera {cam}.')
        processed_frame = frame.copy()
        gray_ref = cv2.cvtColor(anhgoc, cv2.COLOR_BGR2GRAY)
        gray_new = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        zones = self.compute_orb_dxdy(gray_ref, gray_new, roi_large)
        self.draw_orb_zones(processed_frame, zones, cam)

        futures = []
        for point in toado:
            if not self.is_point_enabled_for_market(cam, vitri, point):
                continue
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
                try:
                    level = int(point.get("LEVEL", 0) or 0)
                except (TypeError, ValueError):
                    level = 0
                point_no = int(point.get("POINT", 0))
                name = str(point.get("NAME") or f"D{point_no}")
                tag = str(point.get("TAG") or name)
                x, y, size = newbox
                ng_details.append({
                    "point": point_no,
                    "name": name,
                    "tag": tag,
                    "level": level,
                    "x": int(x),
                    "y": int(y),
                    "size": int(size),
                })

        cv2.putText(processed_frame, f'CAM {cam} VT{vitri}', (950, 100),
                    cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), 2)

        if self.PM or cam_has_ng:
            with self.ng_frames_lock:
                self.ng_frames[f"CAM{cam}_VT{vitri}"] = processed_frame.copy()

        if cam_has_ng:
            self.ng_cam_keys_pm.add(f"CAM{cam}_VT{vitri}")
            print(f'cam {cam} VT{vitri} NGGGGGGGGG')

        # Chỉ gửi ảnh full-size. Metadata NG không có barcode/crop/confidence.
        image_future = self.executor_save.submit(
            image_transfer.send_image, self.PC1_IP, cam, vitri,
            self.PC_ID, "proc", cam_has_ng, processed_frame.copy(),
            cycle_id=cycle_id, ng_points=ng_details, wait_ack=True
        )
        self._track_image_future(image_future)

        resized = cv2.resize(processed_frame, (1050, 500), interpolation=cv2.INTER_AREA)
        self.ui_queue.put({"type": "image", "frame": resized})

    def build_ng_grid(self, ng_frames_dict):
        """
        Ghép tất cả processed_frame của camera NG thành 1 ảnh.
        - 1 camera NG  → hiển thị full kích thước label (1000x528), không chia ô
        - 2+ camera NG → grid 2 cột, mỗi ô có viền đỏ + label tên camera
        Kết quả luôn trả về ảnh BGR kích thước (1000x528) khớp label_image_1.
        """
        OUTPUT_W, OUTPUT_H = 1000, 528  # kích thước label_image_1

        if not ng_frames_dict:
            return None

        items = sorted(ng_frames_dict.items())
        n = len(items)

        def _draw_label(img, text):
            """Vẽ label tên camera góc trên trái với nền đen bán trong."""
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(img, (4, 4), (tw + 16, th + 16), (0, 0, 0), -1)
            cv2.putText(img, text, (8, th + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

        # ── TRƯỜNG HỢP 1 CAM NG: hiển thị full, không chia ô ──────────────────
        if n == 1:
            cam_label, frame = items[0]
            full = cv2.resize(frame, (OUTPUT_W, OUTPUT_H), interpolation=cv2.INTER_AREA)
            # Viền đỏ mỏng quanh toàn ảnh
            cv2.rectangle(full, (0, 0), (OUTPUT_W - 1, OUTPUT_H - 1), (0, 0, 255), 4)
            _draw_label(full, cam_label)
            return full

        # ── TRƯỜNG HỢP 2+ CAM NG: grid 2 cột ─────────────────────────────────
        COLS = 2
        rows = (n + COLS - 1) // COLS
        CELL_W = OUTPUT_W // COLS  # 500
        CELL_H = OUTPUT_H // rows  # tự co theo số hàng

        grid = np.zeros((rows * CELL_H, COLS * CELL_W, 3), dtype=np.uint8)

        for idx, (cam_label, frame) in enumerate(items):
            row_idx = idx // COLS
            col_idx = idx % COLS
            x0 = col_idx * CELL_W
            y0 = row_idx * CELL_H

            cell = cv2.resize(frame, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)
            cv2.rectangle(cell, (0, 0), (CELL_W - 1, CELL_H - 1), (0, 0, 255), 3)
            _draw_label(cell, cam_label)
            grid[y0:y0 + CELL_H, x0:x0 + CELL_W] = cell

        # Resize về đúng OUTPUT để khớp label (phòng trường hợp lẻ pixel)
        final = cv2.resize(grid, (OUTPUT_W, OUTPUT_H), interpolation=cv2.INTER_AREA)
        return final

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
                elif data["type"] == "market_changed":
                    self._update_market_ui()
                elif data["type"] == "image":
                    self.update_image(data["frame"])
                elif data["type"] == "counter":
                    if "ok" in data: self.widget_station_infor.label_11.config(text=data["ok"])
                    if "ng" in data: self.widget_station_infor.label_12.config(text=data["ng"])
                    if "all" in data: self.widget_station_infor.label_13.config(text=data["all"])
                elif data["type"] == "ng_point":
                    self.widget_result_check.listNGbox.insert(tk.END, data["text"])
                elif data["type"] == "button_ng":
                    # ✅ FIX: đổi màu button từ main thread (thread-safe với Tkinter)
                    widget = getattr(self.widget_buttom, data["attr"], None)
                    if widget:
                        self.widget_buttom.set_cam_button_color(widget, 'violet', 'red')
                elif data["type"] == "final_result":
                    result = data["result"]
                    self.widget_result_check.label2.configure(
                        text=result, bg='red' if result == 'NG' else 'green'
                    )
                elif data["type"] == "ng_grid":
                    grid_frame = data["frame"]
                    image = cv2.cvtColor(grid_frame, cv2.COLOR_BGR2RGB)
                    im_pil = Image.fromarray(image)
                    imgtk = ImageTk.PhotoImage(image=im_pil)
                    self.widget_result_check.label_image_1.imgtk = imgtk
                    self.widget_result_check.label_image_1.configure(image=imgtk, text='')
                    # ✅ Lưu lại grid NG để nút XEM ẢNH NG / XEM LẠI có thể khôi phục
                    self.last_ng_imgtk = imgtk
                    self.last_display_imgtk = imgtk
                    self.last_display_mode = "ng_grid"
                elif data["type"] == "master_connection_lost":
                    messagebox.showerror(
                        "MAT KET NOI PC1",
                        f"{self.PC_ID} khong nhan phan hoi heartbeat tu PC1.\nHay kiem tra PC1, cap mang va TCP port {self.master_log_port}."
                    )
                elif data["type"] == "START CHECK":
                    self.widget_result_check.label_image_1.configure(text="START CHECK", image='')
                    self.widget_result_check.label2.configure(text="NONE", bg='blue')
                    self.doimau()
                    self.widget_station_infor.label_5.config(text=data.get("barcode", ""))
                    self.widget_result_check.listNGbox.delete(0, tk.END)
                elif data["type"] == "barcodeng":
                    self.widget_result_check.label_image_1.configure(text="DOC BARCODE NG", image='')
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
            if self.PM:
                if vitri == 1:
                    if (cam == 12 and point['POINT'] == 0) or \
                            (cam == 13 and point['POINT'] == 1) or \
                            (cam == 14 and point['POINT'] == 2) or \
                            (cam == 15 and point['POINT'] == 0) or \
                            (cam == 16 and point['POINT'] == 30) or \
                            (cam == 17 and point['POINT'] == 21):
                        color = (255, 0, 255)  # Cyan - PM đặc biệt
                    else:
                        color = (0, 255, 0)

                elif vitri == 2:
                    if (cam == 18 and point['POINT'] == 7) or \
                            (cam == 19 and point['POINT'] == 4):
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
            self.ui_queue.put({"type": "ng_point", "text": f"{tag} - CAM{cam} VT{vitri} (D{point_no})"})
            cv2.rectangle(frame, (x_new, y_new), (x_new + size_new, y_new + size_new), color, 5)
            cv2.putText(frame, f"D_{point['POINT']}", (x_new, y_new - 10), cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
            return True  # ✅ NG

    def save_picture(self, cam, frame, vitri):
        try:
            if frame is None or frame.size == 0:
                return
            base_path = self.SAVE_ALL_DIR
            now = datetime.now()
            current_time = now.time()
            if dt_time(7, 0) <= current_time <= dt_time(19, 45):
                self.shift = "ca_ngay"
            elif current_time >= dt_time(20, 0) or current_time <= dt_time(6, 30):
                self.shift = "ca_dem"
            else:
                self.shift = "ngoai_ca"
            if self.shift == "ca_dem" and current_time <= dt_time(6, 30):
                self.save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                self.save_date = now.strftime("%Y-%m-%d")
            save_path = os.path.join(base_path, self.save_date, self.shift, f"cam{cam}", f"vitri{vitri}")
            os.makedirs(save_path, exist_ok=True)
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            filename = f"{self.databacode}_{timestamp}.jpg"
            cv2.imwrite(os.path.join(save_path, filename), frame)
        except Exception as e:
            print(f"Lỗi lưu ảnh camera {cam}: {e}")

    def save_picture_ng(self, cam, frame, vitri):
        try:
            if frame is None or frame.size == 0:
                return
            base_path = self.SAVE_NG_DIR
            now = datetime.now()
            current_time = now.time()
            if dt_time(7, 0) <= current_time <= dt_time(19, 45):
                self.shift = "ca_ngay"
            elif current_time >= dt_time(20, 0) or current_time <= dt_time(6, 30):
                self.shift = "ca_dem"
            else:
                self.shift = "ngoai_ca"
            if self.shift == "ca_dem" and current_time <= dt_time(6, 30):
                self.save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                self.save_date = now.strftime("%Y-%m-%d")
            save_path = os.path.join(base_path, self.save_date, self.shift, f"cam{cam}", f"vitri{vitri}")
            os.makedirs(save_path, exist_ok=True)
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            cv2.imwrite(os.path.join(save_path, f"{self.databacode}_{timestamp}.jpg"), frame)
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
        if i >= len(self.list_ng):
            print(f"Index {i} vượt phạm vi list_ng ({len(self.list_ng)})")
            return
        cv2.destroyAllWindows()
        crop_image = self.list_ng[i]
        image = cv2.resize(crop_image, (224, 224), interpolation=cv2.INTER_LINEAR)
        selected_lang = listbox.get(i)
        cv2.imshow(selected_lang, image)
        cv2.waitKey(1)

    def bat_dau(self):
        print('bat dau nhe')
        try:
            self.thuchien()
        except:
            print(traceback.format_exc())

    def kiemtra_VT1(self):
        try:
            if self.step_cam == 0:
                print(' kiemtra_VT1')
                self.process_camera_1()
            else:
                print(' chua chup xong VT1')
        except Exception:
            print(traceback.format_exc())

    def kiemtra_VT2(self):
        try:
            if self.step_cam == 1:
                print(' kiemtra_VT2')
                self.process_camera_2()
            else:
                print(' chua chup xong VT1 2 ')
        except Exception:
            print(traceback.format_exc())

    def guibangduocVT1(self):
        print('guibangduocVT1')
        started = time.monotonic()
        timeout_logged = False
        while self.guithVT1:
            self._serial_write_safe(b'\x31', context="VT1_READY")
            if not timeout_logged and time.monotonic() - started >= 5.0:
                timeout_logged = True
                self.log_event(
                    "ERROR", "SERIAL_VT1_ACK_TIMEOUT",
                    "Da gui VT1_READY nhung khong nhan ACK 0x01 sau 5 giay"
                )
            time.sleep(0.5)

    def guibangduocVT2(self):
        print('guibangduocVT2')
        while self.guithVT2:
            self._serial_write_safe(b'\x33')
            print('send 0x333')
            time.sleep(0.5)

    def guikqok(self):
        while self.gui_kq:
            self._serial_write_safe(b'\x36')
            print('send 0x36')
            time.sleep(0.5)

    def guikqng(self):
        while self.gui_kq:
            self._serial_write_safe(b'\x37')
            print('send 0x37')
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
                            self.show_run()

                if self.guithVT1:
                    if data == b'\x01':
                        print('[SERIAL] VT1 ACK received: 0x01')
                        data = 0
                        self.guithVT1 = False

                if data == b'\x02':
                    if self.guithVT1:
                        self.log_event(
                            "WARNING", "VT2_TRIGGER_WITHOUT_VT1_ACK",
                            "Nhan trigger VT2 0x02 trong khi van dang cho ACK VT1 0x01; dung resend VT1"
                        )
                        self.guithVT1 = False
                    print(f'data={data}:băt dau chup VT2')
                    data = 0
                    self._dispatch_vt2_once()
                    self._serial_write_safe(b'\x32', context="VT2_TRIGGER_ACK")

                if self.guithVT2:
                    if data == b'\x03':
                        self.guithVT2 = False
                        print('033333333333333333333333333333333333333333')
                        data = 0
                        self._serial_write_safe(b'\x34')

                if self.gui_kq:
                    if data == b'\x10':
                        data = 0
                        print('0x10000000')
                        self.gui_kq = False

            except:
                print(traceback.format_exc())

    def doimau(self):
        self.widget_buttom._clear_cam_button_highlight()
        self.dem = 0
        cam_vt_list = [(12, 1), (13, 1), (14, 1), (15, 1),
                       (16, 1), (17, 1), (18, 1),
                       (14, 2), (15, 2), (17, 2), (18, 2), (19, 2)]

        for cam, vt in cam_vt_list:
            attr_name = f"CAM{cam}_VT{vt}"
            widget = getattr(self.widget_buttom, attr_name, None)
            if widget:
                self.widget_buttom.set_cam_button_color(widget, 'green', 'yellow')
            else:
                print(f"Không tìm thấy widget: {attr_name}")

    def nhanbarcode(self):
        """Nhận START_CYCLE từ PC1 qua cổng 23456.

        Format mới là JSON chứa barcode + cycle_id. Vẫn hỗ trợ chuỗi barcode
        thuần để có thể test từng máy độc lập trong thời gian chuyển đổi.
        """
        try:
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("0.0.0.0", self.listen_port))
            listener.listen(5)
            print(f"📡 PC2 chờ START_CYCLE tại port {self.listen_port}...")
        except Exception as exc:
            self.log_event("ERROR", "PC1_COMMAND_LISTENER_BIND_FAILED", f"Khong mo duoc TCP {self.listen_port} de nhan lenh PC1: {exc}")
            return

        while True:
            conn, addr = listener.accept()
            try:
                data = conn.recv(4096).decode("utf-8").strip()
                if not data:
                    continue
                print(f"📩 PC2 nhận từ PC1: {data}")

                payload = None
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    pass

                if isinstance(payload, dict) and payload.get("type") == "SET_MARKET":
                    market = self._normalize_market(payload.get("market"))
                    applied = self.apply_market_mode(market, persist=True, reload_reference=True)
                    print(f"[MARKET] PC2 SET_MARKET -> {market}; ket_qua={'OK' if applied else 'FAILED'}")
                    continue

                if isinstance(payload, dict) and payload.get("type") == "START_CYCLE":
                    barcode = str(payload.get("barcode") or "").strip()
                    cycle_id = str(payload.get("cycle_id") or "").strip()
                    cycle_market = self._normalize_market(payload.get("market") or self.market_mode)
                    # Khóa market theo START_CYCLE của PC1 trước khi bắt đầu chụp/xử lý.
                    if not self.apply_market_mode(cycle_market, persist=True, reload_reference=True):
                        self.log_event("ERROR", "MARKET_CYCLE_BLOCKED",
                                       f"Bo START_CYCLE={cycle_id}: khong load du profile market={cycle_market}")
                        continue
                else:
                    barcode = data
                    cycle_id = f"LEGACY-PC2-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

                if not getattr(self, "market_assets_ready", False):
                    self.log_event("ERROR", "MARKET_CYCLE_BLOCKED",
                                   f"Bo START_CYCLE={cycle_id}: tai nguyen market chua san sang")
                    continue
                if not barcode:
                    print(f"⚠ PC2: START_CYCLE thiếu barcode, bỏ qua")
                    continue
                if not cycle_id:
                    print(f"⚠ PC2: START_CYCLE thiếu cycle_id, bỏ qua")
                    continue

                # Neu handshake serial cycle truoc con treo, dung cac sender cu de tranh byte cu/moi chen nhau.
                if self.gui_kq or self.guithVT1 or self.guithVT2:
                    self.log_event(
                        "WARNING", "STALE_SERIAL_HANDSHAKE_RESET",
                        f"START_CYCLE moi den khi handshake cu con active: gui_kq={self.gui_kq}, VT1={self.guithVT1}, VT2={self.guithVT2}"
                    )
                    self.gui_kq = False
                    self.guithVT1 = False
                    self.guithVT2 = False

                self.current_cycle_id = cycle_id
                self.databacode = barcode
                with self.image_send_lock:
                    self.image_send_futures.clear()

                threading.Thread(target=self.doimau, daemon=True).start()
                self.ui_queue.put({"type": "START CHECK", "barcode": barcode})
                self.dem = 0
                self.stop = True
                threading.Thread(target=self.demtime, daemon=True).start()
                self.executor_control.submit(self.bat_dau)
            except Exception as exc:
                self.log_event("ERROR", "PC1_COMMAND_RECEIVE_ERROR", f"PC2 loi nhan/xu ly lenh tu PC1: {exc}")
                print(traceback.format_exc())
            finally:
                conn.close()

    def switch_cam(self, event=None):
        # self.current_cam_idx = (self.current_cam_idx + 1) % 7
        if self.ng_cams is not None and len(self.ng_cams) == 0:
            self.ng_cams = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

        if not self.ng_cams:
            return
        ng = sorted(self.ng_cams)

        try:
            pos = ng.index(self.current_cam_idx)
            next_pos = (pos + 1) % len(ng)
        except ValueError:
            next_pos = 0

        self.current_cam_idx = ng[next_pos]
        self.widget_buttom._show_cam(self.current_cam_idx)

    def handle_space_switch_cam(self, event=None):
        self.switch_cam(event)
        return "break"


app_ui = Main_Application()
if __name__ == '__main__':
    heartbeat_thread = threading.Thread(target=app_ui.master_heartbeat_loop, daemon=True)
    heartbeat_thread.start()

    thread_nhan = threading.Thread(target=app_ui.read_serial, daemon=True)
    thread_nhan.start()

    docbarcode = threading.Thread(target=app_ui.nhanbarcode, daemon=True)
    docbarcode.start()

    app_ui.bind("<space>", app_ui.handle_space_switch_cam)

    app_ui.protocol("WM_DELETE_WINDOW", app_ui.on_closing)
    app_ui.mainloop()
