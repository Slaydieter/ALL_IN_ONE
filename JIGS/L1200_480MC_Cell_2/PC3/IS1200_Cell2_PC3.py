import json
import image_transfer
import os
import queue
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
FAX_ONLY_CAM18_VT2_POINTS = {60}

# ==================== THIET LAP MARKET - DE TU SUA ====================
# MARKET -> {(CAM, VT): {cac POINT bo qua}}.
# 1199: CAM11_VT2 bo D20; CAM10_VT2 bo D14 va D15.
# Them vd: MARKET_DISABLED_POINTS[MARKET_1199][(8, 2)] = {4, 5}
# Dung {14, 15}; KHONG dung set(14), set("14") hay {"14"}.
MARKET_DISABLED_POINTS = {
    MARKET_1199: {
        (11, 2): {20},
        (10, 2): {14, 15}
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
        self.label_4 = tk.Label(self, text="IS1200_Cell2_PC3", font=("bold", 20), fg='black')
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

        # ✅ Nút XEM ẢNH NG — hiển thị grid tổng hợp tất cả camera NG của lần kiểm tra cuối
        ##################################### VT1 ###########################
        self.CAM21_VT1 = tk.Button(self, text="CAM21_VT1", command=self.hienthicam21_vt1, **btn_style)
        self.CAM21_VT1.grid(column=0, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM22_VT1 = tk.Button(self, text="CAM22_VT1", command=self.hienthicam22_vt1, **btn_style)
        self.CAM22_VT1.grid(column=1, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM23_VT1 = tk.Button(self, text="CAM23_VT1", command=self.hienthicam23_vt1, **btn_style)
        self.CAM23_VT1.grid(column=2, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM25_VT2 = tk.Button(self, text="CAM25_VT2", command=self.hienthicam25_vt2, **btn_style)
        self.CAM25_VT2.grid(column=3, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM8_VT2 = tk.Button(self, text="CAM8_VT2", command=self.hienthicam8_vt2, **btn_style)
        self.CAM8_VT2.grid(column=0, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM9_VT2 = tk.Button(self, text="CAM9_VT2", command=self.hienthicam9_vt2, **btn_style)
        self.CAM9_VT2.grid(column=1, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM10_VT2 = tk.Button(self, text="CAM10_VT2", command=self.hienthicam10_vt2, **btn_style)
        self.CAM10_VT2.grid(column=2, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM11_VT2 = tk.Button(self, text="CAM11_VT2", command=self.hienthicam11_vt2, **btn_style)
        self.CAM11_VT2.grid(column=3, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM20_VT2 = tk.Button(self, text="CAM20_VT2", command=self.hienthicam20_vt2, **btn_style)
        self.CAM20_VT2.grid(column=4, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM21_VT2 = tk.Button(self, text="CAM21_VT2", command=self.hienthicam21_vt2, **btn_style)
        self.CAM21_VT2.grid(column=5, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM22_VT2 = tk.Button(self, text="CAM22_VT2", command=self.hienthicam22_vt2, **btn_style)
        self.CAM22_VT2.grid(column=6, row=1, sticky=tk.NSEW, padx=3, pady=3)

        self.CAM23_VT2 = tk.Button(self, text="CAM23_VT2", command=self.hienthicam23_vt2, **btn_style)
        self.CAM23_VT2.grid(column=7, row=1, sticky=tk.NSEW, padx=3, pady=3)

        # ✅ Nút XEM ẢNH NG — hiển thị grid tổng hợp tất cả camera NG của lần kiểm tra cuối
        self.btn_xem_ng = tk.Button(
            self, text="📷 XEM ẢNH NG", fg='white', bg='red',
            font=("Arial Bold", 13), width=15, height=1,
            command=self.hienthi_anh_ng
        )
        self.btn_xem_ng.grid(column=4, row=0, columnspan=2, sticky=tk.N + tk.S + tk.E + tk.W)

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
            0: "CAM21_VT1",
            1: "CAM22_VT1",
            2: "CAM23_VT1",
            3: "CAM8_VT2",
            4: "CAM9_VT2",
            5: "CAM10_VT2",
            6: "CAM11_VT2",
            7: "CAM20_VT2",
            8: "CAM21_VT2",
            9: "CAM22_VT2",
            10: "CAM23_VT2",
            11: "CAM25_VT2",
        }

        if app_ui.so_nut_an[index] is not None and not isinstance(app_ui.so_nut_an[index], int):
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

    def hienthicam21_vt1(self):
        self._show_cam(0)

    def hienthicam22_vt1(self):
        self._show_cam(1)

    def hienthicam23_vt1(self):
        self._show_cam(2)

    def hienthicam8_vt2(self):
        self._show_cam(3)

    def hienthicam9_vt2(self):
        self._show_cam(4)

    def hienthicam10_vt2(self):
        self._show_cam(5)

    def hienthicam11_vt2(self):
        self._show_cam(6)

    def hienthicam20_vt2(self):
        self._show_cam(7)

    def hienthicam21_vt2(self):
        self._show_cam(8)

    def hienthicam22_vt2(self):
        self._show_cam(9)

    def hienthicam23_vt2(self):
        self._show_cam(10)

    def hienthicam25_vt2(self):
        self._show_cam(11)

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
            print(f"[MARKET] PC3 khôi phục: {MARKET_DISPLAY.get(market, market)}")
            return market
        except FileNotFoundError:
            return DEFAULT_MARKET
        except Exception:
            print("[MARKET] PC3 lỗi đọc market_state.json:")
            print(traceback.format_exc())
            return DEFAULT_MARKET

    def save_market_mode(self):
        tmp_path = MARKET_STATE_FILE + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"market": self.market_mode}, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, MARKET_STATE_FILE)
        except Exception:
            print("[MARKET] PC3 lỗi lưu market_state.json:")
            print(traceback.format_exc())
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def _market_reference_path_cam11(self):
        if self.market_mode == MARKET_1200_FAX:
            preferred = os.path.join("anhgoc", "cam11_fax.jpg")
        else:
            # 1200_Không_Fax và 1199 đều dùng ảnh NoFax.
            preferred = os.path.join("anhgoc", "cam11vt2_nofax.jpg")
        legacy = os.path.join("anhgoc", "cam11vt2.jpg")
        if os.path.exists(preferred):
            return preferred
        if os.path.exists(legacy):
            print(f"[MARKET][WARNING] Thiếu {preferred}; tạm dùng ảnh cũ {legacy}")
            return legacy
        return preferred

    def apply_market_reference_images(self):
        path = self._market_reference_path_cam11()
        if getattr(self, "_active_cam11_ref_path", None) == path and hasattr(self, "anh_goc_cam11_vt2"):
            return True
        try:
            img, kp, des = self.load_orrigin_image_orb(path)
            self.anh_goc_cam11_vt2 = img
            self.kp_cam11_vt2 = kp
            self.des_cam11_vt2 = des
            self._active_cam11_ref_path = path
            print(f"[MARKET] PC3 CAM11_VT2 reference -> {path}")
            return True
        except Exception:
            print(f"[MARKET] PC3 không load được ảnh gốc CAM11_VT2: {path}")
            print(traceback.format_exc())
            return False

    def is_point_enabled_for_market(self, cam, vitri, point):
        point_id = int(point.get("POINT", -1))
        disabled = MARKET_DISABLED_POINTS.get(self.market_mode, {}).get((int(cam), int(vitri)), set())
        return point_id not in disabled

    def update_market_total_points(self):
        base_total = 131
        disabled_in_file = 0
        for (cam, vt), disabled in MARKET_DISABLED_POINTS.get(self.market_mode, {}).items():
            coords = getattr(self, f"toado_CAM{cam}_VT{vt}", []) or []
            disabled_in_file += sum(int(point.get("POINT", -1)) in disabled for point in coords)
        self.total_points = max(0, base_total - disabled_in_file)
        print(f"[MARKET] PC3 total_points={self.total_points} market={self.market_mode}")

    def _update_market_ui(self):
        display = MARKET_DISPLAY.get(self.market_mode, self.market_mode)
        try:
            self.title(f"IS1200_Cell2_PC3 - RUN MODE - MARKET: {display}")
        except Exception:
            pass
        try:
            if hasattr(self, "widget_station_infor") and self.widget_station_infor.winfo_exists():
                self.widget_station_infor.label_4.config(text=f"IS1200_PC3 | {display}")
        except Exception:
            pass

    def apply_market_mode(self, market, persist=True, reload_reference=True):
        market = self._normalize_market(market)
        old_market = getattr(self, "market_mode", DEFAULT_MARKET)
        changed = market != old_market
        self.market_mode = market

        if reload_reference and hasattr(self, "orb"):
            if not self.apply_market_reference_images():
                # Không để state market và ảnh gốc lệch nhau.
                self.market_mode = old_market
                print(f"[MARKET] PC3 rollback về {MARKET_DISPLAY.get(old_market, old_market)} vì load ảnh gốc thất bại")
                return False

        if hasattr(self, "total_points"):
            self.update_market_total_points()
        if persist:
            self.save_market_mode()
        if hasattr(self, "ui_queue"):
            self.ui_queue.put({"type": "market_changed", "market": market})
        else:
            self._update_market_ui()
        if changed:
            print(f"[MARKET] PC3 -> {MARKET_DISPLAY.get(market, market)}")
        return changed

    SAVE_NG_DIR = r"E:\save_file_ng"
    SAVE_CROP_ALL_DIR = r"E:\save_crop_all"
    SAVE_CROP_NG_DIR = r"E:\save_crop_ng"

    def __init__(self):
        super().__init__()
        self.PC_ID = "PC3"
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
        self.latest_frames = {cam: None for cam in [8, 9, 10, 11, 20, 21, 22, 23, 25]}
        self.xoafile()
        self.camera_running = True
        self.list_ng = []
        self.ng_cams = []
        self.so_nut_an = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        self.stop = False
        self.kq_ng = False
        # self.server_ip = '10.255.128.151'  # IP server
        self.server_ip = '192.168.50.10'  # IP server
        self.server_port = 12345
        self.listen_port = 23456  # Port để chờ server gửi trực tiếp
        # Phase 2-4: PC3 là worker, PC1 là máy master/image server
        self.PC_ID = "PC3"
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
            "cam8": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(4)#USBMI(0)",  #
            "cam9": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(1)#USBMI(0)",
            "cam10": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(10)#USBMI(0)",
            "cam11": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(6)#USBMI(0)",#
            "cam20": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(3)#USBMI(0)",#
            "cam21": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(5)#USB(2)#USBMI(0)",#
            "cam22": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(9)#USBMI(0)",
            "cam23": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(2)#USBMI(0)",#
            "cam25": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(8)#USBMI(0)",  #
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

        cam_list = [8, 9, 10, 11, 20, 21, 22, 23, 25]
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
        self.total_points = 131
        self.update_market_total_points()
        # Executor architecture: keep control/camera/image/point/save workloads isolated.
        # This prevents nested ThreadPool starvation where process_image waits for
        # process_single_point tasks queued behind itself in the same pool.
        self.executor_control = ThreadPoolExecutor(max_workers=6, thread_name_prefix="PC3-CTRL")
        self.executor_camera = ThreadPoolExecutor(max_workers=10, thread_name_prefix="PC3-CAM")
        self.executor_process = ThreadPoolExecutor(max_workers=10, thread_name_prefix="PC3-IMG")
        self.executor_point = ThreadPoolExecutor(max_workers=4, thread_name_prefix="PC3-POINT")
        self.executor_save = ThreadPoolExecutor(max_workers=8, thread_name_prefix="PC3-SAVE")
        # Backward-compatible aliases for any legacy/non-critical code path.
        self.executor = self.executor_control
        self.executor_ai = self.executor_camera
        self.after(20, self.ui_loop)
        self.Init_orb()
        self.Init_load_orb()

        self.ORB_ROI_cam8vt2 = [
            {"name": "VUNG1", "xywh": (232, 300, 254, 384)},
            {"name": "VUNG2", "xywh": (446, 737, 378, 314)},
            {"name": "VUNG3", "xywh": (516, 436, 266, 375)},
            {"name": "VUNG4", "xywh": (668, 49, 284, 376)},
            {"name": "VUNG5", "xywh": (979, 339, 469, 191)},
            {"name": "VUNG6", "xywh": (1118, 108, 205, 297)},
        ]
        self.ORB_ROI_cam9vt2 = [
            {"name": "VUNG1", "xywh": (992, 382, 363, 352)},
            {"name": "VUNG2", "xywh": (966, 801, 376, 203)},
        ]
        self.ORB_ROI_cam10vt2 = [
            {"name": "VUNG1", "xywh": (30, 373, 307, 241)},
            {"name": "VUNG2", "xywh": (306, 371, 445, 241)},
            {"name": "VUNG3", "xywh": (1305, 29, 591, 473)},
            {"name": "VUNG4", "xywh": (1305, 513, 594, 532)}
        ]
        self.ORB_ROI_cam11vt2 = [
            {"name": "VUNG1", "xywh": (427, 114, 628, 286)},
            {"name": "VUNG2", "xywh": (1142, 118, 591, 602)},
            {"name": "VUNG3", "xywh": (325, 678, 857, 322)},
            {"name": "VUNG3", "xywh": (1138, 681, 551, 314)}
        ]
        self.ORB_ROI_cam20vt2 = [
            {"name": "Frame_1", "xywh": (575, 82, 439, 545)},
            {"name": "Frame_2", "xywh": (565, 369, 1281, 564)},
            # {"name": "Frame_1", "xywh": (376, 46, 528, 520)},
            # {"name": "Frame_2", "xywh": (708, 305, 1087, 539)},

        ]
        self.ORB_ROI_cam21vt1 = [
            {"name": "Frame_1", "xywh": (300, 89, 952, 333)},
            {"name": "Frame_2", "xywh": (274, 428, 1130, 568)},
            {"name": "Frame_2", "xywh": (1280, 199, 507, 460)}
        ]
        self.ORB_ROI_cam21vt2 = [
            {"name": "Frame_1", "xywh": (166, 53, 498, 409)},
            {"name": "Frame_2", "xywh": (667, 193, 621, 364)},
            {"name": "Frame_3", "xywh": (669, 560, 649, 477)},
            {"name": "Frame_4", "xywh": (1339, 350, 530, 659)}
        ]
        self.ORB_ROI_cam22vt1 = [
            # {"name": "Frame_1", "xywh": (100, 292, 631, 394)},
            # {"name": "Frame_2", "xywh": (1097, 220, 351, 767)},
            {"name": "Frame_1", "xywh": (64, 278, 625, 440)},
            {"name": "Frame_2", "xywh": (1075, 126, 357, 917)},
        ]
        self.ORB_ROI_cam22vt2 = [
            {"name": "Frame_1", "xywh": (394, 13, 1068, 971)},
        ]
        self.ORB_ROI_cam23vt1 = [
            {"name": "Frame_1", "xywh": (1051, 388, 365, 404)},
            {"name": "Frame_2", "xywh": (1260, 747, 386, 259)},
            {"name": "Frame_4", "xywh": (521, 315, 355, 513)},
            {"name": "Frame_3", "xywh": (533, 870, 193, 190)},
        ]
        self.ORB_ROI_cam23vt2 = [
            {"name": "Frame_1", "xywh": (595, 693, 422, 376)},
            {"name": "Frame_2", "xywh": (1081, 742, 285, 324)},
        ]

        self.ORB_ROI_cam25vt2 = [
            {"name": "Frame_1", "xywh": (312, 146, 386, 178)},
            {"name": "Frame_2", "xywh": (450, 326, 246, 190)},
            {"name": "Frame_2", "xywh": (711, 144, 354, 371)},
            {"name": "Frame_2", "xywh": (1083, 144, 401, 369)}
        ]

        self.ORB_ROI_LARGE_CAM23_VT1_PM = [
            {"name": "VÙNG1", "xywh": (467, 220, 633, 802)},
        ]
        self.ORB_ROI_LARGE_CAM8_VT2_PM = [
            {"name": "VÙNG1", "xywh": (211, 654, 363, 274)},
            {"name": "VÙNG2", "xywh": (309, 3, 555, 378)}
        ]
        self.ORB_ROI_LARGE_CAM9_VT2_PM = [
            {"name": "VÙNG1", "xywh": (892, 284, 541, 781)}
        ]
        self.ORB_ROI_LARGE_CAM10_VT2_PM = [
            {"name": "VÙNG1", "xywh": (1321, 488, 482, 382)},
        ]
        self.ORB_ROI_LARGE_CAM11_VT2_PM = [
            {"name": "VÙNG1", "xywh": (979, 30, 614, 829)}
        ]
        self.ORB_ROI_LARGE_CAM20_VT2_PM = [
            {"name": "VÙNG1", "xywh": (624, 408, 568, 643)},
            {"name": "VÙNG2", "xywh": (1440, 332, 425, 492)}
        ]
        self.ORB_ROI_LARGE_CAM21_VT2_PM = [
            {"name": "VÙNG1", "xywh": (904, 175, 782, 893)}
        ]
        self.ORB_ROI_LARGE_CAM22_VT2_PM = [
            {"name": "VÙNG1", "xywh": (984, 14, 619, 608)}
        ]
        # self.load_checkpoints()

        # === DASHBOARD READY ================================================
        self.DASHBOARD_IP = "192.168.50.10"
        self.DASHBOARD_EVENT_PORT = 6200
        self.APP_PC_ID = "PC3"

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

        cam_indices = [self.cam8, self.cam9, self.cam10, self.cam11,
                       self.cam20, self.cam21, self.cam22, self.cam23, self.cam25]

        with ThreadPoolExecutor(max_workers=7) as executor:
            results = list(executor.map(self.Init_camera, cam_indices))

        self.cap8, self.cap9, self.cap10, self.cap11, \
        self.cap20, self.cap21, self.cap22, self.cap23, self.cap25 = results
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
        for idx, (cam_so, cap) in enumerate(zip([8, 9, 10, 11, 20, 21, 22, 23, 25], results)):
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
        for i in [8, 9, 10, 11, 20, 21, 22, 23, 25]:  # ← Sửa ở đây
            cap = getattr(self, f"cap{i}", None)
            if cap is not None:
                try:
                    cap.release()
                except:
                    pass
                setattr(self, f"cap{i}", None)

    def is_blurry(self, frame, threshold=80):
        """Laplacian variance thấp → ảnh mờ/đang chuyển động"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold

    def capture_and_process(self, cam_so, cap, vitri, toado, anhgoc, roi_large, *models):
        try:
            print(f"[CAP] cam {cam_so} vt{vitri}")
            if cap is None:
                self.show_camera_error([f"CAM{cam_so} mất kết nối"])
                return
            # ── Delay thêm cho camera cần cơ cấu hạ lâu hơn ──────────────
            # Chỉnh thời gian theo thực tế (test tăng dần từ 0.3 lên)
            CAMERA_SETTLE_DELAY = {10: 0.5}  # cam_so: giây
            if cam_so in CAMERA_SETTLE_DELAY:
                extra = CAMERA_SETTLE_DELAY[cam_so]
                print(f"[CAM {cam_so}] ⏳ Chờ thêm {extra}s cho cơ cấu ổn định...")
                time.sleep(extra)
            # ───────────────────────────────────────────────────────────────
            MAX_BLACK_RETRY = 10
            RETRY_DELAY = 0.20
            MAX_WAIT_RECONNECT = 18  # tăng thời gian chờ

            black_count = 0
            frame1 = None

            for attempt in range(1, MAX_BLACK_RETRY + 1):
                with self.frame_lock:
                    frame1 = self.latest_frames.get(cam_so)

                if frame1 is None or self.is_black_image(frame1, threshold=20) or self.is_blurry(frame1, threshold=80):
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
                            time.sleep(0.4)  # delay vừa phải
                            waited += 0.4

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
            if cam_so in [8, 11, 21]:
                frame = cv2.rotate(frame1, cv2.ROTATE_180)
            else:
                frame = frame1

                # ── AUTO-ORIENT CAM 20 bằng MAE (thay ORB không hiệu quả) ────────
            if cam_so == 22 and anhgoc is not None:
                try:
                    # Thu nhỏ ảnh để so nhanh, không cần full resolution
                    ref = cv2.resize(cv2.cvtColor(anhgoc, cv2.COLOR_BGR2GRAY),
                                     (160, 90)).astype(float)
                    curr = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                      (160, 90)).astype(float)
                    flip = cv2.resize(cv2.cvtColor(cv2.rotate(frame, cv2.ROTATE_180),
                                                   cv2.COLOR_BGR2GRAY), (160, 90)).astype(float)

                    mae_curr = np.mean(np.abs(ref - curr))
                    mae_flip = np.mean(np.abs(ref - flip))

                    if mae_flip < mae_curr:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                        print(f"[CAM22] Auto-flip: mae_curr={mae_curr:.1f} > mae_flip={mae_flip:.1f}")
                    else:
                        print(f"[CAM22] Giữ nguyên: mae_curr={mae_curr:.1f} <= mae_flip={mae_flip:.1f}")
                except Exception as e:
                    print(f"[CAM20] Auto-orient lỗi: {e}")
                # # 🛡 BẮT BUỘC copy – tránh bị ghi đè từ driver cam
                frame = frame.copy()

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

        for i in [8, 9, 10, 11, 20, 21, 22, 23, 25]:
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
        self.cam8 = resolved.get("cam8", -1)
        self.cam9 = resolved.get("cam9", -1)
        self.cam10 = resolved.get("cam10", -1)
        self.cam11 = resolved.get("cam11", -1)
        self.cam20 = resolved.get("cam20", -1)
        self.cam21 = resolved.get("cam21", -1)
        self.cam22 = resolved.get("cam22", -1)
        self.cam23 = resolved.get("cam23", -1)
        self.cam25 = resolved.get("cam25", -1)
        print(f'{self.cam8},{self.cam9},{self.cam10},{self.cam11},{self.cam20},{self.cam21},{self.cam22},{self.cam23},{self.cam25}')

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

    def Init_load_orb(self):
        try:
            paths = {
                "cam8_vt2": r"anhgoc\cam8vt2.jpg",
                "cam9_vt2": r"anhgoc\cam9vt2.jpg",
                "cam10_vt2": r"anhgoc\cam10vt2.jpg",
                "cam11_vt2": self._market_reference_path_cam11(),
                "cam20_vt2": r"anhgoc\cam20vt2.jpg",
                "cam21_vt1": r"anhgoc\cam21vt1.jpg",
                "cam21_vt2": r"anhgoc\cam21vt2.jpg",
                "cam22_vt1": r"anhgoc\cam22vt1.jpg",
                "cam22_vt2": r"anhgoc\cam22vt2.jpg",
                "cam23_vt1": r"anhgoc\cam23vt1.jpg",
                "cam23_vt2": r"anhgoc\cam23vt2.jpg",
                "cam25_vt2": r"anhgoc\cam25vt2.jpg",

                "cam8vt2pm": r"anh_PM/cam8vt2.jpg",
                "cam9vt2pm": r"anh_PM/cam9vt2.jpg",
                "cam10vt2pm": r"anh_PM/cam10vt2.jpg",
                "cam11vt2pm": r"anh_PM/cam11vt2.jpg",
                "cam20vt2pm": r"anh_PM/cam20vt2.jpg",
                "cam21vt2pm": r"anh_PM/cam21vt2.jpg",
                "cam23vt1pm": r"anh_PM/cam23vt1.jpg",
                "cam22vt2pm": r"anh_PM/cam22vt2.jpg", }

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
                    if name == "cam11_vt2":
                        self._active_cam11_ref_path = paths[name]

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
            ("model_CAM8_0", self.model_CAM8_0),
            ("model_CAM8_1", self.model_CAM8_1),
            ("model_CAM8_2", self.model_CAM8_2),
            ("model_CAM8_3", self.model_CAM8_3),
            ("model_CAM9_0", self.model_CAM9_0),
            ("model_CAM10_0", self.model_CAM10_0),
            ("model_CAM10_1", self.model_CAM10_1),
            ("model_CAM10_2", self.model_CAM10_2),
            ("model_CAM10_3", self.model_CAM10_3),
            ("model_CAM11_0", self.model_CAM11_0),
            ("model_CAM11_1", self.model_CAM11_1),
            ("model_CAM11_2", self.model_CAM11_2),
            ("model_CAM11vt2_3", self.model_CAM11vt2_3),
            ("model_CAM20_0", self.model_CAM20_0),
            ("model_CAM21_0", self.model_CAM21_0),
            ("model_CAM21_1", self.model_CAM21_1),
            ("model_CAM21_2", self.model_CAM21_2),
            ("model_CAM21_3", self.model_CAM21_3),
            ("model_CAM21_4", self.model_CAM21_4),
            ("model_CAM21_5", self.model_CAM21_5),
            ("model_CAM21_6", self.model_CAM21_6),
            ("model_CAM22_0", self.model_CAM22_0),
            ("model_CAM22_1", self.model_CAM22_1),
            ("model_CAM22_2", self.model_CAM22_2),
            ("model_CAM22_3", self.model_CAM22_3),
            ("model_CAM23_0", self.model_CAM23_0),
            ("model_CAM23_1", self.model_CAM23_1),
            ("model_CAM23_2", self.model_CAM23_2),
            ("model_CAM23_3", self.model_CAM23_3),

            ("model_CAM25vt2_0", self.model_CAM25vt2_0),
            ("model_CAM25vt2_1", self.model_CAM25vt2_1),

            ("model_CAM8_2_PM", self.model_CAM8_2_PM),
            ("model_CAM9_0_PM", self.model_CAM9_0_PM),
            ("model_CAM10_0_PM", self.model_CAM10_0_PM),
            ("model_CAM10_1_PM", self.model_CAM10_1_PM),
            ("model_CAM11_0_PM", self.model_CAM11_0_PM),
            ("model_CAM20_0_PM", self.model_CAM20_0_PM),
            ("model_CAM21_3_PM", self.model_CAM21_3_PM),
            ("model_CAM21_4_PM", self.model_CAM21_4_PM),
            ("model_CAM22_2_PM", self.model_CAM22_2_PM),
            ("model_CAM23_0_PM", self.model_CAM23_0_PM),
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
            "model_CAM11vt2_D3_patchcore": r'mode_save_patchcore/cam11_vt2_d3.pth',
            "model_CAM21vt1_D13_patchcore": r'mode_save_patchcore/cam21_vt1_d13.pth',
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
                'toado_CAM21_VT1': r"point_config/cam21vt1.txt",
                'toado_CAM22_VT1': r"point_config/cam22vt1.txt",
                'toado_CAM23_VT1': r"point_config/cam23vt1.txt",

                'toado_CAM8_VT2': r"point_config/cam8vt2.txt",
                'toado_CAM9_VT2': r"point_config/cam9vt2.txt",
                'toado_CAM10_VT2': r"point_config/cam10vt2.txt",
                'toado_CAM11_VT2': r"point_config/cam11vt2.txt",
                'toado_CAM20_VT2': r"point_config/cam20vt2.txt",
                'toado_CAM21_VT2': r"point_config/cam21vt2.txt",
                'toado_CAM22_VT2': r"point_config/cam22vt2.txt",
                'toado_CAM23_VT2': r"point_config/cam23vt2.txt",
                'toado_CAM25_VT2': r"point_config/cam25vt2.txt",

                'toado_cam23vt1_PM': r"point_config_PM/cam23vt1.txt",
                'toado_cam8vt2_PM': r"point_config_PM/cam8vt2.txt",
                'toado_cam9vt2_PM': r"point_config_PM/cam9vt2.txt",
                'toado_cam10vt2_PM': r"point_config_PM/cam10vt2.txt",
                'toado_cam11vt2_PM': r"point_config_PM/cam11vt2.txt",
                'toado_cam20vt2_PM': r"point_config_PM/cam20vt2.txt",
                'toado_cam21vt2_PM': r"point_config_PM/cam21vt2.txt",
                'toado_cam22vt2_PM': r"point_config_PM/cam22vt2.txt", }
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
            'model_CAM8_0': r'model/cam8_0_openvino_models',
            'model_CAM8_1': r'model/cam8_1_openvino_models',
            'model_CAM8_2': r'model/cam8_2_openvino_models',
            'model_CAM8_3': r'model/cam8_3_openvino_models',

            'model_CAM9_0': r'model/cam9_0_openvino_models',

            'model_CAM10_0': r'model/cam10_0_openvino_models',
            'model_CAM10_1': r'model/cam10_1_openvino_models',
            'model_CAM10_2': r'model/cam10_2_openvino_models',
            'model_CAM10_3': r'model/cam10_3_openvino_models',

            'model_CAM11_0': r'model/cam11_0_openvino_models',
            'model_CAM11_1': r'model/cam11_1_openvino_models',
            'model_CAM11_2': r'model/cam11_2_openvino_models',
            'model_CAM11vt2_3': r'model/cam11vt2_3_openvino_models',

            'model_CAM20_0': r'model/cam20_0_openvino_models',

            'model_CAM21_0': r'model/cam21_0_openvino_models',
            'model_CAM21_1': r'model/cam21_1_openvino_models',
            'model_CAM21_2': r'model/cam21_2_1216_openvino_models',
            'model_CAM21_3': r'model/cam21_3_openvino_models',
            'model_CAM21_4': r'model/cam21_4_openvino_models',
            'model_CAM21_5': r'model/cam21_5_openvino_models',
            'model_CAM21_6': r'model/cam21_6_openvino_models',

            'model_CAM22_0': r'model/cam22_0_openvino_models',
            'model_CAM22_1': r'model/cam22_1_openvino_models',
            'model_CAM22_2': r'model/cam22_2_openvino_models',
            'model_CAM22_3': r'model/cam22_3_openvino_models',

            'model_CAM23_0': r'model/cam23_0_openvino_models',
            'model_CAM23_1': r'model/cam23_1_openvino_models',
            'model_CAM23_2': r'model/cam23_2_openvino_models',
            'model_CAM23_3': r'model/cam23_3_openvino_models',

            'model_CAM25vt2_0': r'model/cam25vt2_0_openvino_models',
            'model_CAM25vt2_1': r'model/cam25vt2_1_openvino_models',

            "model_CAM8_2_PM": "model_PM/openvino/cam8_2_openvino_models",
            "model_CAM9_0_PM": "model_pm/openvino/cam9_0_openvino_models",
            "model_CAM10_0_PM": "model_pm/openvino/cam10_0_openvino_models",
            "model_CAM10_1_PM": "model_pm/openvino/cam10_1_openvino_models",
            "model_CAM11_0_PM": "model_pm/openvino/cam11_0_openvino_models",
            "model_CAM20_0_PM": "model_pm/openvino/cam20_0_openvino_models",
            "model_CAM21_3_PM": "model_pm/openvino/cam21_3_openvino_models",
            "model_CAM21_4_PM": "model_pm/openvino/cam21_4_openvino_models",
            "model_CAM22_2_PM": "model_pm/openvino/cam22_2_openvino_models",
            "model_CAM23_0_PM": "model_pm/openvino/cam23_0_openvino_models",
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

    # def load_checkpoints(self):
    #     folder_path = "point_config"
    #     for file_name in os.listdir(folder_path):
    #         if file_name.endswith(".txt"):
    #             with open(os.path.join(folder_path, file_name), "r", encoding="utf-8") as f:
    #                 content = f.read()
    #                 self.total_points += len(re.findall(r"\{.*?\}", content))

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

            modelCAM21_VT1 = (self.model_CAM21_0, self.model_CAM21_1, self.model_CAM21vt1_D13_patchcore)
            modelCAM22_VT1 = (self.model_CAM22_0,)
            modelCAM23_VT1 = (self.model_CAM23_0, self.model_CAM23_1, self.model_CAM23_2)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 21, self.cap21, 1, self.toado_CAM21_VT1, self.anh_goc_cam21_vt1,
                self.ORB_ROI_cam21vt1, *modelCAM21_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 22, self.cap22, 1, self.toado_CAM22_VT1, self.anh_goc_cam22_vt1,
                self.ORB_ROI_cam22vt1, *modelCAM22_VT1
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 23, self.cap23, 1, self.toado_CAM23_VT1, self.anh_goc_cam23_vt1,
                self.ORB_ROI_cam23vt1, *modelCAM23_VT1
            ))

            # đợi capture xong
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                print(f"✅ VT1 cam done {done}/3")

            # ---- CHỜ ĐỦ 3 ẢNH ĐƯỢC PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt1 >= 3:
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
            print("\n===== PROCESS CAMERA 1 PM=====")
            self.queue_put_count_vt1 = 0
            with self.futures_lock:
                self.process_futures.clear()

            if len(self.list_ng) > 0:
                self.list_ng.clear()

            modelCAM23_VT1_PM = (self.model_CAM23_0_PM,)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 23, self.cap23, 1,
                self.toado_cam23vt1_PM, self.anh_goc_cam23vt1pm, self.ORB_ROI_LARGE_CAM23_VT1_PM, *modelCAM23_VT1_PM
            ))

            # đợi capture xong
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                print(f"✅ VT1 cam done {done}/3")

            # ---- CHỜ ĐỦ 3 ẢNH ĐƯỢC PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt1 >= 1:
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

            modelCAM8_VT2 = (self.model_CAM8_0, self.model_CAM8_1, self.model_CAM8_2, self.model_CAM8_3)
            modelCAM9_VT2 = (self.model_CAM9_0,)
            modelCAM10_VT2 = (self.model_CAM10_0, self.model_CAM10_1, self.model_CAM10_2, self.model_CAM10_3)
            modelCAM11_VT2 = (self.model_CAM11_0, self.model_CAM11_1, self.model_CAM11_2,
                              self.model_CAM11vt2_3)

            modelCAM20_VT2 = (self.model_CAM20_0,)
            modelCAM21_VT2 = (
                self.model_CAM21_2, self.model_CAM21_3, self.model_CAM21_4, self.model_CAM21_5, self.model_CAM21_6)
            modelCAM22_VT2 = (self.model_CAM22_1, self.model_CAM22_2, self.model_CAM22_3)
            modelCAM23_VT2 = (self.model_CAM23_3,)
            modelCAM25_VT2 = (self.model_CAM25vt2_0, self.model_CAM25vt2_1)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 8, self.cap8, 2, self.toado_CAM8_VT2, self.anh_goc_cam8_vt2,
                self.ORB_ROI_cam8vt2, *modelCAM8_VT2
            ))

            # futures.append(self.executor_camera.submit(
            #     self.capture_and_process, 9, self.cap9, 2, self.toado_CAM9_VT2, self.anh_goc_cam9_vt2,
            #     self.ORB_ROI_cam9vt2, *modelCAM9_VT2
            # ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 10, self.cap10, 2, self.toado_CAM10_VT2, self.anh_goc_cam10_vt2,
                self.ORB_ROI_cam10vt2, *modelCAM10_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 11, self.cap11, 2, self.toado_CAM11_VT2, self.anh_goc_cam11_vt2,
                self.ORB_ROI_cam11vt2, *modelCAM11_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 20, self.cap20, 2, self.toado_CAM20_VT2, self.anh_goc_cam20_vt2,
                self.ORB_ROI_cam20vt2, *modelCAM20_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 21, self.cap21, 2, self.toado_CAM21_VT2, self.anh_goc_cam21_vt2,
                self.ORB_ROI_cam21vt2, *modelCAM21_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 22, self.cap22, 2, self.toado_CAM22_VT2, self.anh_goc_cam22_vt2,
                self.ORB_ROI_cam22vt2, *modelCAM22_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 23, self.cap23, 2, self.toado_CAM23_VT2, self.anh_goc_cam23_vt2,
                self.ORB_ROI_cam23vt2, *modelCAM23_VT2
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 25, self.cap25, 2, self.toado_CAM25_VT2, self.anh_goc_cam25_vt2,
                self.ORB_ROI_cam25vt2, *modelCAM25_VT2
            ))

            done = 0
            for future in as_completed(futures):
                future.result()
                done += 1
                print(f"✅ VT2 cam done {done}/8")

            # ⬇️ CHỈ SAU KHI 8 CAM XONG

            print("queue size before wait:", self.queue_xl_anh.qsize())

            # ---- CHỜ ĐỦ 8 PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt2 >= 8:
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

            modelCAM8_VT2_PM = (self.model_CAM8_2_PM,)
            modelCAM9_VT2_PM = (self.model_CAM9_0_PM,)
            modelCAM10_VT2_PM = (self.model_CAM10_0_PM, self.model_CAM10_1_PM,)
            modelCAM11_VT2_PM = (self.model_CAM11_0_PM,)
            modelCAM20_VT2_PM = (self.model_CAM20_0_PM,)
            modelCAM21_VT2_PM = (self.model_CAM21_3_PM, self.model_CAM21_4_PM,)
            modelCAM22_VT2_PM = (self.model_CAM22_2_PM,)

            futures = []

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 8, self.cap8, 2,
                self.toado_cam8vt2_PM, self.anh_goc_cam8vt2pm, self.ORB_ROI_LARGE_CAM8_VT2_PM, *modelCAM8_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 9, self.cap9, 2,
                self.toado_cam9vt2_PM, self.anh_goc_cam9vt2pm, self.ORB_ROI_LARGE_CAM9_VT2_PM, *modelCAM9_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 10, self.cap10, 2,
                self.toado_cam10vt2_PM, self.anh_goc_cam10vt2pm, self.ORB_ROI_LARGE_CAM10_VT2_PM, *modelCAM10_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 11, self.cap11, 2,
                self.toado_cam11vt2_PM, self.anh_goc_cam11vt2pm, self.ORB_ROI_LARGE_CAM11_VT2_PM, *modelCAM11_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 20, self.cap20, 2,
                self.toado_cam20vt2_PM, self.anh_goc_cam20vt2pm, self.ORB_ROI_LARGE_CAM20_VT2_PM, *modelCAM20_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 21, self.cap21, 2,
                self.toado_cam21vt2_PM, self.anh_goc_cam21vt2pm, self.ORB_ROI_LARGE_CAM21_VT2_PM, *modelCAM21_VT2_PM
            ))

            futures.append(self.executor_camera.submit(
                self.capture_and_process, 22, self.cap22, 2,
                self.toado_cam22vt2_PM, self.anh_goc_cam22vt2pm, self.ORB_ROI_LARGE_CAM22_VT2_PM, *modelCAM22_VT2_PM
            ))

            done = 0
            for future in as_completed(futures):
                future.result()
                done += 1
                print(f"✅ VT2 cam done {done}/8")

            # ⬇️ CHỈ SAU KHI 8 CAM XONG

            print("queue size before wait:", self.queue_xl_anh.qsize())

            # ---- CHỜ ĐỦ 8 PUT ----
            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    if self.queue_put_count_vt2 >= 8:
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
                self.log_event("ERROR", "IMAGE_SEND_FAILED", f"Gui anh tu PC3 ve PC1 that bai: {exc}")
                print(traceback.format_exc())

    def finish_one_cycle(self):
        print("finish_one_cycle - PC3")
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
            self.log_event("ERROR", "CYCLE_DONE_SEND_FAILED", f"PC3 gui CYCLE_DONE ve PC1 that bai: {exc}")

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
            print('che do pm')
            if vitri == 1:
                if cam == 23:
                    current_model = models[0]
                    model_type = "yolo"

            if vitri == 2:
                if cam == 8:
                    current_model = models[0]
                    model_type = "yolo"
                if cam == 9:
                    current_model = models[0]
                    model_type = "yolo"
                if cam == 10:
                    if point["POINT"] in [5]:
                        current_model = models[0]
                        model_type = "yolo"
                    if point["POINT"] in [3]:
                        current_model = models[1]
                        model_type = "yolo"
                if cam == 11:
                    current_model = models[0]
                    model_type = "yolo"
                if cam == 20:
                    current_model = models[0]
                    model_type = "yolo"
                if cam == 21:
                    if point["POINT"] in [3]:
                        current_model = models[0]
                        model_type = "yolo"
                    if point["POINT"] in [4]:
                        current_model = models[1]
                        model_type = "yolo"
                if cam == 22:
                    current_model = models[0]
                    model_type = "yolo"
        if not self.PM:
            if vitri == 1:
                print('vttttttttttttttttttttttttttt1')
                try:
                    if cam == 21:
                        if point["POINT"] in [0, 3, 4, 5, 7]:#12 10
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [1, 2, 9, 11, 8]: # 6
                            current_model = models[1]
                            model_type = 'yolo'

                    if cam == 22:
                        # print('cam13')
                        if point["POINT"] in [1, 2, 3, 4]:
                            current_model = models[0]
                            model_type = 'yolo'

                    if cam == 23:
                        # print('cam14')
                        if point["POINT"] in [3, 6, 10, 12]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [4, 7, 11, 13]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [1, 5, 8, 14, 15]:
                            current_model = models[2]
                            model_type = 'yolo'

                except:
                    print(traceback.format_exc())

            if vitri == 2:
                try:
                    if cam == 8:
                        # print('cam14_vt2')
                        if point["POINT"] in [2, 6, 16, 10, 11, 18, 21, 22, 23, 24]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [3, 12, 17, 19, 20, 25]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [0, 4, 1, 7, 8, 14]:
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [5, 9, 13, 27]:
                            current_model = models[3]
                            model_type = 'yolo'

                    if cam == 9:
                        # print('cam15_vt2')
                        if point["POINT"] in [1, 2, 3]:
                            current_model = models[0]
                            model_type = 'yolo'

                    if cam == 10:
                        # print('cam17_vt2')
                        if point["POINT"] in [0, 5, 14, 15, 2, 7, 13]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [1, 3, 6, 12]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [4, 8, 9, 10, 11]:
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [16, 17]:
                            current_model = models[3]
                            model_type = 'yolo'

                    if cam == 11:
                        # print('cam18_vt2')
                        if point["POINT"] in [0, 4, 3]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [1, 6, 7]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]:
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [20]:
                            current_model = models[3]
                            model_type = 'yolo'

                    if cam == 20:
                        if point["POINT"] in [0, 1, 2, 3, 4]:
                            current_model = models[0]
                            model_type = 'yolo'

                    if cam == 21:
                        # print('cam21_vt2')
                        if point["POINT"] in [2, 5, 7, 8]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [3, 6, 9, 21]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [4, 11, 14]:#18
                            current_model = models[2]
                            model_type = 'yolo'

                        if point["POINT"] in [12, 16, 20, 13]:#19
                            current_model = models[3]
                            model_type = 'yolo'

                        if point["POINT"] in [0, 1, 10, 17]:
                            current_model = models[4]
                            model_type = 'yolo'

                    if cam == 22:
                        # print('cam22_vt2')
                        if point["POINT"] in [1, 2, 4, 7]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [3, 5, 9, 11]:
                            current_model = models[1]
                            model_type = 'yolo'

                        if point["POINT"] in [6, 8, 10, 12]:
                            current_model = models[2]
                            model_type = 'yolo'

                    if cam == 23:
                        # print('cam23_vt2')
                        current_model = models[0]
                        model_type = 'yolo'

                    if cam == 25:
                        # print('cam22_vt2')
                        if point["POINT"] in [0, 1, 4]:
                            current_model = models[0]
                            model_type = 'yolo'

                        if point["POINT"] in [5, 6]:
                            current_model = models[1]
                            model_type = 'yolo'

                except:
                    print(traceback.format_exc())

        return current_model, model_type

    # def load_checkpoints(self):
    #     folder_path = "point_config"
    #
    #     for file_name in os.listdir(folder_path):
    #         if file_name.endswith(".txt"):
    #             with open(os.path.join(folder_path, file_name), "r", encoding="utf-8") as f:
    #                 content = f.read()
    #                 self.total_points += len(re.findall(r"\{.*?\}", content))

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
                    if (cam == 23 and point['POINT'] == 12):
                        color = (255, 0, 255)  # Cyan - PM đặc biệt
                    else:
                        color = (0, 255, 0)

                elif vitri == 2:
                    if (cam == 8 and point['POINT'] == 8) or \
                            (cam == 9 and point['POINT'] == 3) or \
                            (cam == 10 and point['POINT'] == 5) or \
                            (cam == 11 and point['POINT'] == 4) or \
                            (cam == 20 and point['POINT'] == 1) or \
                            (cam == 21 and point['POINT'] == 4) or \
                            (cam == 22 and point['POINT'] == 9):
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
        cam_vt_list = [(21, 1), (22, 1), (23, 1), (8, 2),
                       (9, 2), (10, 2), (11, 2), (20, 2), (21, 2), (22, 2), (23, 2), (25, 2)]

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
            print(f"📡 PC3 chờ START_CYCLE tại port {self.listen_port}...")
        except Exception as exc:
            self.log_event("ERROR", "PC1_COMMAND_LISTENER_BIND_FAILED", f"Khong mo duoc TCP {self.listen_port} de nhan lenh PC1: {exc}")
            return

        while True:
            conn, addr = listener.accept()
            try:
                data = conn.recv(4096).decode("utf-8").strip()
                if not data:
                    continue
                print(f"📩 PC3 nhận từ PC1: {data}")

                payload = None
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    pass

                if isinstance(payload, dict) and payload.get("type") == "SET_MARKET":
                    market = self._normalize_market(payload.get("market"))
                    self.apply_market_mode(market, persist=True, reload_reference=True)
                    print(f"[MARKET] PC3 nhận SET_MARKET -> {MARKET_DISPLAY.get(market, market)}")
                    continue

                if isinstance(payload, dict) and payload.get("type") == "START_CYCLE":
                    barcode = str(payload.get("barcode") or "").strip()
                    cycle_id = str(payload.get("cycle_id") or "").strip()
                    cycle_market = self._normalize_market(payload.get("market") or self.market_mode)
                    # Khóa market theo START_CYCLE của PC1 trước khi bắt đầu chụp/xử lý.
                    self.apply_market_mode(cycle_market, persist=True, reload_reference=True)
                else:
                    barcode = data
                    cycle_id = f"LEGACY-PC3-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

                if not barcode:
                    print(f"⚠ PC3: START_CYCLE thiếu barcode, bỏ qua")
                    continue
                if not cycle_id:
                    print(f"⚠ PC3: START_CYCLE thiếu cycle_id, bỏ qua")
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
                self.log_event("ERROR", "PC1_COMMAND_RECEIVE_ERROR", f"PC3 loi nhan/xu ly lenh tu PC1: {exc}")
                print(traceback.format_exc())
            finally:
                conn.close()

    def switch_cam(self, event=None):
        # self.current_cam_idx = (self.current_cam_idx + 1) % 7
        if self.ng_cams is not None and len(self.ng_cams) == 0:
            self.ng_cams = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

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
