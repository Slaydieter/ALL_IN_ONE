# PC1 - CHUONG TRINH 2 LUONG DOC LAP AI_Subline_2_3
#
# ============================================================================
# GHI CHU QUAN TRONG - VUI LONG DOC TRUOC KHI DUNG:
#
# 1. CAMERA: Day la PLACEHOLDER, dung tam cau hinh camera co san trong file
#    goc de khung code chay duoc. BAN CAN TU SUA LAI cho dung phan cung that:
#       - Luong A (3 camera vat ly, 2 giai doan VT1->VT2):
#           VT1 = CAM1 + CAM7
#           VT2 = CAM2
#       - Luong B (5 camera, 1 giai doan):
#           VT1 = CAM3 + CAM4 + CAM5 + CAM6 + CAM8.
#    Sua trong ham `build_streams()` cua Main_Application.
#
# 2. SERIAL - giao thuc dang dung:
#    Luong A: 0x02 -> ACK 0x30 -> doi 0.5s -> chup VT1 -> gui 0x31.
#             0x04 -> ACK 0x32 -> doi 0.5s -> chup VT2 -> doi AI xong ->
#             gui truc tiep 0x34 (OK) / 0x35 (NG). KHONG gui 0x33.
#    Luong B: 0x06 -> ACK 0x36 -> doi 0.5s -> chup VT1 -> doi AI xong ->
#             gui truc tiep 0x38 (OK) / 0x39 (NG). KHONG gui 0x37.
#    Cac byte gui ra hien gui MOT LAN.
#
# 3. DA BO HOAN TOAN: doc barcode, ket noi PC3/multi-PC, che do PM,
#    database thong ke (inspection_statistics), duyet NG->OK bang the.
#
# 4. Dinh danh moi lan check (thay cho barcode) = timestamp + ten luong,
#    dung de dat ten file anh luu (vd A_20260914_153012_123).
# ============================================================================

import os
import gc
import tempfile
from pathlib import Path
import queue
import re
import shutil
import sys
import subprocess
import threading
import time
import tkinter as tk
import traceback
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
from comgrab3 import enumerate_cameras
from patchcore.models.patchcore224 import PatchCore
from torchvision import transforms
import openvino as ov

sys.path.insert(0, os.path.dirname(__file__))

os.environ["OV_CACHE_DIR"] = "./ov_cache"
os.environ["OV_CPU_BIND_THREAD"] = "YES"
os.environ["OV_CPU_THREADS_NUM"] = "8"
os.environ["OV_HINT_NUM_REQUESTS"] = "1"
os.environ["OV_ENABLE_PROFILING"] = "NO"

# Kich thuoc khung hien anh cho MOI luong (man hinh gio chia doi, moi luong
# 1 nua) -- dung chung cho: anh camera dang xu ly, xem lai 1 cam, luoi NG.
PANEL_IMG_W, PANEL_IMG_H = 760, 480

# ============================================================================
# DEV MODE
# False = che do san xuat binh thuong.
# True  = cho phep double-click vao title cua tung luong de bat/tat FORCE OK.
# Khi FORCE OK dang bat, tat ca diem check cua luong do se ve mau xanh va
# ket qua cuoi cung cua chu ky se la OK.
# ============================================================================
DEV_MODE = True

# True: khoi dong PM MODE; False: khoi dong thang RUN MODE.
START_WITH_PM_MODE = False


# (thư mục, tuổi tối đa tính theo ngày). None = không tự xóa.
IMAGE_STORAGE = {
    "picture": (r"E:\save_all_file", None),
    "picture_ng": (r"E:\save_file_ng", None),
    "crop_ng": (r"E:\save_crop_ng", 30),
    "crop_all": (r"E:\save_crop_all", None),
}


def is_link(path):
    # Windows junctions are reparse points, including on Python < 3.12.
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


def xoa_file(path, day, today=None):
    """Chỉ dọn thư mục ngày trực tiếp bên trong kho ảnh."""
    root = Path(path)
    if type(day) is not int or day < 0 or not root.is_absolute() or root == root.parent:
        raise ValueError("Kiểm tra lại đường dẫn và số ngày lưu ảnh")
    today = today or datetime.now().date()
    if not root.is_dir() or is_link(root):
        return
    for folder in root.iterdir():
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", folder.name):
            continue
        try:
            date = datetime.strptime(folder.name, "%Y-%m-%d").date()
        except ValueError:
            continue
        if (today - date).days <= day:
            continue
        try:
            if folder.is_dir() and not is_link(folder):
                shutil.rmtree(folder)
                print(f"[CLEANUP] Đã xóa {folder}")
        except OSError as exc:
            print(f"[CLEANUP] {folder}: {exc}")


def cleanup_images():
    for path, days in IMAGE_STORAGE.values():
        if days is not None:
            try:
                xoa_file(path, days)
            except (OSError, ValueError) as exc:
                print(f"[CLEANUP] {path}: {exc}")


class EffNetClassifier:
    def __init__(self, metadata, dtype):
        self.names = json.loads(metadata["classes"])
        self.size = int(metadata["img_size"])
        self.mean = np.array(json.loads(metadata["mean"]), dtype=np.float32)
        self.std = np.array(json.loads(metadata["std"]), dtype=np.float32)
        if not isinstance(self.names, list) or len(self.names) < 2 or not all(
            isinstance(name, str) and name.strip() for name in self.names
        ):
            raise ValueError("Danh sách nhãn không hợp lệ")
        if len(set(self.names)) != len(self.names) or self.size <= 0:
            raise ValueError("Nhãn trùng hoặc kích thước ảnh không hợp lệ")
        for values in (self.mean, self.std):
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError("mean/std phải có ba số hữu hạn")
        if np.any(self.std <= 0) or "softmax" not in metadata["output"]:
            raise ValueError("Model cần std dương và đầu ra softmax theo định dạng Regi")
        self.dtype = dtype

    def classify(self, crop):
        if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3 or not crop.size:
            raise ValueError("Cần ảnh BGR uint8 hợp lệ")
        rgb = Image.fromarray(crop[:, :, ::-1])
        resized = rgb.resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = (np.asarray(resized, dtype=np.float32) / 255.0 - self.mean) / self.std
        tensor = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=self.dtype)
        probs = self.infer(tensor).astype(np.float32)
        if (probs.shape != (1, len(self.names)) or not np.isfinite(probs).all()
                or np.any(probs < 0) or np.any(probs > 1)
                or not np.isclose(probs.sum(), 1, atol=1e-3)):
            raise ValueError("Đầu ra không khớp với xác suất các nhãn")
        idx = int(probs.argmax())
        return self.names[idx], round(float(probs[0, idx]), 4)


class OpenVinoClassifier(EffNetClassifier):
    def __init__(self, path, core):
        model = core.read_model(str(path))
        metadata = json.loads(model.get_rt_info(["driver_effnet", "metadata"]).value)
        inp, = model.inputs
        dtype = inp.get_element_type().to_dtype()
        if dtype not in (np.float32, np.float16) or len(model.outputs) != 1:
            raise ValueError(f"Model IR không đúng kiểu đầu vào/đầu ra: {path}")
        super().__init__(metadata, dtype)
        self.compiled = core.compile_model(model, "CPU", {
            "INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": 1, "INFERENCE_PRECISION_HINT": "f32",
        })
        self.output = self.compiled.output(0)
        self.lock = threading.Lock()

    def infer(self, tensor):
        with self.lock:
            return self.compiled(tensor)[self.output]


EFFNET_DIR = Path(__file__).resolve().parent / "openvino_effnet"
OPENVINO_PATHS = {
    'model_cam1_st2_vt2_0': EFFNET_DIR / "cam1_st2_vt2_0",
    'model_cam1_st2_vt2_1': EFFNET_DIR / "cam1_st2_vt2_1",

    'model_cam2_st2_vt1_0': EFFNET_DIR / "cam2_st2_vt1_0",

    'model_cam3_st2_vt1_0': EFFNET_DIR / "cam3_st2_vt1_0",

    'model_cam4_st3_vt1_0': EFFNET_DIR / "cam4_st3_vt1_0",

    'model_cam5_st3_vt1_0': EFFNET_DIR / "cam5_st3_vt1_0",
    'model_cam5_st3_vt1_1': EFFNET_DIR / "cam5_st3_vt1_1",

    'model_cam6_st3_vt1_0': EFFNET_DIR / "cam6_st3_vt1_0",

    'model_cam7_st3_vt1_0': EFFNET_DIR / "cam7_st3_vt1_0",
}

def production_shift_id(at=None):
    """ID ca theo ngay BAT DAU: D=07:30-19:30, N=19:30-07:30 hom sau."""
    at = at or datetime.now()
    shift_day = at.date()
    if at.time() < dt_time(7, 30):
        shift_day -= timedelta(days=1)
        shift_code = "N"
    elif at.time() < dt_time(19, 30):
        shift_code = "D"
    else:
        shift_code = "N"
    return f"{shift_day.isoformat()}_{shift_code}"


# ============================================================================
# PATCHCORE CONFIG
# Khai bao model PatchCore va checkpoint su dung model tai day.
# Vi chuong trinh PatchCore mau cung dang de model_paths rong, ban chi can dien
# dung duong dan model thuc te khi can dung.
#
# Vi du:
# PATCHCORE_MODEL_PATHS = {
#     "patch_cam2_vt2_d2": r"models/patchcore/cam2_vt2_d2",
# }
# PATCHCORE_POINT_MAP = {
#     (2, 2, 2): "patch_cam2_vt2_d2",   # (cam, vitri, POINT)
# }
# ============================================================================
PATCHCORE_MODEL_PATHS = {}
PATCHCORE_POINT_MAP = {}


def resize_keep_aspect(frame, target_w, target_h):
    """
    Resize anh vao dung khung (target_w x target_h) nhung GIU NGUYEN TI LE
    (khong keo/gian meo hinh) -- letterbox: anh duoc canh giua, phan thua
    quanh anh to den. Luon tra ve dung kich thuoc (target_h, target_w, 3).
    """
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


# ============================================================================
# CAC WIDGET GIAO DIEN (giu nguyen gan nhu file goc, bo pm_mode, nhan qua
# tham so stream_key de biet dang thuoc luong nao khi bam nut)
# ============================================================================

class ResultCheck(tk.Frame):
    """
    Da bo cot ben phai (RESULT / NG POINT / listNGbox) theo yeu cau -- ket
    qua OK/NG gio hien o StationInfor (cung hang voi Q'ty OK/NG). ResultCheck
    gio chi con lai 1 khung hien anh, chiem full khung cua no.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.grid(sticky="nsew")
        self.configure_grid()
        self.create_widgets()

    def configure_grid(self):
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def create_widgets(self):
        self.label_image_1 = tk.Label(
            self, text="SAN SANG", font=("Arial", 30),
            fg='blue', borderwidth=1, relief='solid')
        self.label_image_1.grid(row=0, column=0, sticky=tk.NSEW)


class StationInfor(tk.Frame):
    def __init__(self, parent, title_text):
        super().__init__(parent, bd=2, relief="groove")
        self.grid(sticky="nsew")
        self.columnconfigure(0, minsize=75, weight=1)
        self.columnconfigure(1, minsize=95, weight=1)
        self.columnconfigure(2, minsize=65, weight=1)
        self.columnconfigure(3, minsize=130, weight=1)
        self.columnconfigure(4, minsize=55, weight=1)
        self.columnconfigure(5, minsize=55, weight=1)
        self.columnconfigure(6, minsize=65, weight=1)
        self.columnconfigure(7, minsize=55, weight=1)
        self.rowconfigure(0, minsize=26, weight=1)
        self.rowconfigure(1, minsize=26, weight=1)

        LBL_FONT = ("Arial", 9)
        VAL_FONT = ("Arial", 10)
        TITLE_FONT = ("Arial", 10, "bold")

        self.label_1 = tk.Label(self, text="Unit:", font=LBL_FONT, fg='orange')
        self.label_1.grid(column=0, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_4 = tk.Label(self, text=title_text, font=TITLE_FONT, fg='black')
        self.label_4.grid(column=1, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        # self.label_2 = tk.Label(self, text="Check ID:", font=LBL_FONT, fg='orange')
        # self.label_2.grid(column=2, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        # self.label_5 = tk.Label(self, text="None", font=("Arial", 8))
        # self.label_5.grid(column=3, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_3 = tk.Label(self, text="Time check:", font=LBL_FONT, fg='orange')
        self.label_3.grid(column=0, row=1, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_6 = tk.Label(self, text="0", font=VAL_FONT)
        self.label_6.grid(column=1, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        # self.label_20 = tk.Label(self, text="Checkpoint:", font=LBL_FONT, fg='orange')
        # self.label_20.grid(column=2, row=1, sticky=tk.N + tk.S + tk.E + tk.W)
        # self.label_7 = tk.Label(self, text="None", font=VAL_FONT)
        # self.label_7.grid(column=3, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_8 = tk.Label(self, text="Q'ty OK", font=LBL_FONT, fg='orange')
        self.label_8.grid(column=2, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_11 = tk.Label(self, text="0", font=VAL_FONT)
        self.label_11.grid(column=2, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_9 = tk.Label(self, text="Q'ty NG", font=LBL_FONT, fg='red')
        self.label_9.grid(column=3, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_12 = tk.Label(self, text="0", font=VAL_FONT)
        self.label_12.grid(column=3, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_10 = tk.Label(self, text="Total", font=LBL_FONT, fg='orange')
        self.label_10.grid(column=4, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_13 = tk.Label(self, text="0", font=VAL_FONT)
        self.label_13.grid(column=4, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        # Ket qua OK/NG -- chuyen len day (cung hang StationInfor) theo yeu cau,
        # thay cho label1/label2 cu nam trong ResultCheck.
        self.label_14 = tk.Label(self, text="Result", font=("Arial", 9, "bold"),
                                 borderwidth=1, relief='solid', bg='yellow')
        self.label_14.grid(column=5, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_15 = tk.Label(self, text="NONE", font=VAL_FONT, bg='orange')
        self.label_15.grid(column=5, row=1, sticky=tk.N + tk.S + tk.E + tk.W)


class ButtonFrame(tk.Frame):
    """
    Khac file goc: thay vi 12 ham hienthiCAMx_VTy hardcode, ButtonFrame nhan
    'cam_buttons' = danh sach (label, cam, vitri) tuong ung so cam THAT SU
    cua luong nay (placeholder: xem build_streams() o Main_Application) va
    tu sinh nut. Bam nut -> hien anh processed gan nhat cua (cam, vitri) do.
    """

    def __init__(self, parent, app, stream_key, cam_buttons):
        super().__init__(parent, bd=5, relief="groove")
        self.grid()
        self.app = app
        self.stream_key = stream_key
        for i in range(max(len(cam_buttons), 1)):
            self.columnconfigure(i, minsize=10, weight=1, uniform="camcol")
        self.rowconfigure(0, minsize=10, weight=1)
        self.rowconfigure(1, minsize=10, weight=1)

        btn_style = {
            "fg": "yellow",
            "bg": "GREEN",
            "activebackground": "#27ae60",
            "activeforeground": "white",
            "width": 18,
            "height": 2,
            "bd": 2,
            "relief": "flat",
            "font": ("Times New Roman", 12, "bold"),
            "cursor": "hand2"
        }

        self.cam_buttons = cam_buttons
        self.btn_widgets = {}
        for col, (label, cam, vitri) in enumerate(cam_buttons):
            btn = tk.Button(self, text=label, command=lambda c=cam, v=vitri: self._show_cam(c, v), **btn_style)
            btn.grid(column=col, row=0, sticky=tk.NSEW, padx=3, pady=3)
            self.btn_widgets[(cam, vitri)] = btn

        self.btn_xem_ng = tk.Button(
            self, text="\U0001F4F7 XEM ANH NG", fg='white', bg='red',
            font=("Arial Bold", 13), width=15, height=1,
            command=self.hienthi_anh_ng
        )
        self.btn_xem_ng.grid(column=0, row=1, columnspan=max(len(cam_buttons), 1), sticky=tk.N + tk.S + tk.E + tk.W)

    def _show_cam(self, cam, vitri):
        stream = self.app.streams[self.stream_key]
        try:
            with stream.last_frame_lock:
                frame = stream.last_frame.get((cam, vitri))
            if frame is None:
                print(f"[{self.stream_key}] chua co anh cho CAM{cam}_VT{vitri}")
                return
            im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rs_im = resize_keep_aspect(im, PANEL_IMG_W, PANEL_IMG_H)
            ima = Image.fromarray(rs_im)
            new = ImageTk.PhotoImage(ima)
            stream.widgets["result_check"].label_image_1.configure(image=new, text='')
            stream.widgets["result_check"].label_image_1.image = new
            stream.last_display_imgtk = new
            stream.last_display_mode = "cam"
            stream.last_display_cam_vitri = (cam, vitri)
        except Exception:
            print(traceback.format_exc())

    def hienthi_anh_ng(self):
        stream = self.app.streams[self.stream_key]
        try:
            with stream.ng_frames_lock:
                ng_snapshot = dict(stream.ng_frames)

            if not ng_snapshot:
                stream.widgets["result_check"].label_image_1.configure(
                    image='', text="Khong co anh trong lan kiem tra nay",
                    font=("Arial", 30), fg='gray'
                )
                stream.last_display_mode = "text"
                return

            grid_img = self.app.build_ng_grid(ng_snapshot)
            if grid_img is None:
                return

            image = cv2.cvtColor(grid_img, cv2.COLOR_BGR2RGB)
            im_pil = Image.fromarray(image)
            imgtk = ImageTk.PhotoImage(image=im_pil)
            stream.widgets["result_check"].label_image_1.configure(image=imgtk, text='')
            stream.widgets["result_check"].label_image_1.imgtk = imgtk

            stream.last_display_imgtk = imgtk
            stream.last_ng_imgtk = imgtk
            stream.last_display_mode = "ng_grid"
        except Exception:
            print(traceback.format_exc())


import json


class InspectionStream:
    """
    Dong goi TOAN BO state + xu ly cua MOT luong kiem tra doc lap.
    Moi luong (A hoac B) la 1 instance rieng: executor rieng, queue rieng,
    bo dem OK/NG/Total rieng -- khong dung chung bat ky state nao voi
    luong con lai, de 2 luong chay song song ma khong tranh chap/cho nhau.
    """

    def __init__(self, app, key, title, stage1_cams, stage2_cams=None):
        self.app = app
        self.key = key  # 'A' hoac 'B'
        self.title = title
        self.stage1_cams = stage1_cams  # list cau hinh cam cho giai doan 1 (VT1)
        self.stage2_cams = stage2_cams or []  # list cau hinh cam cho giai doan 2 (VT2); rong = khong co giai doan 2
        self.has_stage2 = bool(self.stage2_cams)

        # ---- executor rieng cho luong nay ----
        self.executor = ThreadPoolExecutor(max_workers=10)
        self.executor_ai = ThreadPoolExecutor(max_workers=10)
        self.executor_save = ThreadPoolExecutor(max_workers=10)

        # ---- queue + futures rieng ----
        self.queue_xl_anh = queue.Queue()
        self.process_futures = []
        self.futures_lock = threading.Lock()

        self.queue_put_lock = threading.Lock()
        self.queue_put_count_stage1 = 0
        self.queue_put_count_stage2 = 0

        self.allow_put = False
        self.allow_put_lock = threading.Lock()

        # ---- ket qua NG rieng ----
        self.list_ng = []
        self.lable_ng = []
        self.ng_frames = {}
        self.ng_frames_lock = threading.Lock()
        self.ng_cam_keys = set()

        # ---- anh moi nhat theo (cam, vitri), dung cho nut xem cam ----
        self.last_frame = {}
        self.last_frame_lock = threading.Lock()

        # ---- bo dem OK/NG/Total rieng, luu file rieng theo luong ----
        self.qty_ok = 0
        self.qty_ng = 0
        self.qty_all = 0
        self.counter_file = f"sanluong_{self.key}.json"
        self.counter_lock = threading.RLock()
        self.shift_id = production_shift_id()
        self.shift_history = {}
        self._load_counter_file()

        self.step = 0  # 0 = ranh / cho trigger giai doan 1, 1 = xong giai doan1 cho trigger giai doan 2
        self.cycle_id = None
        # Ghi lai mode tai THOI DIEM bat dau chu ky de 1 chu ky khong the
        # bi tron mapping PM/RUN neu nguoi dung bam doi mode.
        self.cycle_mode = self.app.current_mode
        self.cycle_shift_id = self.shift_id
        self.dem = 0
        self._timer_running = False
        self._timer_generation = 0
        self._timer_started_at = None
        self.current_switch_idx = -1

        # DEV FORCE OK rieng cho tung luong. Chi co tac dung khi DEV_MODE = True.
        self.dev_force_ok = False

        # Cac ROI bi ep NG bang click trong DEV MODE.
        # Key = (cam, vitri, POINT). Tap nay KHONG bi clear giua cac lan check,
        # vi vay ROI da click se tiep tuc NG o cac chu ky sau cho den khi click lai.
        self.dev_forced_ng_points = set()
        # Cac ROI forced-NG da xuat hien trong chu ky hien tai. Dung de quyet dinh
        # ket qua cuoi OK/NG trong DEV MODE ma khong can chay AI.
        self.dev_cycle_forced_ng_seen = set()
        # Luu frame nen + bbox ROI de hit-test khi click tren anh hien thi.
        self.dev_base_frames = {}  # (cam, vitri) -> frame sau ORB, chua ve checkpoint
        self.dev_point_boxes = {}  # (cam, vitri) -> {POINT: (x, y, size)}
        self.last_display_cam_vitri = None

        # Chong trigger lap: tranh 0x02/0x04/0x06 den lien tiep lam chay trung stage.
        self.state_lock = threading.Lock()
        self.cycle_running = False
        self.stage2_running = False

        self.widgets = {}  # gan boi Main_Application.build_ui(): result_check/station_infor/button_frame
        self.last_display_imgtk = None
        self.last_ng_imgtk = None
        self.last_display_mode = None

    # ------------------------------------------------------------
    # Luu / doc bo dem OK-NG-Total rieng cho luong nay
    # ------------------------------------------------------------
    def _load_counter_file(self):
        with self.counter_lock:
            try:
                with open(self.counter_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.shift_history = data.get("history", {})
                saved_shift = data.get("shift_id")
                if saved_shift == self.shift_id:
                    self.qty_ok = int(data.get("ok", 0))
                    self.qty_ng = int(data.get("ng", 0))
                    self.qty_all = int(data.get("all", 0))
                else:
                    # File cu khong co shift_id: khong the biet thuoc ca nao,
                    # nen khong duoc mang san luong cu sang ca hien tai.
                    if saved_shift:
                        self.shift_history[saved_shift] = {
                            "ok": int(data.get("ok", 0)),
                            "ng": int(data.get("ng", 0)),
                            "all": int(data.get("all", 0)),
                        }
                    self.qty_ok = self.qty_ng = self.qty_all = 0
                    self._save_counter_file()
            except Exception:
                self.qty_ok = self.qty_ng = self.qty_all = 0
                self.shift_history = {}
                self._save_counter_file()

    def _save_counter_file(self):
        with self.counter_lock:
            try:
                data = {
                    "shift_id": self.shift_id,
                    "ok": self.qty_ok, "ng": self.qty_ng, "all": self.qty_all,
                    "history": self.shift_history,
                }
                # Ghi file tam va thay the de tranh JSON hong khi dang ghi.
                temp_file = self.counter_file + ".tmp"
                with open(temp_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4, ensure_ascii=False)
                os.replace(temp_file, self.counter_file)
            except Exception:
                print(traceback.format_exc())

    def ensure_current_shift(self):
        """Tu dong reset dung ca; an toan khi duoc goi tu nhieu thread."""
        actual_shift = production_shift_id()
        with self.counter_lock:
            if self.shift_id == actual_shift:
                return False
            self.shift_history[self.shift_id] = {
                "ok": self.qty_ok, "ng": self.qty_ng, "all": self.qty_all,
            }
            self.shift_id = actual_shift
            self.qty_ok = self.qty_ng = self.qty_all = 0
            self._save_counter_file()
            print(f"[{self.key}] CHUYEN CA -> {actual_shift}; reset OK/NG/Total")
            return True

    def record_production_result(self, is_ng, cycle_shift_id):
        """Chu ky qua gio giao ca van tinh vao dung ca BAT DAU kiem tra."""
        self.ensure_current_shift()
        with self.counter_lock:
            if cycle_shift_id == self.shift_id:
                if is_ng:
                    self.qty_ng += 1
                else:
                    self.qty_ok += 1
                self.qty_all += 1
            else:
                old = self.shift_history.setdefault(cycle_shift_id, {"ok": 0, "ng": 0, "all": 0})
                old["ng" if is_ng else "ok"] += 1
                old["all"] += 1
                print(f"[{self.key}] Ket qua chu ky cu duoc ghi vao ca {cycle_shift_id}")
            self._save_counter_file()
            return self.qty_ok, self.qty_ng, self.qty_all, self.shift_id

    def new_cycle_id(self):
        """Dinh danh 1 lan check, thay cho barcode: <ten_luong>_<timestamp>."""
        now = datetime.now()
        return f"{self.key}_{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}"

    # ------------------------------------------------------------
    # Bat dau 1 chu ky moi -- goi tu Main_Application.read_serial()
    # khi nhan trigger dau tien cua luong nay (0x02 luong A / 0x06 luong B)
    # ------------------------------------------------------------
    def start_stage1(self):
        try:
            with self.state_lock:
                if self.cycle_running:
                    print(f"[{self.key}] dang xu ly chu ky hien tai -> bo qua trigger stage1 lap")
                    return
                self.cycle_running = True
                self.stage2_running = False

            self.ensure_current_shift()
            self.cycle_id = self.new_cycle_id()
            self.cycle_shift_id = production_shift_id()
            self.cycle_mode = self.app.current_mode
            print(f"[{self.key}] Bat dau chu ky o {self.cycle_mode} MODE")
            self.step = 0
            self.list_ng.clear()
            self.lable_ng.clear()
            with self.ng_frames_lock:
                self.ng_frames.clear()
            self.ng_cam_keys.clear()
            # Chi reset cac ROI forced-NG da duoc xu ly trong CHU KY NAY.
            # Danh sach dev_forced_ng_points van duoc giu nguyen cho cac lan check sau.
            self.dev_cycle_forced_ng_seen.clear()
            with self.futures_lock:
                self.process_futures.clear()
            while not self.queue_xl_anh.empty():
                try:
                    self.queue_xl_anh.get_nowait()
                except Exception:
                    pass
            self.queue_put_count_stage1 = 0
            self.queue_put_count_stage2 = 0
            with self.allow_put_lock:
                self.allow_put = True
            self._start_timer()

            self.app.ui_queue.put({"stream": self.key, "type": "START CHECK", "cycle_id": self.cycle_id})

            self.executor_ai.submit(self._run_stage, self.stage1_cams, 1)
        except Exception:
            with self.state_lock:
                self.cycle_running = False
                self.stage2_running = False
            self._stop_timer()
            with self.allow_put_lock:
                self.allow_put = False
            print(traceback.format_exc())

    # ------------------------------------------------------------
    # Trigger giai doan 2 (chi luong co has_stage2, vd luong A khi nhan 0x04)
    # ------------------------------------------------------------
    def start_stage2(self):
        try:
            if not self.has_stage2:
                return

            with self.state_lock:
                if not self.cycle_running or self.step != 1:
                    print(f"[{self.key}] chua chup xong giai doan 1, bo qua trigger giai doan 2")
                    return
                if self.stage2_running:
                    print(f"[{self.key}] stage2 dang chay -> bo qua trigger stage2 lap")
                    return
                self.stage2_running = True

            self.executor_ai.submit(self._run_stage, self.stage2_cams, 2)
        except Exception:
            with self.state_lock:
                self.stage2_running = False
            print(traceback.format_exc())

    def _start_timer(self):
        """Bat bo dem moi. Moi chu ky co generation rieng de callback cu khong chay chen."""
        self.dem = 0
        self._timer_running = True
        self._timer_generation += 1
        generation = self._timer_generation
        self._timer_started_at = time.monotonic()

        # Tkinter callback se chay tren main loop. Generation giup vo hieu hoa
        # callback cua chu ky cu neu chu ky moi bat dau truoc khi callback cu het han.
        self.app.after(0, lambda g=generation: self._tick_timer(g))

    def _stop_timer(self):
        """Dung timer hien tai. Callback da hen se tu thoat nhờ _timer_running/generation."""
        self._timer_running = False
        self._timer_started_at = None

    def _tick_timer(self, generation):
        """Cap nhat thoi gian theo monotonic clock, khong cong don callback."""
        if not self._timer_running:
            return
        if generation != self._timer_generation:
            return
        if self._timer_started_at is None:
            return

        # Lay thoi gian thuc da troi qua thay vi dem += 1, nen du callback bi tre
        # thi bo dem van dung va khong the bi nhay 2s do callback trung.
        self.dem = int(time.monotonic() - self._timer_started_at)
        si = self.widgets.get("station_infor")
        if si is not None:
            si.label_6.configure(text=f"{self.dem} s")

        self.app.after(250, lambda g=generation: self._tick_timer(g))

    # ------------------------------------------------------------
    # Chup + xu ly AI cho 1 giai doan (danh sach cam chi dinh)
    # ------------------------------------------------------------
    def _run_stage(self, cams_config, vitri):
        try:
            n = len(cams_config)
            print(f"\n===== [{self.key}] STAGE vt{vitri} ({n} cam) =====")

            # Cho co cau/camera on dinh sau khi nhan tin hieu chup.
            # Dat delay o day de KHONG khoa luong doc Serial; A/B van doc lap.
            CAPTURE_DELAY = 1
            print(f"[{self.key}] Cho {CAPTURE_DELAY:.1f}s truoc khi chup VT{vitri}...")
            time.sleep(CAPTURE_DELAY)
            with self.queue_put_lock:
                if vitri == 1:
                    self.queue_put_count_stage1 = 0
                else:
                    self.queue_put_count_stage2 = 0

            futures = []
            for cfg in cams_config:
                futures.append(self.executor_ai.submit(
                    self.app.capture_and_process, self, cfg["cam"], vitri,
                    cfg["toado"], cfg["anh_goc"], cfg["orb_roi"], *(self.app.models[key] for key in cfg["model_keys"])
                ))
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                print(f"[{self.key}] vt{vitri} cam done {done}/{n}")

            t0 = time.time()
            while True:
                with self.queue_put_lock:
                    count = self.queue_put_count_stage1 if vitri == 1 else self.queue_put_count_stage2
                    if count >= n:
                        break
                if time.time() - t0 > 3:
                    print(f"[{self.key}] timeout wait vt{vitri} put")
                    break
                time.sleep(0.001)

            self._submit_ai_queue()

            if vitri == 1 and self.has_stage2:
                # Luong A - VT1:
                # Van can gui 0x31 de bao mach/may rang VT1 da chup xong
                # va co the chuyen sang VT2. Chua gui ket qua OK/NG o day.
                self.step = 1
                self.app.notify_capture_done(self, stage=1)
            else:
                # Day la stage CUOI cua chu ky:
                #   - Luong A: VT2
                #   - Luong B: VT1
                # KHONG gui capture-done 0x33 / 0x37 nua.
                # _finish_cycle() se doi tat ca AI xu ly xong, tong hop OK/NG
                # roi gui truc tiep 0x34/0x35 (A) hoac 0x38/0x39 (B).
                self._finish_cycle()
        except Exception:
            with self.state_lock:
                self.cycle_running = False
                self.stage2_running = False
            self.step = 0
            self._stop_timer()
            with self.allow_put_lock:
                self.allow_put = False
            print(traceback.format_exc())

    def _submit_ai_queue(self):
        while True:
            try:
                args = self.queue_xl_anh.get_nowait()
            except Empty:
                break
            future = self.executor.submit(self.app.process_image, self, *args)
            with self.futures_lock:
                self.process_futures.append(future)

    def _finish_cycle(self):
        t0 = time.time()
        while not self.queue_xl_anh.empty():
            if time.time() - t0 > 3:
                print(f"[{self.key}] timeout doi queue luc finish")
                break
            time.sleep(0.002)

        with self.futures_lock:
            futures = list(self.process_futures)
        for f in as_completed(futures):
            f.result()

        self.step = 0
        self._stop_timer()
        with self.allow_put_lock:
            self.allow_put = False
        # DEV FORCE OK: mac dinh moi diem la OK, NHUNG cac ROI da duoc click
        # vao dev_forced_ng_points se van tinh la NG. Danh sach nay ton tai qua
        # nhieu chu ky check cho den khi nguoi dung click lai de bo NG.
        force_dev_ok = DEV_MODE and self.dev_force_ok
        if force_dev_ok:
            is_ng = bool(self.dev_cycle_forced_ng_seen)
        else:
            is_ng = (len(self.list_ng) > 0)

        # PM MODE khong cong san luong production. RUN MODE moi cap nhat bo dem.
        if getattr(self, "cycle_mode", "PM") == "RUN":
            self.record_production_result(is_ng, self.cycle_shift_id)
        else:
            print(f"[{self.key}] PM MODE -> khong cong san luong production")

        with self.ng_frames_lock:
            frames_snapshot = dict(self.ng_frames)
        if is_ng:
            grid_img = self.app.build_ng_grid(frames_snapshot)
            if grid_img is not None:
                self.app.ui_queue.put({"stream": self.key, "type": "ng_grid", "frame": grid_img})

        result_text = "NG" if is_ng else "OK"
        self.app.ui_queue.put({"stream": self.key, "type": "final_result", "result": result_text})
        self.app.ui_queue.put({"stream": self.key, "type": "counter"})
        with self.futures_lock:
            self.process_futures.clear()

        # Bao ket qua cuoi cung ra Serial (0x34/0x35 luong A, 0x38/0x39 luong B)
        self.app.notify_final_result(self, is_ng)
        with self.state_lock:
            self.cycle_running = False
            self.stage2_running = False


class Main_Application(tk.Tk):
    # Chi con 0x31: bao luong A da chup xong VT1 de chuyen sang VT2.
    # KHONG gui 0x33 sau A-VT2 va KHONG gui 0x37 sau B-VT1.
    _CAPTURE_DONE_BYTES = {
        ('A', 1): b'\x31',
    }
    # Bang tra ma byte ket qua cuoi (OK, NG) theo tung luong
    _RESULT_BYTES = {
        'A': (b'\x34', b'\x35'),
        'B': (b'\x38', b'\x39'),  ###
    }

    def __init__(self):
        super().__init__()
        threading.Thread(target=cleanup_images, name="image-cleanup", daemon=True).start()
        self.title("AI_Subline_2_3")
        self.geometry('1200x900')
        self.grid()
        self.state("zoomed")
        # Chon PM/RUN theo cau hinh dau file.
        self.current_mode = "PM" if START_WITH_PM_MODE else "RUN"

        # Row 0 danh cho thanh chon PM/RUN; row 1 la hai panel A/B.
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

        self.camera_counter_lock = threading.Lock()
        self.pointcheck = 0
        self.total_points = 137
        self.ui_queue = queue.Queue()
        self.frame_lock = threading.Lock()
        self.latest_frames = {i: None for i in range(1, 9)}
        self.camera_running = True
        self.current_camera_errors = set()
        self.camera_popup_showing = False
        self.MAX_RECONNECT = 3
        cam_list = [1, 2, 3, 4, 5, 6, 7]
        self.cam_reconnect_attempts = {cam: 0 for cam in cam_list}
        self.cam_reconnect_failed = {cam: 0 for cam in cam_list}
        self.reconnect_waiting = {cam: False for cam in cam_list}

        self.CAM_LOCATION_REF = {
            "cam1": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(3)#USBMI(0)",  #
            "cam2": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(10)#USBMI(0)",  #
            "cam3": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(4)#USBMI(0)",  #
            "cam4": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(6)#USBMI(0)",  #
            "cam5": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(9)#USBMI(0)",  #
            "cam6": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(5)#USB(1)#USBMI(0)",  #
            "cam7": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(1)#USBMI(0)",  #
        }
        #
        self.map_cam()
        self.orb = cv2.ORB_create(500)

        # PatchCore dung PyTorch; giong chuong trinh tham chieu.
        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.init_all_cameras()
        self.trigger_lock = threading.Lock()
        self.reloading = self.stopping = self.restart_requested = False
        self.model_snapshot, self.models = self.prepare_models()
        self.Init_load_all_models_patchcore()
        self.Init_load_toado()
        self.Init_orb()
        self.Init_load_orb()

        self.ORB_ROI_cam1_st2_vt2 = [
            {"name": "Frame_1", "xywh": (79, 432, 511, 314)},
            {"name": "Frame_2", "xywh": (569, 150, 657, 390)},
            {"name": "Frame_2", "xywh": (1159, 101, 496, 568)}
        ]
        self.ORB_ROI_cam2_st2_vt1 = [
            {"name": "Frame_1", "xywh": (790, 275, 426, 286)}
        ]
        self.ORB_ROI_cam3_st2_vt1 = [
            {"name": "Frame_1", "xywh": (745, 360, 600, 447)},
            {"name": "Frame_2", "xywh": (879, 4, 239, 207)}

        ]
        self.ORB_ROI_cam4_st3_vt1 = [
            {"name": "Frame_1", "xywh": (605, 127, 513, 290)},
            {"name": "Frame_1", "xywh": (569, 598, 354, 288)}
        ]
        self.ORB_ROI_cam5_st3_vt1 = [
            {"name": "Frame_1", "xywh": (83, 63, 717, 666)},
            {"name": "Frame_2", "xywh": (665, 538, 500, 354)},
            {"name": "Frame_2", "xywh": (1000, 231, 515, 405)},
            {"name": "Frame_2", "xywh": (1524, 195, 335, 326)}
        ]
        self.ORB_ROI_cam6_st3_vt1 = [
            {"name": "Frame_1", "xywh": (711, 235, 485, 437)},
            {"name": "Frame_1", "xywh": (382, 634, 494, 331)}
        ]

        self.ORB_ROI_cam7_st3_vt1 = [
            {"name": "Frame_1", "xywh": (215, 594, 437, 333)},
            {"name": "Frame_1", "xywh": (679, 664, 449, 377)},
            {"name": "Frame_1", "xywh": (873, 197, 369, 386)}
        ]

        try:
            self.ser = serial.Serial(port='COM1', baudrate=9600, timeout=1, write_timeout=1)
        except serial.SerialException as e:
            print(f"Khong mo duoc COM1: {e}")
            self.ser = None
        self.serial_lock = threading.Lock()

        self.streams = {}
        self.build_streams()
        self.build_ui()

        self.executor_ui = None  # khong dung, giu cho ro (moi luong tu co executor rieng)
        self.after(20, self.ui_loop)
        self.after(1000, self._check_shift_timer)

    def _check_shift_timer(self):
        """Kiem tra giao ca dinh ky, ke ca khi khong co san pham."""
        try:
            for stream in self.streams.values():
                if stream.ensure_current_shift():
                    self.ui_queue.put({"stream": stream.key, "type": "counter"})
        except Exception:
            print(traceback.format_exc())
        finally:
            self.after(1000, self._check_shift_timer)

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

        cam_indices = [self.cam1, self.cam2, self.cam3,
                       self.cam4, self.cam5, self.cam6, self.cam7]

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(self.Init_camera, cam_indices))

        self.cap1, self.cap2, self.cap3, \
        self.cap4, self.cap5, self.cap6, self.cap7 = results
        print(results)

        # ✅ Kiểm tra ngay sau khi mở — camera nào None → báo popup ngay lập tức
        failed_cams = [cam_id for cam_id, cap in enumerate(results, start=1) if cap is None]
        if failed_cams:
            # Đẩy vào ui_queue để hiện popup từ main thread (an toàn với Tkinter)
            self.ui_queue.put({
                "type": "camera_startup_error",
                "cam_ids": failed_cams
            })

        # Chỉ tạo thread MỚI nếu chưa có thread đang chạy cho cam đó
        for idx, (cam_so, cap) in enumerate(zip([1, 2, 3, 4, 5, 6, 7], results)):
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
        for i in [1, 2, 3, 4, 5, 6, 7]:  # ← Sửa ở đây
            cap = getattr(self, f"cap{i}", None)
            if cap is not None:
                try:
                    cap.release()
                except:
                    pass
                setattr(self, f"cap{i}", None)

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

    def is_black_image(self, frame, threshold=25):  # Tăng lên 25
        if frame is None or frame.size == 0:
            return True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_value = np.mean(gray)
        # print(f"[DEBUG] CAM brightness = {mean_value:.1f}")   # Bật khi debug
        return mean_value < threshold

    def is_too_bright(self, frame, threshold=150):
        """Kiểm tra ảnh bị chói (quá sáng)"""
        if frame is None or frame.size == 0:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_value = np.mean(gray)
        return mean_value > threshold

    def show_camera_error(self, error_list):
        for err in error_list:
            self.current_camera_errors.add(err)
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
        self.cam1 = resolved.get("cam1", -1)
        self.cam2 = resolved.get("cam2", -1)
        self.cam3 = resolved.get("cam3", -1)
        self.cam4 = resolved.get("cam4", -1)
        self.cam5 = resolved.get("cam5", -1)
        self.cam6 = resolved.get("cam6", -1)
        self.cam7 = resolved.get("cam7", -1)
        print(f'{self.cam1},{self.cam2},{self.cam3},{self.cam4},{self.cam5},{self.cam6},{self.cam7}')

    def Init_orb(self):
        self.orb = cv2.ORB_create(nfeatures=500, fastThreshold=10, edgeThreshold=15)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def load_orrigin_image_orb(self, path):
        ref_img = cv2.imread(path)
        ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
        kp1, des1 = self.orb.detectAndCompute(ref_gray, None)
        return ref_img, kp1, des1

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

    def warmup_effnet(self, model, name, index, total):
        try:
            t0 = time.time()
            model.classify(np.zeros((model.size, model.size, 3), dtype=np.uint8))
            cost = round(time.time() - t0, 3)
            percent = int((index + 1) * 100 / total)
            print(f"[WARMUP] {name:12s} | {index + 1}/{total} | {percent}% | {cost}s")
        except Exception as e:
            raise RuntimeError(f"[WARMUP-ERROR] {name}: {e}") from e

    def load_coordinates(self, path):
        with open(path) as f:
            lines = f.readlines()
            return [json.loads(line.strip()) for line in lines]

    def load_model_patchcore(self, model_path):
        """Load PatchCore model theo cach cua chuong trinh tham chieu."""
        try:
            model = PatchCore(device=self.DEVICE)
            model.load(model_path)
            model.eval()
            return model
        except Exception as e:
            print(f"Load patchcore failed: {e}")
            return None

    def Init_load_all_models_patchcore(self):
        """
        Load tat ca PatchCore model trong PATCHCORE_MODEL_PATHS.
        Ten key se duoc gan thanh attribute cua Main_Application de
        PATCHCORE_POINT_MAP co the tra model theo (cam, vitri, POINT).
        """
        if not PATCHCORE_MODEL_PATHS:
            print("Init PatchCore: khong co model duoc cau hinh")
            return

        with ThreadPoolExecutor(max_workers=min(10, len(PATCHCORE_MODEL_PATHS))) as executor:
            futures = {
                key: executor.submit(self.load_model_patchcore, path)
                for key, path in PATCHCORE_MODEL_PATHS.items()
            }
            for key, future in futures.items():
                try:
                    model = future.result()
                    setattr(self, key, model if isinstance(model, PatchCore) else None)
                    print(f"{key} {'loaded ✅' if isinstance(model, PatchCore) else 'load FAILED'}")
                except Exception as e:
                    print(f"{key} ERROR: {e}")
                    setattr(self, key, None)

    def process_single_point(self, stream, frame, cam, vitri, point, zones, models):
        try:
            with self.camera_counter_lock:
                self.pointcheck += 1
            self.ui_queue.put({"stream": stream.key, "type": "progress",
                               "current": self.pointcheck, "total": self.total_points})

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

            stream.executor_save.submit(self.save_image, "crop_all", cam, crop_image_224, vitri, stream.cycle_id, point['POINT'])
            current_model, model_type = self.select_model(
                cam, vitri, point, models, mode=getattr(stream, "cycle_mode", self.current_mode)
            )
            if current_model is None:
                print("KHONG CO MODEL CHO CAM-POINT-vitri", cam, point["POINT"], vitri)
                return None

            if model_type == "effnet":
                try:
                    _name, _prob = current_model.classify(crop_image)
                except Exception as exc:
                    print(f"EffNet CAM{cam} VT{vitri} D{point['POINT']}: {exc}")
                    _name, _prob = "NG_AI_ERROR", 0.0
                print(f'cam{cam}_D{point["POINT"]}_acc={_prob}')
                return (point, crop_image_224, _name, _prob, vitri, newbox, model_type)

            elif model_type == "patchcore":
                if current_model is None or getattr(current_model, "memory_bank", None) is None:
                    print(f"PatchCore chua load: CAM{cam} VT{vitri} D{point['POINT']}")
                    return None

                img_cvt = cv2.cvtColor(crop_image_224, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_cvt)
                img_tensor = self.transform(img_pil).unsqueeze(0).to(self.DEVICE)
                score, anomaly_map = current_model.predict(img_tensor)

                # PatchCore trong chuong trinh tham chieu: score > THRESHOLD => NG.
                # Chuyen score ve float de tranh loi khi model tra numpy/tensor.
                if isinstance(score, torch.Tensor):
                    score = float(score.detach().cpu().reshape(-1)[0].item())
                else:
                    score_arr = np.asarray(score).reshape(-1)
                    score = float(score_arr[0])

                print(f'[PATCHCORE] cam{cam}_P{point["POINT"]} score={score:.6f}')
                _name = "NG" if score > point['THRESHOLD'] else "OK"
                _prob = score if _name == "NG" else 1.0 - score
                return (point, crop_image_224, _name, _prob, vitri, newbox, model_type)

        except Exception as e:
            print(f"Point {point['POINT']} error: {e}")
            return None

    def print_running_threads(self):
        threads = threading.enumerate()
        print(f"🧵 Số luồng đang chạy: {len(threads)}")

    def select_model(self, cam, vitri, point, models, mode=None):
        """
        Dieu phoi mapping model/checkpoint theo mode.
        PM va RUN co 2 ham mapping HOAN TOAN RIENG de de sua danh sach POINT.
        """
        active_mode = (mode or self.current_mode or "PM").upper()
        if active_mode == "PM":
            return self.select_model_pm(cam, vitri, point, models)
        return self.select_model_run(cam, vitri, point, models)

    def select_model_pm(self, cam, vitri, point, models):
        current_model = None
        model_type = None
        print('che do PM')

        def _get_model(index):
            """Lay model theo index; neu config chi co 1 model thi fallback model[0]."""
            if not models:
                return None
            if 0 <= index < len(models) and models[index] is not None:
                return models[index]
            if models[0] is not None:
                print(
                    f"[MODEL WARNING] CAM{cam} VT{vitri} D{point.get('POINT')} "
                    f"can models[{index}] nhung chi co {len(models)} model -> fallback models[0]"
                )
                return models[0]
            return None

        # PatchCore co uu tien cao hon mapping EffNet. Neu checkpoint co trong
        # PATCHCORE_POINT_MAP thi dung model PatchCore da load cho checkpoint do.
        patchcore_key = PATCHCORE_POINT_MAP.get((cam, vitri, point.get("POINT")))
        if patchcore_key:
            patchcore_model = getattr(self, patchcore_key, None)
            if patchcore_model is None:
                print(
                    f"[PATCHCORE WARNING] Chua load model '{patchcore_key}' cho "
                    f"CAM{cam} VT{vitri} D{point.get('POINT')}"
                )
                return None, None
            return patchcore_model, 'patchcore'

        # ================================================================
        # PM MODE - CHINH DANH SACH POINT PM TAI DAY (DOC LAP VOI RUN)
        # Vi du: if point["POINT"] in [0, 1, 2, 4]:
        # Ban co the doi danh sach nay ma KHONG anh huong RUN MODE.
        # ================================================================
        if vitri == 1:
            try:
                if cam == 2:
                    if point["POINT"] in [1]:
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 3:
                    if point["POINT"] in [1, 2, 3]:
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 4:
                    if point["POINT"] in [3, 4]:  # 1, 2
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 5:
                    if point["POINT"] in [2, 3, 4, 6]:
                        current_model, model_type = _get_model(0), 'effnet'
                    elif point["POINT"] in [1, 5, 7, 8, 9]:
                        current_model, model_type = _get_model(1), 'effnet'

                elif cam == 6:
                    if point["POINT"] in [1, 2, 3, 4]:
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 7:
                    if point["POINT"] in [1, 3, 4, 6]:
                        current_model, model_type = _get_model(0), 'effnet'
            except Exception:
                print(traceback.format_exc())
        elif vitri == 2:
            if cam == 1:
                if point["POINT"] in [1, 2, 4, 8]:
                    current_model, model_type = _get_model(0), 'effnet'
                elif point["POINT"] in [3, 5, 6, 7]:
                    current_model, model_type = _get_model(1), 'effnet'

        return current_model, model_type

    def select_model_run(self, cam, vitri, point, models):
        current_model = None
        model_type = None
        print('che do RUN')

        def _get_model(index):
            """Lay model theo index; neu config chi co 1 model thi fallback model[0]."""
            if not models:
                return None
            if 0 <= index < len(models) and models[index] is not None:
                return models[index]
            if models[0] is not None:
                print(
                    f"[MODEL WARNING] CAM{cam} VT{vitri} D{point.get('POINT')} "
                    f"can models[{index}] nhung chi co {len(models)} model -> fallback models[0]"
                )
                return models[0]
            return None

        # PatchCore co uu tien cao hon mapping EffNet. Neu checkpoint co trong
        # PATCHCORE_POINT_MAP thi dung model PatchCore da load cho checkpoint do.
        patchcore_key = PATCHCORE_POINT_MAP.get((cam, vitri, point.get("POINT")))
        if patchcore_key:
            patchcore_model = getattr(self, patchcore_key, None)
            if patchcore_model is None:
                print(
                    f"[PATCHCORE WARNING] Chua load model '{patchcore_key}' cho "
                    f"CAM{cam} VT{vitri} D{point.get('POINT')}"
                )
                return None, None
            return patchcore_model, 'patchcore'

        # ================================================================
        # RUN MODE - CHINH DANH SACH POINT PRODUCTION TAI DAY
        # Vi du: if point["POINT"] in [0, 1, 2, 4]:
        # ================================================================
        if vitri == 1:
            try:
                if cam == 2:
                    if point["POINT"] in [1]:
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 3:
                    if point["POINT"] in [1, 2, 3]:
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 4:
                    if point["POINT"] in [3, 4, 5]:  # 1, 2
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 5:
                    if point["POINT"] in [2, 3, 4, 6]:
                        current_model, model_type = _get_model(0), 'effnet'
                    elif point["POINT"] in [1, 5, 7, 8, 9]:
                        current_model, model_type = _get_model(1), 'effnet'

                elif cam == 6:
                    if point["POINT"] in [1, 2, 3, 4]:
                        current_model, model_type = _get_model(0), 'effnet'

                elif cam == 7:
                    if point["POINT"] in [1, 8, 3, 4, 6]:
                        current_model, model_type = _get_model(0), 'effnet'
            except Exception:
                print(traceback.format_exc())
        elif vitri == 2:
            if cam == 1:
                if point["POINT"] in [1, 2, 4, 8]:
                    current_model, model_type = _get_model(0), 'effnet'
                elif point["POINT"] in [3, 6, 7]:
                    current_model, model_type = _get_model(1), 'effnet'

        return current_model, model_type

    # ---- Init_load_orb ----
    def Init_load_orb(self):
        try:
            paths = {
                "cam1_st2_vt2": r"orb/cam1_st2_vt2.png",
                "cam2_st2_vt1": r"orb/cam2_st2_vt1.png",
                "cam3_st2_vt1": r"orb/cam3_st2_vt1.png",

                "cam4_st3_vt1": r"orb/cam4_st3_vt1.png",
                "cam5_st3_vt1": r"orb/cam5_st3_vt1.png",
                "cam6_st3_vt1": r"orb/cam6_st3_vt1.png",
                "cam7_st3_vt1": r"orb/cam7_st3_vt1.png",
            }
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {name: executor.submit(self.load_orrigin_image_orb, path) for name, path in paths.items()}
                for name, future in futures.items():
                    img, kp, des = future.result()
                    setattr(self, f"anh_goc_{name}", img)
                    setattr(self, f"kp_{name}", kp)
                    setattr(self, f"des_{name}", des)
        except Exception:
            print(traceback.format_exc())

    # ---- Init_load_toado ----
    def Init_load_toado(self):
        try:
            paths = {
                "cam1_st2_vt2": r"point_config/cam1_st2_vt2.txt",
                "cam2_st2_vt1": r"point_config/cam2_st2_vt1.txt",
                "cam3_st2_vt1": r"point_config/cam3_st2_vt1.txt",

                "cam4_st3_vt1": r"point_config/cam4_st3_vt1.txt",
                "cam5_st3_vt1": r"point_config/cam5_st3_vt1.txt",
                "cam6_st3_vt1": r"point_config/cam6_st3_vt1.txt",
                "cam7_st3_vt1": r"point_config/cam7_st3_vt1.txt",
            }
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {
                    name: executor.submit(
                        self.load_coordinates,
                        path
                    )
                    for name, path in paths.items()
                }
                for name, future in futures.items():
                    toado = future.result()
                    setattr(self, f"toado_{name}", toado)
                    print(f"toado_{name} loaded ✅")
            print("Init tọa độ OK ✅")

        except Exception:
            print(traceback.format_exc())

    def prepare_models(self):
        """Never give OpenVINO a path in the operator's update directory."""
        snapshot = tempfile.TemporaryDirectory(prefix="subline_", ignore_cleanup_errors=True)
        try:
            copies = {}
            for key, source in OPENVINO_PATHS.items():
                dest = Path(snapshot.name) / Path(source).name
                shutil.copytree(source, dest)
                copies[key] = str(dest)
            core = ov.Core()
            core.set_property({"ENABLE_MMAP": False})
            models = {key: OpenVinoClassifier(Path(path) / "model.xml", core)
                      for key, path in copies.items()}
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [pool.submit(self.warmup_effnet, model, key, i, len(models))
                         for i, (key, model) in enumerate(models.items())]
                for task in as_completed(tasks):
                    task.result()
            return snapshot, models
        except Exception:
            snapshot.cleanup()
            raise

    def reload_models(self):
        if self.reloading or self.stopping:
            return
        self.reloading = True

        def prepare():
            try:
                result = self.prepare_models()
            except Exception as exc:
                self.ui_queue.put({"type": "reload_error", "error": str(exc)})
            else:
                self.ui_queue.put({"type": "models_ready", "bundle": result})

        threading.Thread(target=prepare, name="reload-openvino", daemon=True).start()

    def install_models(self, bundle):
        # Do not block Tk while the serial thread schedules callbacks.
        if self.stopping:
            return
        if self.trigger_lock.acquire(blocking=False):
            try:
                if not any(stream.cycle_running for stream in self.streams.values()):
                    old = self.model_snapshot, self.models
                    self.model_snapshot, self.models = bundle
                    self.reloading = False
            finally:
                self.trigger_lock.release()
        if self.reloading:
            self.after(200, self.install_models, bundle)
        else:
            threading.Thread(target=self.release_models, args=old, daemon=True).start()
            messagebox.showinfo("Hệ thống", "Đã nạp lại model OpenVINO.", parent=self)

    @staticmethod
    def release_models(snapshot, models):
        # Drop predictor references before removing memory-mapped files on Windows.
        models.clear()
        gc.collect()
        snapshot.cleanup()

    def reload_program(self):
        if self.stopping or self.reloading:
            return
        try:
            compile(Path(__file__).read_bytes(), __file__, "exec")
        except (OSError, SyntaxError, ValueError) as exc:
            messagebox.showerror("Không thể nạp chương trình", str(exc), parent=self)
            return
        if self.trigger_lock.acquire(blocking=False):
            try:
                if not any(stream.cycle_running for stream in self.streams.values()):
                    self.stopping = self.restart_requested = True
            finally:
                self.trigger_lock.release()
        if self.restart_requested:
            self.on_closing()
        else:
            messagebox.showwarning("Hệ thống", "Hãy đợi cả hai luồng kết thúc chu kỳ.", parent=self)


    def build_ng_grid(self, ng_frames_dict):
        """
        Ghép tất cả processed_frame của camera NG thành 1 ảnh.
        - 1 camera NG  → hiển thị full kích thước label (1000x528), không chia ô
        - 2+ camera NG → grid 2 cột, mỗi ô có viền đỏ + label tên camera
        Kết quả luôn trả về ảnh BGR kích thước (1000x528) khớp label_image_1.
        """
        OUTPUT_W, OUTPUT_H = PANEL_IMG_W, PANEL_IMG_H  # khop khung anh moi luong (man hinh da chia doi)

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
            full = resize_keep_aspect(frame, OUTPUT_W, OUTPUT_H)  # giu ti le, khong keo meo
            # Viền đỏ mỏng quanh toàn ảnh
            cv2.rectangle(full, (0, 0), (OUTPUT_W - 1, OUTPUT_H - 1), (0, 0, 255), 4)
            _draw_label(full, cam_label)
            return full

        # ── TRƯỜNG HỢP 2+ CAM NG: chia GẦN VUÔNG theo căn bậc 2 số ảnh, không
        # cố định 2 cột nữa -- nhiều ảnh NG sẽ tự thêm cột thay vì kéo dài
        # xuống nhiều hàng khó nhìn (n=5->3x2, n=9->3x3, n=16->4x4...).
        COLS = int(np.ceil(np.sqrt(n)))
        rows = (n + COLS - 1) // COLS
        CELL_W = OUTPUT_W // COLS
        CELL_H = OUTPUT_H // rows

        grid = np.zeros((rows * CELL_H, COLS * CELL_W, 3), dtype=np.uint8)

        for idx, (cam_label, frame) in enumerate(items):
            row_idx = idx // COLS
            col_idx = idx % COLS
            x0 = col_idx * CELL_W
            y0 = row_idx * CELL_H

            cell = resize_keep_aspect(frame, CELL_W, CELL_H)  # giu ti le trong tung o
            cv2.rectangle(cell, (0, 0), (CELL_W - 1, CELL_H - 1), (0, 0, 255), 3)
            _draw_label(cell, cam_label)
            grid[y0:y0 + CELL_H, x0:x0 + CELL_W] = cell

        # Resize về đúng OUTPUT để khớp label (phòng trường hợp lẻ pixel) --
        # kich thuoc grid da la boi so cua CELL_W/H nen khong bi meo dang ke.
        final = cv2.resize(grid, (OUTPUT_W, OUTPUT_H), interpolation=cv2.INTER_AREA)
        return final

    # ------------------------------------------------------------
    # KHOI TAO 2 LUONG -- PLACEHOLDER, BAN SUA LAI CHO DUNG PHAN CUNG THAT
    # ------------------------------------------------------------
    def build_streams(self):
        cam1_st2_vt2 = dict(cam=1, toado=self.toado_cam1_st2_vt2, anh_goc=self.anh_goc_cam1_st2_vt2,
                            orb_roi=self.ORB_ROI_cam1_st2_vt2,
                            model_keys=("model_cam1_st2_vt2_0", "model_cam1_st2_vt2_1"))

        cam2_st2_vt1 = dict(cam=2, toado=self.toado_cam2_st2_vt1, anh_goc=self.anh_goc_cam2_st2_vt1,
                            orb_roi=self.ORB_ROI_cam2_st2_vt1,
                            model_keys=("model_cam2_st2_vt1_0",))

        cam3_st2_vt1 = dict(cam=3, toado=self.toado_cam3_st2_vt1, anh_goc=self.anh_goc_cam3_st2_vt1,
                            orb_roi=self.ORB_ROI_cam3_st2_vt1,
                            model_keys=("model_cam3_st2_vt1_0",))

        cam4_st3_vt1 = dict(cam=4, toado=self.toado_cam4_st3_vt1, anh_goc=self.anh_goc_cam4_st3_vt1,
                            orb_roi=self.ORB_ROI_cam4_st3_vt1,
                            model_keys=("model_cam4_st3_vt1_0",))

        cam5_st3_vt1 = dict(cam=5, toado=self.toado_cam5_st3_vt1, anh_goc=self.anh_goc_cam5_st3_vt1,
                            orb_roi=self.ORB_ROI_cam5_st3_vt1,
                            model_keys=("model_cam5_st3_vt1_0", "model_cam5_st3_vt1_1"))

        cam6_st3_vt1 = dict(cam=6, toado=self.toado_cam6_st3_vt1, anh_goc=self.anh_goc_cam6_st3_vt1,
                            orb_roi=self.ORB_ROI_cam6_st3_vt1,
                            model_keys=("model_cam6_st3_vt1_0",))

        cam7_st3_vt1 = dict(cam=7, toado=self.toado_cam7_st3_vt1, anh_goc=self.anh_goc_cam7_st3_vt1,
                            orb_roi=self.ORB_ROI_cam7_st3_vt1,
                            model_keys=("model_cam7_st3_vt1_0",))

        # Luong A: 3 camera vat ly, 2 giai doan (VT1 = CAM1 + CAM7, VT2 = CAM2)
        self.streams['A'] = InspectionStream(
            self, 'A', 'ST2',
            stage1_cams=[cam2_st2_vt1, cam3_st2_vt1], stage2_cams=[cam1_st2_vt2]
        )
        # Luong B: 5 camera, 1 giai doan duy nhat (CAM3, CAM4, CAM5, CAM6, CAM8)
        self.streams['B'] = InspectionStream(
            self, 'B', 'ST3',
            stage1_cams=[cam4_st3_vt1, cam5_st3_vt1, cam6_st3_vt1, cam7_st3_vt1]
        )

    # ------------------------------------------------------------
    # DEV MODE -- double-click title de FORCE OK rieng tung luong
    # ------------------------------------------------------------
    def toggle_dev_force_ok(self, stream_key):
        if not DEV_MODE:
            return

        stream = self.streams.get(stream_key)
        if stream is None:
            return

        stream.dev_force_ok = not stream.dev_force_ok
        si = stream.widgets.get("station_infor")
        bf = stream.widgets.get("button_frame")

        if stream.dev_force_ok:
            # Xoa ket qua NG da co trong chu ky hien tai de FORCE OK co hieu luc ngay.
            # GUI co tinh KHONG hien bat ky dau hieu nao cua DEV MODE.
            stream.list_ng.clear()
            stream.lable_ng.clear()
            with stream.ng_frames_lock:
                stream.ng_frames.clear()
            stream.ng_cam_keys.clear()

            if bf is not None:
                for btn in bf.btn_widgets.values():
                    btn.config(bg="GREEN", fg="yellow")
        else:
            # Khong thay doi title / Result khi tat DEV FORCE OK.
            # Giao dien luon giong che do production binh thuong.
            pass

    def _draw_all_points_dev_ok(self, stream, frame, toado, zones, cam, vitri, models, update_cycle_state=True):
        """
        Ve checkpoint trong DEV FORCE OK.
        - Mac dinh: xanh/OK.
        - ROI da click: do/NG.
        - Luu bbox theo toa do frame goc de hit-test khi click.
        Tra ve True neu camera hien tai co it nhat mot ROI forced-NG.
        """
        h, w = frame.shape[:2]
        boxes = {}
        forced_in_this_cam = set()

        for point in toado:
            try:
                # DEV MODE van ton trong ca PM va RUN, nhung chi ve/force cac
                # checkpoint dang duoc chon trong mapping cua mode hien tai.
                active_model, _active_type = self.select_model(
                    cam, vitri, point, models, mode=getattr(stream, "cycle_mode", self.current_mode)
                )
                if active_model is None:
                    continue

                point_id = int(point["POINT"])
                cx = point["X"] + point["SIZE"] / 2
                cy = point["Y"] + point["SIZE"] / 2
                dx, dy = 0.0, 0.0

                for z in zones:
                    zx, zy, zw, zh = z["xywh"]
                    if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                        dx, dy = z.get("dxdy", (0.0, 0.0))
                        break

                size = int(point["SIZE"])
                x_new = int(point["X"] + dx)
                y_new = int(point["Y"] + dy)
                x_new = max(0, min(x_new, max(0, w - size)))
                y_new = max(0, min(y_new, max(0, h - size)))
                boxes[point_id] = (x_new, y_new, size)

                key = (cam, vitri, point_id)
                is_forced_ng = key in stream.dev_forced_ng_points
                if is_forced_ng:
                    forced_in_this_cam.add(key)
                    color = (0, 0, 255)
                else:
                    color = (0, 255, 0)

                cv2.rectangle(
                    frame,
                    (x_new, y_new),
                    (x_new + size, y_new + size),
                    color,
                    5
                )
                cv2.putText(
                    frame,
                    f"D_{point_id}",
                    (x_new, max(30, y_new - 10)),
                    cv2.FONT_HERSHEY_COMPLEX,
                    1,
                    color,
                    2
                )
            except Exception:
                pass

        stream.dev_point_boxes[(cam, vitri)] = boxes

        # Chi cap nhat trang thai chu ky neu dang check. Click sau khi chu ky da
        # ket thuc chi thay doi cau hinh cho lan check tiep theo, khong sua nguoc
        # ket qua/san luong cua chu ky da hoan tat.
        if update_cycle_state and stream.cycle_running:
            stream.dev_cycle_forced_ng_seen = {
                k for k in stream.dev_cycle_forced_ng_seen
                if not (k[0] == cam and k[1] == vitri)
            }
            stream.dev_cycle_forced_ng_seen.update(forced_in_this_cam)

        return bool(forced_in_this_cam)

    def _dev_render_current_cam(self, stream, cam, vitri, update_cycle_state=False):
        """Render lai camera dang xem ngay sau khi click ROI."""
        base = stream.dev_base_frames.get((cam, vitri))
        if base is None:
            return None, False

        frame = base.copy()
        # Bbox da duoc tinh tu lan process gan nhat. Khi render lai, khong can
        # tinh ORB lan nua: dung bbox da cache de ve nhanh va dung vi tri.
        boxes = stream.dev_point_boxes.get((cam, vitri), {})
        forced_in_this_cam = set()
        for point_id, (x, y, size) in boxes.items():
            key = (cam, vitri, int(point_id))
            is_forced_ng = key in stream.dev_forced_ng_points
            color = (0, 0, 255) if is_forced_ng else (0, 255, 0)
            if is_forced_ng:
                forced_in_this_cam.add(key)
            cv2.rectangle(frame, (x, y), (x + size, y + size), color, 5)
            cv2.putText(
                frame, f"D_{point_id}", (x, max(30, y - 10)),
                cv2.FONT_HERSHEY_COMPLEX, 1, color, 2
            )

        if update_cycle_state and stream.cycle_running:
            stream.dev_cycle_forced_ng_seen = {
                k for k in stream.dev_cycle_forced_ng_seen
                if not (k[0] == cam and k[1] == vitri)
            }
            stream.dev_cycle_forced_ng_seen.update(forced_in_this_cam)

        return frame, bool(forced_in_this_cam)

    def handle_dev_roi_click(self, event, stream_key):
        """
        Click ROI trong DEV FORCE OK de toggle NG/OK.
        Lua chon duoc giu cho tat ca cac chu ky check sau trong phien chay app.
        """
        if not DEV_MODE:
            return
        stream = self.streams.get(stream_key)
        if stream is None or not stream.dev_force_ok:
            return
        if stream.last_display_mode != "cam" or stream.last_display_cam_vitri is None:
            return

        cam, vitri = stream.last_display_cam_vitri
        boxes = stream.dev_point_boxes.get((cam, vitri), {})
        base = stream.dev_base_frames.get((cam, vitri))
        if not boxes or base is None:
            return

        label = stream.widgets["result_check"].label_image_1
        widget_w = max(1, label.winfo_width())
        widget_h = max(1, label.winfo_height())

        # PhotoImage luon la PANEL_IMG_W x PANEL_IMG_H va Label neo giua.
        panel_left = (widget_w - PANEL_IMG_W) / 2.0
        panel_top = (widget_h - PANEL_IMG_H) / 2.0
        px = event.x - panel_left
        py = event.y - panel_top
        if px < 0 or py < 0 or px >= PANEL_IMG_W or py >= PANEL_IMG_H:
            return

        h, w = base.shape[:2]
        scale = min(PANEL_IMG_W / w, PANEL_IMG_H / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        x_off = (PANEL_IMG_W - new_w) / 2.0
        y_off = (PANEL_IMG_H - new_h) / 2.0

        if px < x_off or py < y_off or px >= x_off + new_w or py >= y_off + new_h:
            return

        ox = (px - x_off) / scale
        oy = (py - y_off) / scale

        hits = []
        for point_id, (x, y, size) in boxes.items():
            if x <= ox <= x + size and y <= oy <= y + size:
                cx = x + size / 2.0
                cy = y + size / 2.0
                dist2 = (ox - cx) ** 2 + (oy - cy) ** 2
                hits.append((dist2, int(point_id)))

        if not hits:
            return

        # Neu ROI chong len nhau, chon ROI co tam gan diem click nhat.
        hits.sort(key=lambda item: item[0])
        point_id = hits[0][1]
        key = (cam, vitri, point_id)

        if key in stream.dev_forced_ng_points:
            stream.dev_forced_ng_points.remove(key)
        else:
            stream.dev_forced_ng_points.add(key)

        frame, cam_has_ng = self._dev_render_current_cam(
            stream, cam, vitri, update_cycle_state=True
        )
        if frame is None:
            return

        with stream.last_frame_lock:
            stream.last_frame[(cam, vitri)] = frame.copy()

        cam_key = f"CAM{cam}_VT{vitri}"
        with stream.ng_frames_lock:
            if cam_has_ng:
                stream.ng_frames[cam_key] = frame.copy()
            else:
                stream.ng_frames.pop(cam_key, None)
        if cam_has_ng:
            stream.ng_cam_keys.add(cam_key)
        else:
            stream.ng_cam_keys.discard(cam_key)

        resized = resize_keep_aspect(frame, PANEL_IMG_W, PANEL_IMG_H)
        self.update_image(stream, resized)
        stream.last_display_cam_vitri = (cam, vitri)

    # ------------------------------------------------------------
    # PM / RUN MODE
    # ------------------------------------------------------------
    def switch_operation_mode(self, mode):
        """Chuyen PM/RUN bang nut. Khong cho doi mode giua mot chu ky dang check."""
        mode = str(mode).upper()
        if mode not in ("PM", "RUN"):
            return

        busy = [s.key for s in self.streams.values() if s.cycle_running]
        if busy:
            messagebox.showwarning(
                "DANG KIEM TRA",
                "Khong the doi PM/RUN khi dang co chu ky xu ly.\n"
                f"Luong dang chay: {', '.join(busy)}"
            )
            return

        self.current_mode = mode
        self._refresh_mode_ui()

        # Reset chi phan hien thi cua chu ky cu; KHONG xoa danh sach DEV forced-NG.
        for stream in self.streams.values():
            stream.cycle_mode = mode
            stream.list_ng.clear()
            stream.lable_ng.clear()
            stream.dev_cycle_forced_ng_seen.clear()
            with stream.ng_frames_lock:
                stream.ng_frames.clear()
            stream.ng_cam_keys.clear()

            si = stream.widgets.get("station_infor")
            rc = stream.widgets.get("result_check")
            bf = stream.widgets.get("button_frame")
            if si is not None:
                si.label_15.configure(text="NONE", bg="orange", fg="white")
            if rc is not None:
                rc.label_image_1.configure(
                    image="", text=f"{mode} MODE - SAN SANG", font=("Arial", 30), fg="blue"
                )
                rc.label_image_1.image = None
            if bf is not None:
                for btn in bf.btn_widgets.values():
                    btn.config(bg="GREEN", fg="yellow")

        print(f"[MODE] Chuyen sang {mode} MODE")

    def _refresh_mode_ui(self):
        if not hasattr(self, "btn_pm_mode"):
            return
        is_pm = self.current_mode == "PM"
        self.btn_pm_mode.config(
            bg="#1976D2" if is_pm else "#D9D9D9",
            fg="white" if is_pm else "black",
            relief="sunken" if is_pm else "raised"
        )
        self.btn_run_mode.config(
            bg="#2E7D32" if not is_pm else "#D9D9D9",
            fg="white" if not is_pm else "black",
            relief="sunken" if not is_pm else "raised"
        )
        self.mode_status_label.config(
            text=f"CURRENT MODE: {self.current_mode}",
            fg="#1565C0" if is_pm else "#1B5E20"
        )
        self.title(f"AI_Subline_2_3 - {self.current_mode} MODE")

    # ------------------------------------------------------------
    # GIAO DIEN CHIA DOI MAN HINH -- khong con tab nua, 2 luong hien
    # dong thoi canh nhau: TRAI = Luong B, PHAI = Luong A.
    # ------------------------------------------------------------
    def build_system_menu(self):
        bar = tk.Menu(self, tearoff=False)
        menu = tk.Menu(bar, tearoff=False, postcommand=self.refresh_system_menu)
        menu.add_command(label="Reload model", command=self.reload_models)
        menu.add_command(label="Reload chương trình", command=self.confirm_restart)
        bar.add_cascade(label="Hệ thống", menu=menu, underline=0)
        self.system_menu = menu
        self.configure(menu=bar)

    def refresh_system_menu(self):
        busy = self.reloading or self.stopping
        running = any(stream.cycle_running for stream in self.streams.values())
        self.system_menu.entryconfigure(
            0, state="disabled" if busy else "normal",
            label="Đang nạp model…" if self.reloading else "Reload model")
        self.system_menu.entryconfigure(
            1, state="disabled" if busy or running else "normal")

    def confirm_restart(self):
        if messagebox.askyesno(
                "Reload chương trình",
                "Khởi động lại chương trình và kết nối lại camera, cổng COM?",
                parent=self, default="no"):
            self.reload_program()

    def build_ui(self):
        self.build_system_menu()
        self.columnconfigure(0, weight=1, uniform="half")  # cot trai
        self.columnconfigure(1, weight=1, uniform="half")  # cot phai

        # Thanh chon mode dung chung cho toan bo chuong trinh.
        mode_bar = tk.Frame(self, bd=2, relief="groove")
        mode_bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        mode_bar.columnconfigure(0, weight=1)
        mode_bar.columnconfigure(1, weight=1)
        mode_bar.columnconfigure(2, weight=2)

        self.btn_pm_mode = tk.Button(
            mode_bar, text="PM MODE", font=("Arial", 14, "bold"),
            command=lambda: self.switch_operation_mode("PM")
        )
        self.btn_pm_mode.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        self.btn_run_mode = tk.Button(
            mode_bar, text="RUN MODE", font=("Arial", 14, "bold"),
            command=lambda: self.switch_operation_mode("RUN")
        )
        self.btn_run_mode.grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        self.mode_status_label = tk.Label(
            mode_bar, text=f"CURRENT MODE: {self.current_mode}", font=("Arial", 14, "bold")
        )
        self.mode_status_label.grid(row=0, column=2, sticky="ew", padx=8, pady=5)

        panel_defs = (
            ('B', [("CAM4", 4, 1), ("CAM5", 5, 1), ("CAM6", 6, 1), ("CAM7", 7, 1)], 0),  # ben trai
            ('A', [("CAM1", 1, 2), ("CAM2", 2, 1), ("CAM3", 3, 1)], 1),  # ben phai
        )
        for key, cam_buttons, col in panel_defs:
            stream = self.streams[key]
            panel = tk.Frame(self)
            panel.grid(row=1, column=col, sticky="nsew")
            panel.rowconfigure(0, weight=0)
            panel.rowconfigure(1, weight=1)
            panel.rowconfigure(2, weight=0)
            panel.columnconfigure(0, weight=1)

            station_infor = StationInfor(panel, stream.title)
            station_infor.grid(row=0, column=0, sticky=tk.N + tk.S + tk.E + tk.W)
            result_check = ResultCheck(panel)
            result_check.grid(row=1, column=0, sticky=tk.N + tk.S + tk.E + tk.W)
            button_frame = ButtonFrame(panel, self, key, cam_buttons)
            button_frame.grid(row=2, column=0, sticky=tk.N + tk.S + tk.E + tk.W)

            stream.widgets["station_infor"] = station_infor
            stream.widgets["result_check"] = result_check
            stream.widgets["button_frame"] = button_frame

            # DEV_MODE chi duoc kich hoat khi bien DEV_MODE=True.
            # Double-click title cua luong A/B de bat/tat FORCE OK rieng luong do.
            if DEV_MODE:
                station_infor.label_4.bind(
                    "<Double-Button-1>",
                    lambda event, k=key: self.toggle_dev_force_ok(k)
                )
                # Click truc tiep ROI tren anh de toggle forced NG/OK.
                result_check.label_image_1.bind(
                    "<Button-1>",
                    lambda event, k=key: self.handle_dev_roi_click(event, k)
                )

            station_infor.label_11.config(text=stream.qty_ok)
            station_infor.label_12.config(text=stream.qty_ng)
            station_infor.label_13.config(text=stream.qty_all)

        # Cap nhat giao dien theo che do khoi dong da cau hinh.
        self._refresh_mode_ui()

    # ------------------------------------------------------------
    # CHUP + XU LY (nhan them tham so `stream` de biet dung state/queue nao)
    # ------------------------------------------------------------
    def capture_and_process(self, stream, cam_so, vitri, toado, anhgoc, roi_large, *models):
        try:
            print(f"[{stream.key}] [CAP] cam {cam_so} vt{vitri}")
            MAX_BLACK_RETRY = 8
            RETRY_DELAY = 0.3
            MAX_WAIT_RECONNECT = 12.0

            frame1 = None
            black_count = 0
            reconnect_requested = False

            for attempt in range(1, MAX_BLACK_RETRY + 1):
                current_cap = getattr(self, f"cap{cam_so}", None)
                if current_cap is None and attempt == 1:
                    print(f"[CAM {cam_so}] cap None -> force reconnect truoc khi kiem tra frame")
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
                    print(f"[CAM {cam_so}] anh den/rong/choi (lan {black_count}/{MAX_BLACK_RETRY})")
                    time.sleep(RETRY_DELAY)
                    continue

                frame1 = cached_frame.copy()
                print(f"[CAM {cam_so}] Frame OK")
                break

            frame_invalid = (
                    frame1 is None
                    or self.is_black_image(frame1)
                    or self.is_too_bright(frame1)
            )
            if frame_invalid:
                if frame1 is not None and self.is_too_bright(frame1):
                    msg = f"CAM{cam_so} qua sang sau {MAX_BLACK_RETRY} lan kiem tra"
                else:
                    msg = f"CAM{cam_so} mat ket noi hoac anh den sau {MAX_BLACK_RETRY} lan kiem tra"
                print(f"[WARNING] {msg} -> thu reconnect truoc khi bao loi")

                if not reconnect_requested:
                    self.force_reconnect_camera(cam_so)

                print(f"[CAM {cam_so}] Dang cho frame moi sau reconnect...")
                waited = 0.0
                frame1 = None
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
                        print(f"[CAM {cam_so}] Frame sau reconnect chua on dinh ({waited:.1f}s)")
                        continue

                    frame1 = cached_frame.copy()
                    self.reconnect_waiting[cam_so] = False
                    self.cam_reconnect_attempts[cam_so] = 0
                    print(f"[CAM {cam_so}] Frame OK sau reconnect ({waited:.1f}s)")
                    break

                if frame1 is None or self.is_black_image(frame1) or self.is_too_bright(frame1):
                    reconnect_msg = f"CAM{cam_so} reconnect that bai, van khong co frame on dinh"
                    print(f"[ERROR] {reconnect_msg}")
                    self.show_camera_error([reconnect_msg])
                    return

            # if cam_so in [1, 6, 25]:
            #     frame = cv2.rotate(frame1, cv2.ROTATE_180)
            # else:
            frame = frame1

            stream.executor_save.submit(self.save_image, "picture", cam_so, frame, vitri, stream.cycle_id)

            with stream.allow_put_lock:
                if not stream.allow_put:
                    return

            stream.queue_xl_anh.put((frame, cam_so, vitri, toado, anhgoc, roi_large, *models))

            with stream.queue_put_lock:
                if vitri == 1:
                    stream.queue_put_count_stage1 += 1
                else:
                    stream.queue_put_count_stage2 += 1

        except Exception:
            print(traceback.format_exc())

    def process_image(self, stream, frame, cam, vitri, toado, anhgoc, roi_large, *models):
        print(f'[{stream.key}] Processing image from camera {cam}.')
        processed_frame = frame.copy()
        gray_ref = cv2.cvtColor(anhgoc, cv2.COLOR_BGR2GRAY)
        gray_new = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        zones = self.compute_orb_dxdy(gray_ref, gray_new, roi_large)
        self.draw_orb_zones(processed_frame, zones, cam)

        # DEV FORCE OK: bo qua inference. Mac dinh moi ROI xanh/OK; rieng cac
        # ROI da click trong dev_forced_ng_points se ve do/NG va tiep tuc NG o
        # tat ca cac lan check sau cho den khi click lai.
        if DEV_MODE and stream.dev_force_ok:
            # Luu frame nen sau ORB de co the render lai ngay khi click ROI.
            stream.dev_base_frames[(cam, vitri)] = processed_frame.copy()
            cam_has_ng = self._draw_all_points_dev_ok(
                stream, processed_frame, toado, zones, cam, vitri, models, update_cycle_state=True
            )

            with stream.last_frame_lock:
                stream.last_frame[(cam, vitri)] = processed_frame.copy()

            cam_key = f"CAM{cam}_VT{vitri}"
            with stream.ng_frames_lock:
                if cam_has_ng:
                    stream.ng_frames[cam_key] = processed_frame.copy()
                else:
                    stream.ng_frames.pop(cam_key, None)
            if cam_has_ng:
                stream.ng_cam_keys.add(cam_key)
                self.ui_queue.put({"stream": stream.key, "type": "button_ng", "cam": cam, "vitri": vitri})
            else:
                stream.ng_cam_keys.discard(cam_key)

            resized = resize_keep_aspect(processed_frame, PANEL_IMG_W, PANEL_IMG_H)
            self.ui_queue.put({
                "stream": stream.key, "type": "image", "frame": resized,
                "cam": cam, "vitri": vitri
            })
            return

        futures = []
        for point in toado:
            future = stream.executor.submit(self.process_single_point, stream, frame, cam, vitri, point, zones, models)
            futures.append(future)

        local_results = []
        for future in as_completed(futures):
            result = future.result()
            if result:
                local_results.append(result)

        cam_has_ng = False
        for point, crop_image, _name, _prob, vitri_r, newbox, model_type in local_results:
            point_is_ng = self.draw_result_on_frame(
                stream, processed_frame, crop_image, point, _name, _prob, vitri_r, cam, newbox, model_type
            )
            if point_is_ng:
                cam_has_ng = True

        cv2.putText(processed_frame, f'CAM {cam} VT{vitri}', (950, 100),
                    cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), 2)

        with stream.last_frame_lock:
            stream.last_frame[(cam, vitri)] = processed_frame.copy()

        if cam_has_ng:
            with stream.ng_frames_lock:
                stream.ng_frames[f"CAM{cam}_VT{vitri}"] = processed_frame.copy()
            stream.ng_cam_keys.add(f"CAM{cam}_VT{vitri}")
            print(f'[{stream.key}] cam {cam} VT{vitri} NG')
            stream.executor_save.submit(self.save_image, "picture_ng", cam, processed_frame.copy(), vitri, stream.cycle_id)

        resized = resize_keep_aspect(processed_frame, PANEL_IMG_W, PANEL_IMG_H)
        self.ui_queue.put({
            "stream": stream.key, "type": "image", "frame": resized,
            "cam": cam, "vitri": vitri
        })

    def draw_result_on_frame(self, stream, frame, crop_image, point, _name, _prop, vitri, cam, newbox, model_type):
        """Ve ket qua len frame. Tra ve True neu diem nay la NG, False neu OK.
        (dung chung cho PM/RUN; mapping checkpoint duoc tach rieng)"""
        x_new, y_new, size_new = newbox

        # Neu DEV FORCE OK duoc bat trong luc AI dang chay: mac dinh ep OK,
        # nhung ROI da click van duoc ep NG.
        dev_key = (cam, vitri, int(point["POINT"]))
        if DEV_MODE and stream.dev_force_ok:
            is_ok = (dev_key not in stream.dev_forced_ng_points)
        elif model_type == 'effnet':
            is_ok = ('OK' in _name and _prop > point['THRESHOLD'])
        elif model_type == 'patchcore':
            # PatchCore da so sanh score voi THRESHOLD trong process_single_point.
            is_ok = ('OK' in _name)
        else:
            is_ok = False

        if is_ok:
            color = (0, 255, 0)
            cv2.rectangle(frame, (x_new, y_new), (x_new + size_new, y_new + size_new), color, 5)
            cv2.putText(frame, f"D_{point['POINT']}", (x_new, y_new - 10), cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
            return False
        else:
            stream.executor_save.submit(
                self.save_image, "crop_ng", cam, crop_image, vitri, stream.cycle_id, point['POINT'], _name, _prop
            )
            color = (0, 0, 255)
            self.ui_queue.put({"stream": stream.key, "type": "button_ng", "cam": cam, "vitri": vitri})
            stream.list_ng.append(crop_image)
            label = f'D{point["POINT"]}_CAM{cam}'
            stream.lable_ng.append(label)
            cv2.rectangle(frame, (x_new, y_new), (x_new + size_new, y_new + size_new), color, 5)
            cv2.putText(frame, f"D_{point['POINT']}", (x_new, y_new - 10), cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
            return True

    # ------------------------------------------------------------
    # LUU ANH -- dung stream.cycle_id (timestamp) thay cho self.databacode
    # ------------------------------------------------------------
    def save_image(self, kind, cam, frame, vitri, cycle_id, point=None, label=None, score=None):
        if frame is None or frame.size == 0:
            return
        try:
            root, _ = IMAGE_STORAGE[kind]
            crop = kind in ("crop_all", "crop_ng")
            # Giữ nguyên khung giờ lưu riêng của ảnh crop và ảnh toàn cảnh.
            day_end, night_start, night_end = (
                (dt_time(20), dt_time(21), dt_time(6)) if crop else
                (dt_time(19, 45), dt_time(20), dt_time(6, 30))
            )
            now = datetime.now()
            t = now.time()
            date = now.date()
            if dt_time(7) <= t <= day_end:
                shift = "ca_ngay"
            elif t >= night_start or t <= night_end:
                shift = "ca_dem"
                if t <= night_end:
                    date -= timedelta(days=1)
            else:
                shift = "ngoai_ca"
            folder = Path(root) / date.isoformat() / shift / f"cam{cam}" / f"vitri{vitri}"
            if crop:
                folder /= f"D{point}"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = now.strftime("%H%M%S_%f")[:-3]
            detail = f"_{label}_{score}" if kind == "crop_ng" else ""
            ext = "png" if crop else "jpg"
            target = folder / f"{cycle_id}{detail}_{stamp}.{ext}"
            if not cv2.imwrite(str(target), frame):
                raise OSError(f"Không ghi được {target}")
        except Exception as exc:
            print(f"Lỗi lưu {kind} camera {cam}: {exc}")

    # ------------------------------------------------------------
    # VONG LAP CAP NHAT UI -- 1 hang doi chung, moi message co "stream"
    # de biet cap nhat vao tab/widget nao
    # ------------------------------------------------------------
    def ui_loop(self):
        try:
            while not self.ui_queue.empty():
                data = self.ui_queue.get_nowait()
                if data["type"] == "models_ready":
                    self.install_models(data["bundle"])
                    continue
                if data["type"] == "reload_error":
                    self.reloading = False
                    messagebox.showerror("Giữ model cũ", data["error"], parent=self)
                    continue
                stream = self.streams.get(data.get("stream"))
                t = data["type"]

                if stream is not None:
                    w = stream.widgets
                    if t == "image":
                        self.update_image(stream, data["frame"])
                        if "cam" in data and "vitri" in data:
                            stream.last_display_cam_vitri = (data["cam"], data["vitri"])
                    elif t == "counter":
                        # Doc gia tri moi nhat, tranh message cu ghi de sau reset ca.
                        with stream.counter_lock:
                            ok, ng, total = stream.qty_ok, stream.qty_ng, stream.qty_all
                        w["station_infor"].label_11.config(text=ok)
                        w["station_infor"].label_12.config(text=ng)
                        w["station_infor"].label_13.config(text=total)
                    elif t == "button_ng":
                        btn = w["button_frame"].btn_widgets.get((data["cam"], data["vitri"]))
                        if btn:
                            btn.config(bg='violet', fg='red')
                    elif t == "final_result":
                        result = data["result"]
                        w["station_infor"].label_15.configure(
                            text=result, bg='green' if result == 'OK' else 'red', fg='white'
                        )
                    elif t == "ng_grid":
                        grid_frame = data["frame"]
                        image = cv2.cvtColor(grid_frame, cv2.COLOR_BGR2RGB)
                        im_pil = Image.fromarray(image)
                        imgtk = ImageTk.PhotoImage(image=im_pil)
                        w["result_check"].label_image_1.imgtk = imgtk
                        w["result_check"].label_image_1.configure(image=imgtk, text='')
                        stream.last_ng_imgtk = imgtk
                        stream.last_display_imgtk = imgtk
                        stream.last_display_mode = "ng_grid"
                        stream.last_display_cam_vitri = None
                    elif t == "START CHECK":
                        w["result_check"].label_image_1.configure(text="DANG KIEM TRA...", image='')
                        # DEV MODE duoc an hoan toan tren GUI: Result van hien nhu che do thuong.
                        w["station_infor"].label_15.configure(text="NONE", bg='blue')
                        # w["station_infor"].label_5.config(text=data.get("cycle_id", ""))
                        for btn in w["button_frame"].btn_widgets.values():
                            btn.config(bg='GREEN', fg='yellow')

                if t == "camera_error_popup":
                    cam_id = data["cam_id"]
                    attempts = data["attempts"]
                    if not self.camera_popup_showing:
                        self.camera_popup_showing = True
                        msg = (
                            f"CAM {cam_id} KHONG KET NOI DUOC!\n\n"
                            f"Da thu {attempts} lan nhung that bai.\n"
                            f"Vui long kiem tra day cap USB va camera."
                        )

                        def _show_popup(m=msg):
                            messagebox.showerror("LOI CAMERA", m)
                            self.camera_popup_showing = False

                        self.after(0, _show_popup)

                elif t == "camera_startup_error":
                    cam_ids = data["cam_ids"]
                    if not self.camera_popup_showing:
                        self.camera_popup_showing = True
                        cam_list_txt = ", ".join([f"CAM {c}" for c in cam_ids])
                        msg = (
                            f"KHONG MO DUOC CAMERA KHI KHOI DONG!\n\n"
                            f"Camera loi: {cam_list_txt}\n\n"
                            f"Vui long kiem tra:\n"
                            f"  - Day cap USB da cam chua?\n"
                            f"  - Camera co bi chiem boi ung dung khac khong?\n\n"
                            f"He thong se tu thu ket noi lai lien tuc."
                        )

                        def _show_startup_popup(m=msg):
                            messagebox.showerror("LOI KHOI DONG CAMERA", m)
                            self.camera_popup_showing = False

                        self.after(0, _show_startup_popup)
        except Exception as e:
            print("UI loop error:", e)
        self.after(20, self.ui_loop)

    def update_image(self, stream, frame):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(image)
        imgtk = ImageTk.PhotoImage(image=im_pil)
        w = stream.widgets["result_check"]
        w.label_image_1.imgtk = imgtk
        w.label_image_1.configure(image=imgtk, text='')
        stream.last_display_imgtk = imgtk
        if stream.last_display_mode != "ng_grid":
            stream.last_display_mode = "cam"

    # ------------------------------------------------------------
    # SERIAL -- giao thuc MOI theo 2 luong doc lap (thay cho barcode)
    # ------------------------------------------------------------
    def notify_capture_done(self, stream, stage):
        """
        Bao chup xong cho cac stage TRUNG GIAN.

        Hien tai chi A-VT1 can bao 0x31 de co cau chuyen sang VT2.
        A-VT2 va B-VT1 la stage cuoi nen KHONG gui 0x33/0x37; thay vao do
        chuong trinh doi AI xong va gui ket qua cuoi bang notify_final_result().
        """
        byte = self._CAPTURE_DONE_BYTES.get((stream.key, stage))
        if byte is None or self.ser is None:
            return
        try:
            with self.serial_lock:
                self.ser.write(byte)
            print(f"[{stream.key}] send capture-done stage{stage}: {byte!r}")
        except Exception:
            print(traceback.format_exc())

    def notify_final_result(self, stream, is_ng):
        ok_byte, ng_byte = self._RESULT_BYTES.get(stream.key, (None, None))
        print(f"gui {self._RESULT_BYTES}")
        byte = ng_byte if is_ng else ok_byte
        if byte is None or self.ser is None:
            return
        try:
            with self.serial_lock:
                self.ser.write(byte)
            print(
                f"[{stream.key}] send final result "
                f"({'NG' if is_ng else 'OK'}): 0x{byte[0]:02X}"
            )
        except Exception:
            print(traceback.format_exc())

    def read_serial(self):
        """
        Giao thuc Serial hien tai:
          Luong A:
            0x02 -> ACK 0x30 -> doi 0.5s -> chup VT1 -> gui 0x31
            0x04 -> ACK 0x32 -> doi 0.5s -> chup VT2
                 -> doi AI cua ca VT1 + VT2 xong
                 -> gui 0x34 (OK) / 0x35 (NG)
            KHONG gui 0x33.

          Luong B:
            0x06 -> ACK 0x36 -> doi 0.5s -> chup VT1
                 -> doi AI xong -> gui 0x38 (OK) / 0x39 (NG)
            KHONG gui 0x37.

        Cac byte gui ra hien gui MOT LAN.
        """
        if self.ser is None:
            print("Khong co ket noi Serial (COM1) -> read_serial dung lai.")
            return
        while not self.stopping:
            try:
                data = self.ser.read(1)
                if not data:
                    continue

                with self.trigger_lock:
                    if self.stopping:
                        return
                    if data == b'\x02':
                        with self.serial_lock:
                            self.ser.write(b'\x30')
                            print(f'gui 0x30')
                        self.streams['A'].start_stage1()

                    elif data == b'\x04':
                        with self.serial_lock:
                            self.ser.write(b'\x32')
                            print(f'gui 0x32')
                        self.streams['A'].start_stage2()

                    elif data == b'\x06':
                        with self.serial_lock:
                            self.ser.write(b'\x36')
                            print(f'gui 0x36')
                        self.streams['B'].start_stage1()

            except Exception:
                if not self.stopping:
                    print(traceback.format_exc())

    # ------------------------------------------------------------
    # DONG UNG DUNG
    # ------------------------------------------------------------
    def on_closing(self):
        print("Dang dong ung dung...")
        self.stopping = True
        self.camera_running = False
        if self.ser is not None:
            self.ser.close()
        time.sleep(1)

        for i in [1, 2, 3, 4, 5, 6, 7, 8]:
            cap = getattr(self, f"cap{i}", None)
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
                setattr(self, f"cap{i}", None)

        for stream in self.streams.values():
            stream.executor.shutdown(wait=False)
            stream.executor_ai.shutdown(wait=False)
            stream.executor_save.shutdown(wait=self.restart_requested)

        self.destroy()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================
if __name__ == '__main__':
    app_ui = Main_Application()
    thread_nhan = threading.Thread(target=app_ui.read_serial, daemon=True)
    thread_nhan.start()

    app_ui.focus_force()
    app_ui.protocol("WM_DELETE_WINDOW", app_ui.on_closing)
    app_ui.mainloop()
    if app_ui.restart_requested:
        app_ui.release_models(app_ui.model_snapshot, app_ui.models)
        subprocess.Popen([sys.executable, *sys.argv])
