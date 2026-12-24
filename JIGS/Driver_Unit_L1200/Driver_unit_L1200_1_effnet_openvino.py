# from pylibdmtx.pylibdmtx import decode
from queue import Empty
from concurrent.futures import as_completed
from datetime import datetime, time as dt_time, timedelta
import tkinter as tk
import cv2
import os
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import openvino as ov
import sys
import json
import numpy as np
from PIL import Image, ImageTk
import traceback
import queue
import threading
import serial
from tkinter import messagebox
from threading import Thread
from datetime import datetime, time as dt_time
import os
import shutil
BASE_DIR = Path(__file__).resolve().parent
# Trạm dùng bước mực tùy chọn. Đặt False nếu bắt buộc kiểm tra bằng camera.
ALLOW_MISSING_INK_MODEL = True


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


class ORBCameraIdentifier:
    def __init__(self, nfeatures=1000):
        self.orb = cv2.ORB_create(nfeatures)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_data = {}  # cam_name -> descriptors

    def load_reference(self, cam_name, img_path, roi=None):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Cannot load reference image {img_path}")

        mask = None
        if roi is not None:
            x1, y1, x2, y2 = roi
            mask = np.zeros(img.shape, dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255

        kp, des = self.orb.detectAndCompute(img, mask)
        self.ref_data[cam_name] = des
        print(f"Loaded ORB ref {cam_name}: {len(kp)} keypoints")

    def identify(self, frame, min_match=30):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if des is None:
            return None, 0

        best_cam = None
        best_score = 0

        for cam_name, des_ref in self.ref_data.items():
            if des_ref is None:
                continue

            matches = self.bf.match(des_ref, des)
            good = [m for m in matches if m.distance < 50]
            score = len(good)

            if score > best_score:
                best_score = score
                best_cam = cam_name

        if best_score >= min_match:
            return best_cam, best_score

        return None, best_score

class ResultCheck(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.grid(sticky="nsew")
        self.configure_grid()
        self.create_widgets()

    def configure_grid(self):
        """Cấu hình trọng số hàng và cột"""
        for i in range(4):
            self.rowconfigure(i, minsize=10 if i % 2 == 0 else 100, weight=1)

        for j in range(4):
            size = 500 if j == 0 else 100 if j < 3 else 200
            self.columnconfigure(j, minsize=size, weight=1)

    def create_widgets(self):
        """Tạo và bố trí các widget"""
        # Hiển thị hình ảnh chính
        self.label_image_1 = tk.Label(
            self,
            text="Hãy Cho Cụm Vào!!",
            font=("Arial", 50),
            fg='blue',
            borderwidth=1,
            relief='solid'
        )
        self.label_image_1.grid(
            row=0,
            column=0,
            rowspan=4,
            columnspan=3,
            sticky=tk.NSEW
        )

        # Các widget hiển thị kết quả
        self.label1 = tk.Label(
            self,
            text="RESULT",
            font=("Arial Bold", 15),
            borderwidth=1,
            relief='solid',
            bg='yellow'
        )
        self.label1.grid(row=0, column=3, sticky=tk.NSEW)

        self.label2 = tk.Label(
            self,
            text="None",
            font=("Arial", 50),
            bg='orange'
        )
        self.label2.grid(row=1, column=3, sticky=tk.NSEW)

        self.label3 = tk.Label(
            self,
            text="NG POINT",
            font=("Arial Bold", 15),
            borderwidth=1,
            relief='solid',
            bg='yellow'
        )
        self.label3.grid(row=2, column=3, sticky=tk.NSEW)

        # Danh sách các điểm lỗi
        self.listNGbox = tk.Listbox(
            self,
            selectmode=tk.SINGLE,
            bg='pink',
            borderwidth=1,
            relief='solid',
            height=15,
            selectbackground='red'
        )
        self.listNGbox.grid(row=3, column=3, sticky=tk.NSEW)

        # Thanh cuộn
        self.scroll = tk.Scrollbar(
            self,
            orient=tk.VERTICAL,
            borderwidth=1,
            relief='solid'
        )
        self.listNGbox['yscrollcommand'] = self.scroll.set
        self.scroll.grid(row=3, column=3, sticky=tk.NS + tk.E)


class StationInfor(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bd=2, relief="groove")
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
        self.label_4 = tk.Label(self, text="Fixing L1199", font=("bold", 20), fg='black')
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
    def __init__(self, parent):
        super().__init__(parent, bd=5, relief="groove")
        self.grid()
        self.columnconfigure(0, minsize=10, weight=1)
        self.columnconfigure(1, minsize=10, weight=1)
        self.columnconfigure(2, minsize=10, weight=1)
        self.columnconfigure(3, minsize=10, weight=1)
        self.columnconfigure(4, minsize=10, weight=1)
        self.columnconfigure(5, minsize=10, weight=1)
        self.columnconfigure(6, minsize=10, weight=1)
        self.columnconfigure(7, minsize=10, weight=1)

        self.rowconfigure(0, minsize=50, weight=1)
        self.rowconfigure(1, minsize=50, weight=1)

        btn_style = {
            "fg": "white",
            "bg": "#3A7D44",  # xanh dịu
            "activebackground": "#27ae60",
            "activeforeground": "white",
            "width": 18,
            "height": 2,
            "bd": 2,
            "relief": "flat",
            "font": ("Times New Roman", 12, "bold"),
            "cursor": "hand2"
        }

        self.cam0 = tk.Button(self, text="CAM 0", command=self.hienthicam0, **btn_style)
        self.cam0.grid(column=0, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.cam1 = tk.Button(self, text="CAM 1", command=self.hienthicam1, **btn_style)
        self.cam1.grid(column=1, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.cam2 = tk.Button(self, text="CAM 2", command=self.hienthicam2, **btn_style)
        self.cam2.grid(column=2, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.cam3 = tk.Button(self, text="CAM 3", command=self.hienthicam3, **btn_style)
        self.cam3.grid(column=3, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.cam4 = tk.Button(self, text="CAM 4", command=self.hienthicam4, **btn_style)
        self.cam4.grid(column=4, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.cam5 = tk.Button(self, text="CAM 5", command=self.hienthicam5, **btn_style)
        self.cam5.grid(column=5, row=0, sticky=tk.NSEW, padx=3, pady=3)

        self.cam6 = tk.Button(self, text="CAM 6", command=self.hienthicam6, **btn_style)
        self.cam6.grid(column=6, row=0, sticky=tk.NSEW, padx=3, pady=3)

    def hienthicam0(self):
        self._show_cam(0)

    def hienthicam1(self):
        self._show_cam(1)

    def hienthicam2(self):
        self._show_cam(2)

    def hienthicam3(self):
        self._show_cam(3)

    def hienthicam4(self):
        self._show_cam(4)

    def hienthicam5(self):
        self._show_cam(5)

    def hienthicam6(self):
        self._show_cam(6)

    def _show_cam(self, idx):
        print(f'hienthicam{idx}')
        try:
            frame = app_ui.so_nut_an[idx]
            if frame is not None:
                im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 500))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new
            else:
                print(f"Camera {idx} image is not available.")
        except:
            print(traceback.format_exc())


class Main_Application(tk.Tk):
    def __init__(self):
        super().__init__()
        # self.start = time.time()
        self.title("Giao Dien Unit 2024")
        self.geometry('1200x900')
        self.grid()
        self.state("zoomed")
        self.rowconfigure(0, minsize=100, weight=1)
        self.rowconfigure(1, minsize=500, weight=1)
        self.rowconfigure(2, minsize=100, weight=1)
        self.columnconfigure(0, minsize=800, weight=1)
        self.widget_station_infor = StationInfor(self)
        self.widget_station_infor.grid(row=0, column=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.widget_result_check = ResultCheck(self)
        self.widget_result_check.grid(row=1, column=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.widget_buttom = Buttom_frame(self)
        self.widget_buttom.grid(row=2, column=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.so_cam_da_chup = 0
        self.camera_counter_lock = threading.Lock()
        self.kiemtra_xoafile(r"E:\save_all")
        self.kiemtra_xoafile(r"E:\save_ng")
        self.xl = 0
        self.ng = 0
        self.lanxl = 0
        self.barcodes = None
        self.databacode = None
        self.queue_xl_anh = queue.Queue()
        self.results_queue = queue.Queue()
        self.ui_queue = queue.Queue()
        self.list_ng = []
        self.so_nut_an = [0, 0, 0, 0, 0, 0, 0, 0]
        self.stop = False
        self.kq_ng = 0
        self.D_NG = 0
        self.orb = cv2.ORB_create(1000)
        self.start = False
        self.load_camera_from_ipconfig()
        self.init_all_cameras()
        self.lifecycle = threading.Lock()
        self.closing = self.restart_requested = self.reloading = False
        self.starting_cycle = False
        self.cycle_job = self.ink_job = None
        self.ink_skip_ack = None
        vars(self).update(self.prepare_models())
        self.Init_load_toado()
        self.lable_ng = None
        self.qty_ok = 0
        self.qty_ng = 0
        self.qty_all = 0
        self.process_futures = []
        self.queue_put_count = 0
        self.queue_put_lock = threading.Lock()
        self.cam_map = {}
        self.cam_id_map = {}
        self.REQUIRED_CAMERAS = {"cam0", "cam1", "cam2", "cam3", "cam4", "cam5", "cam6"}
        # ORB identifier
        self.orb_id = ORBCameraIdentifier()
        # Load reference images
        self.orb_id.load_reference("cam0", r"anhgoc/cam0.jpg")
        self.orb_id.load_reference("cam1", r"anhgoc/cam1.jpg")
        self.orb_id.load_reference("cam2", r"anhgoc/cam2.jpg")
        self.orb_id.load_reference("cam3", r"anhgoc/cam3.jpg")
        self.orb_id.load_reference("cam4", r"anhgoc/cam4.jpg")
        self.orb_id.load_reference("cam5", r"anhgoc/cam5.jpg")
        self.orb_id.load_reference("cam6", r"anhgoc/cam6.jpg")
        self.lanan=0
        self.barcode_scanned = False
        self.databacode = None
        self.start_time = None
        self.lable_ng = []
        self.ng_points = []  # Danh sách điểm lỗi (nếu có)
        self.gui_kq = False
        self.gui_kq_vemuc = False
        self.ser = serial.Serial(port='COM1', baudrate=9600, timeout=30)
        self.load_total_check()
        self.last_reset_date = datetime.now().date()  # Theo dõi ngày reset cuối
        self.pointcheck = 0
        self.total_points=79
        self.executor = ThreadPoolExecutor(max_workers=10)
        bar = tk.Menu(self)
        self.reload_menu = tk.Menu(bar, tearoff=False)
        self.reload_menu.add_command(label="Reload model", command=self.reload_models)
        self.reload_menu.add_command(label="Reload chương trình", command=self.reload_program)
        bar.add_cascade(label="Reload", menu=self.reload_menu)
        self.configure(menu=bar)
        self.after(20, self.ui_loop)
        self.Init_orb()
        self.Init_load_orb()

        self.ORB_ROI_LARGE_CAM0 = [
            {"name": "VÙNG1", "xywh": (11, 16, 1885, 1056)}
        ]

        self.ORB_ROI_LARGE_CAM1 = [
            {"name": "VÙNG1", "xywh": (422, 1, 923, 1074)}
        ]

        self.ORB_ROI_LARGE_CAM2 = [
            {"name": "VÙNG1", "xywh": (550, 6, 826, 1066)}
        ]

        self.ORB_ROI_LARGE_CAM3 = [
            {"name": "VÙNG1", "xywh": (457, 11, 1136, 1057)}
        ]

        self.ORB_ROI_LARGE_CAM4 = [
            {"name": "VÙNG1", "xywh": (209, 6, 1658, 1058)}
        ]

        self.ORB_ROI_LARGE_CAM5 = [
            {"name": "VÙNG1", "xywh": (360, 17, 1120, 1048)}
        ]

        self.ORB_ROI_LARGE_CAM6 = [
            {"name": "VÙNG1", "xywh": (856, 4, 1028, 1056)}
        ]

    def Init_load_orb(self):
        try:
            paths = {
                "cam0": r"anhgoc/cam0.jpg",
                "cam1": r"anhgoc/cam1.jpg",
                "cam2": r"anhgoc/cam2.jpg",
                "cam3": r"anhgoc/cam3.jpg",
                "cam4": r"anhgoc/cam4.jpg",
                "cam5": r"anhgoc/cam5.jpg",
                "cam6": r"anhgoc/cam6.jpg",
            }

            with ThreadPoolExecutor(max_workers=4) as executor:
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

        except:
            print(traceback.format_exc())

    def load_orrigin_image_orb(self,path):
        ref_img = cv2.imread(path)
        ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)

        kp1, des1 = self.orb.detectAndCompute(ref_gray, None)
        return ref_img, kp1, des1

    def Init_orb(self):
        self.orb = cv2.ORB_create(
            nfeatures=1200,
            fastThreshold=10,
            edgeThreshold=15
        )
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def compute_orb_dxdy(self, gray_ref, gray_new,roi_large):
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
        """
        Vẽ ORB ROI LỚN + dx/dy lên frame
        """
        for i, z in enumerate(zones):
            x, y, w, h = z["xywh"]
            dx, dy = z.get("dxdy", (0.0, 0.0))

            # màu theo trạng thái
            if abs(dx) < 1 and abs(dy) < 1:
                color = (0, 255, 255)  # vàng: gần như không lệch
            else:
                color = (255, 255, 0)  # cyan: có dịch

            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

            text = f"CAM{cam} dx={dx:.1f}, dy={dy:.1f}"
            cv2.putText(
                img,
                text,
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA
            )

#/////////////////////////////PM cam////////////////////////

    def ganID_orb(self, cap, cam_index):
        # warm-up camera
        for _ in range(2):
            cap.read()

        ret, frame = cap.read()
        if not ret:
            print(f"❌ Cam {cam_index} no frame")
            return

        # 🔥 2. Identify cam bằng frame đã fix
        cam_name, score = self.orb_id.identify(frame)

        if cam_name is None:
            print(f"❌ Cam {cam_index} not recognized (score={score})")
            return

        if cam_name in self.cam_map:
            print(f"⚠️ Duplicate cam {cam_name}")
            return

        # 🔒 map camera
        self.cam_map[cam_name] = cap
        self.cam_id_map[cam_name] = cam_index

        print(f"✅ Cam_index={cam_index} → {cam_name} (ORB score={score})")

    def check_all_camera(self):
        with ThreadPoolExecutor(max_workers=2) as exe:
            exe.submit(self.ganID_orb, self.cap0, 0)
            exe.submit(self.ganID_orb, self.cap1, 1)
            exe.submit(self.ganID_orb, self.cap2, 2)
            exe.submit(self.ganID_orb, self.cap3, 3)
            exe.submit(self.ganID_orb, self.cap4, 4)
            exe.submit(self.ganID_orb, self.cap5, 5)
            exe.submit(self.ganID_orb, self.cap6, 6)

        time.sleep(0.3)

        if self.REQUIRED_CAMERAS.issubset(self.cam_map.keys()):
            print("🎯 ALL CAMERA READY")
            print(self.cam_id_map)
            self.thuchien()
        else:
            print("❌ CAMERA MISSING")

    def load_total_check(self):
        try:
            with open("point_config/config.json", "r") as f:
                data = json.load(f)
                self.qty_all = data.get("total_check", 0)
                self.qty_ok = data.get("qty_ok", 0)
                self.qty_ng = data.get("qty_ng", 0)

                # Đọc ngày reset cuối (nếu không có, dùng hôm nay)
                last_reset_str = data.get("last_reset_date", "")
                self.last_reset_date = (
                    datetime.strptime(last_reset_str, "%Y-%m-%d").date()
                    if last_reset_str
                    else datetime.now().date()
                )

                # Nếu hiện tại đã qua 7h30 của ngày mới và chưa reset -> reset giá trị
                now = datetime.now()
                if now.time() >= dt_time(7, 30, 0) and now.date() != self.last_reset_date:
                    self.qty_all, self.qty_ok, self.qty_ng = 0, 0, 0
                    self.last_reset_date = now.date()
                    self.save_total_check()  # Lưu lại ngay sau khi reset

                # Cập nhật UI
                self.widget_station_infor.label_11.config(text=self.qty_ok)
                self.widget_station_infor.label_12.config(text=self.qty_ng)
                self.widget_station_infor.label_13.config(text=self.qty_all)

        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            self.qty_all, self.qty_ok, self.qty_ng = 0, 0, 0
            self.last_reset_date = datetime.now().date()

    def save_total_check(self):
        data = {
            "total_check": self.qty_all,
            "qty_ok": self.qty_ok,
            "qty_ng": self.qty_ng,
            "last_reset_date": self.last_reset_date.strftime("%Y-%m-%d")  # Lưu ngày reset
        }
        with open("point_config/config.json", "w") as f:
            json.load(data, f)

    def load_camera_from_ipconfig(self):
        try:
            txt = "point_config/id_cam.txt"
            with open(txt, 'r') as file:
                lines = file.readlines()
                self.cam0 = int(lines[0].strip().split(':')[1])
                self.cam1 = int(lines[1].strip().split(':')[1])
                self.cam2 = int(lines[2].strip().split(':')[1])
                self.cam3 = int(lines[3].strip().split(':')[1])
                self.cam4 = int(lines[4].strip().split(':')[1])
                self.cam5 = int(lines[5].strip().split(':')[1])
                self.cam6 = int(lines[6].strip().split(':')[1])

                print(
                    f'{self.cam0},{self.cam1},{self.cam2},{self.cam3},{self.cam4},{self.cam5},{self.cam6}')
        except:
            print(traceback.format_exc())

    def load_coordinates(self, path):
        with open(path) as f:
            lines = f.readlines()[0:]
            return [json.loads(line.strip()) for line in lines]

    def Init_load_toado(self):
        try:
            print('init_toado')
            toado_paths = {
                'toado_c0': r"point_config/cam0vt1.txt",
                'toado_c1': r"point_config/cam1vt1.txt",
                'toado_c2': r"point_config/cam2vt1.txt",
                'toado_c3': r"point_config/cam3vt1.txt",
                'toado_c4': r"point_config/cam4vt1.txt",
                'toado_c5': r"point_config/cam5vt1.txt",
                'toado_c6': r"point_config/cam6vt1.txt",
            }


            with ThreadPoolExecutor(max_workers=12) as executor:
                futures = {key: executor.submit(self.load_coordinates, path) for key, path in toado_paths.items()}

                for key, future in futures.items():
                    setattr(self, key, future.result())
                    print(f"{key} loaded ✅")

            print("Init tọa độ OK ✅")

        except Exception as exc:
            raise RuntimeError("Không đọc được cấu hình điểm kiểm tra") from exc

    def prepare_models(self):
        model_paths = {
            'model_c0_d0': "cam0_0",

            'model_c1_d0': "cam1_0",
            'model_c1_d1': "cam1_1",
            'model_c1_d2': "cam1_2",

            'model_c2_d0': "cam2_0",
            'model_c2_d1': "cam2_1",
            'model_c2_d2': "cam2_2",

            'model_c3_d0': "cam3_0",
            'model_c3_d1': "cam3_1",
            'model_c3_d2': "cam3_2",

            'model_c4_d0': "cam4_0",
            'model_c4_d1': "cam4_1",
            'model_c4_d2': "cam4_2",
            'model_c4_d3': "cam4_3",

            'model_c5_d0': "cam5_0",
            'model_c5_d1': "cam5_1",
            'model_c5_d2': "cam5_2",

            'model_c6_d0': "cam6_0",
            'model_c6_d1': "cam6_1",
            'model_c6_d2': "cam6_2",

            'model_vachmuc': "vachdau2",

        }

        bundle = {"toado_vemuc": []}
        core = ov.Core()
        core.set_property({"ENABLE_MMAP": False})
        for attr, stem in model_paths.items():
            folder = BASE_DIR / "openvino_effnet" / stem
            if attr == "model_vachmuc" and ALLOW_MISSING_INK_MODEL and not folder.exists():
                bundle[attr] = None
                continue
            path = folder / "model.xml"
            try:
                model = OpenVinoClassifier(path, core)
                model.classify(np.zeros((model.size, model.size, 3), dtype=np.uint8))
                if attr == "model_vachmuc" and not any("NGg" in name for name in model.names):
                    raise ValueError("Thiếu nhãn NGg cho vạch mực")
            except Exception as exc:
                raise RuntimeError(f"Không nạp được {path}: {exc}") from exc
            bundle[attr] = model
        if bundle["model_vachmuc"] is not None:
            bundle["toado_vemuc"] = self.load_coordinates("point_config/vachdau.txt")
            if not bundle["toado_vemuc"]:
                raise ValueError("Thiếu điểm kiểm tra vạch mực")
        return bundle

    def busy(self):
        return (self.starting_cycle or self.gui_kq or self.gui_kq_vemuc or
                any(job is not None and not job.done() for job in (self.cycle_job, self.ink_job)))

    def reload_models(self):
        if self.reloading or self.closing:
            return
        self.reloading = True
        self.reload_menu.entryconfigure(0, state="disabled", label="Đang nạp model…")
        self.reload_menu.entryconfigure(1, state="disabled")
        future = self.executor.submit(self.prepare_models)

        def finish():
            if self.closing:
                return
            if not future.done():
                self.after(200, finish)
                return
            try:
                bundle = future.result()
                with self.lifecycle:
                    if self.busy():
                        self.after(200, finish)
                        return
                    vars(self).update(bundle)
            except Exception as exc:
                messagebox.showerror("Giữ model cũ", str(exc), parent=self)
            else:
                messagebox.showinfo("Reload model", "Đã nạp lại bộ model.", parent=self)
            self.reloading = False
            self.reload_menu.entryconfigure(0, state="normal", label="Reload model")
            self.reload_menu.entryconfigure(1, state="normal")
        self.after(200, finish)

    def reload_program(self):
        if self.reloading or self.closing:
            return
        if self.busy():
            messagebox.showwarning("Reload", "Hãy đợi hết chu kỳ và xác nhận PLC.", parent=self)
            return
        if not messagebox.askyesno("Reload chương trình", "Khởi động lại và kết nối lại camera, COM?", parent=self):
            return
        try:
            compile(Path(__file__).read_bytes(), __file__, "exec")
        except (OSError, ValueError, SyntaxError) as exc:
            messagebox.showerror("Lỗi mã nguồn", str(exc), parent=self)
            return
        with self.lifecycle:
            if not self.busy():
                self.closing = self.restart_requested = True
        if self.restart_requested:
            self.on_closing()
        else:
            messagebox.showwarning("Reload", "Trạm vừa nhận lệnh PLC.", parent=self)

    def Init_camera(self, cam_index):
        print(cam_index)
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        if cap.isOpened():
            print(f' mở cam {cam_index} ok')
            return cap
        else:
            print(f' mở cam {cam_index} NG')

    def init_all_cameras(self):
        with ThreadPoolExecutor(max_workers=9) as executor:  # Đảm bảo số worker đúng
            self.cap0, self.cap1, self.cap2, self.cap3, self.cap4, self.cap5, self.cap6= executor.map(
                self.Init_camera,[0,1,2,3,4,5,6])

    def thuchien(self, event=None):
        try:
            # self.reset_product_info()  # Reset thông tin trước khi xử lý
            self.start = True
            self.start_time = time.time()
            self.widget_result_check.label_image_1.configure(text="Starting check", image='')
            self.widget_result_check.label2.configure(text="NONE", bg='yellow')

            self.widget_station_infor.label_5.configure(text=self.databacode, fg='blue')  # Hiển thị barcode
            self.widget_result_check.listNGbox.delete(0, tk.END)
            self.list_ng.clear()
            self.queue_xl_anh.queue.clear()
            self.so_cam_da_chup = 0
            self.chup_vi_tri = 0
            self.widget_result_check.listNGbox.delete(0, tk.END)
            self.step_cam = 0
            self.xl = 0
            self.ng = 0
            self.lanxl = 0
            self.dem = 0
            self.D_NG = 0
            self.kq_ng = 0
            self.pointcheck = 0
            self.stop = True

            self.lable_ng.clear()
            self.process_futures.clear()
            self.cycle_job = self.executor.submit(self.process_camera_1)
            self.dem=0
            dem_time = threading.Thread(target=self.demtime)
            dem_time.start()
        except:
            print(traceback.format_exc())

    def process_camera_1(self):
        try:
            self.process_futures.clear()
            print('process_camera_1')
            if len(self.list_ng) > 0:
                self.list_ng.clear()

            if self.so_cam_da_chup > 0:
                self.so_cam_da_chup = 0

            modelcam0 = (self.model_c0_d0,)
            modelcam1 = (self.model_c1_d0, self.model_c1_d1, self.model_c1_d2,)
            modelcam2 = (self.model_c2_d0, self.model_c2_d1, self.model_c2_d2,)
            modelcam3 = (self.model_c3_d0, self.model_c3_d1, self.model_c3_d2, )
            modelcam4 = (self.model_c4_d0, self.model_c4_d1, self.model_c4_d2, self.model_c4_d3,)
            modelcam5 = (self.model_c5_d0, self.model_c5_d1, self.model_c5_d2,)
            modelcam6 = (self.model_c6_d0, self.model_c6_d1, self.model_c6_d2,)



            futures = []

            futures.append(self.executor.submit(
                self.capture_and_process, 0, self.cam_map['cam0'],
                self.toado_c0, self.anh_goc_cam0, self.ORB_ROI_LARGE_CAM0, *modelcam0
            ))

            futures.append(self.executor.submit(
                self.capture_and_process, 1, self.cam_map['cam1'],
                self.toado_c1, self.anh_goc_cam1, self.ORB_ROI_LARGE_CAM1, *modelcam1
            ))

            futures.append(self.executor.submit(
                self.capture_and_process, 2, self.cam_map['cam2'],
                self.toado_c2, self.anh_goc_cam2, self.ORB_ROI_LARGE_CAM2, *modelcam2
            ))

            futures.append(self.executor.submit(
                self.capture_and_process, 3, self.cam_map['cam3'],
                self.toado_c3, self.anh_goc_cam3, self.ORB_ROI_LARGE_CAM3, *modelcam3
            ))

            futures.append(self.executor.submit(
                self.capture_and_process, 4, self.cam_map['cam4'],
                self.toado_c4, self.anh_goc_cam4, self.ORB_ROI_LARGE_CAM4, *modelcam4
            ))

            futures.append(self.executor.submit(
                self.capture_and_process, 5, self.cam_map['cam5'],
                self.toado_c5, self.anh_goc_cam5, self.ORB_ROI_LARGE_CAM5, *modelcam5
            ))

            futures.append(self.executor.submit(
                self.capture_and_process, 6, self.cam_map['cam6'],
                self.toado_c6, self.anh_goc_cam6, self.ORB_ROI_LARGE_CAM6, *modelcam6
            ))

            done = 0
            for future in as_completed(futures):
                future.result()
                done += 1
                print(f"✅ cam done {done}/7")

            # ⬇️ CHỈ SAU KHI 6 CAM XONG

            print("queue size before wait:", self.queue_xl_anh.qsize())

            while self.queue_xl_anh.qsize() < 7:
                if self.closing:
                    return
                time.sleep(0.001)

            print("queue ready")

            self.xl_queue()
            self.finish_one_cycle()

        except:
            print(traceback.format_exc())

    def finish_one_cycle(self):
        print('finishhhhhhhhh')

        for f in as_completed(self.process_futures):
            f.result()

        self.step_cam = 0
        self.stop = False

        # ⬇️ PHẦN NÀY LẤY NGUYÊN LOGIC CŨ trong if self.lanxl == 7
        self.gui_kq = True
        if len(self.list_ng) > 0:
            self.qty_ng += 1
            self.executor.submit(self.guikqng)
            result = "NG"
        else:
            self.qty_ok += 1
            self.executor.submit(self.guikqok)
            result = "OK"

        self.qty_all += 1

        self.ui_queue.put({
            "type": "final_result",
            "result": result
        })

        self.ui_queue.put({
            "type": "counter",
            "ok": self.qty_ok,
            "ng": self.qty_ng,
            "all": self.qty_all
        })

        self.process_futures.clear()

    def capture_and_process(self, cam_so, cap, toado,anhgoc,roi_large, *models):
        print('capture_and_process', len(toado))
        try:
            ret, _ = cap.read()
            if ret:
                ret, frame = cap.read()
                self.save_picture(cam_so,frame)
                self.queue_xl_anh.put((frame, cam_so, toado,anhgoc,roi_large, *models))
                with self.queue_put_lock:
                    self.queue_put_count += 1
            else:
                self.stop = False
                print(f'khong doc dươc cam {cam_so}')

        except:
            print(traceback.format_exc())


    def save_picture(self, cam, frame):
        try:
            if frame is None or frame.size == 0:
                print("Không thể lưu - Frame rỗng")
                return

            base_path = r"E:\save_all"

            now = datetime.now()
            current_time = now.time()

            # Xác định ca làm việc
            if dt_time(8, 0) <= current_time <= dt_time(20, 0):
                shift = "ca_ngay"
            elif current_time >= dt_time(21, 0) or current_time <= dt_time(6, 0):
                shift = "ca_dem"
            else:
                shift = "ngoai_ca"

            # Xác định ngày lưu (ca đêm tính cho ngày hôm trước)
            if shift == "ca_dem" and current_time <= dt_time(6, 0):
                save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                save_date = now.strftime("%Y-%m-%d")

            # Tạo đường dẫn: Ngày / Ca / Cam
            save_path = os.path.join(
                base_path,
                save_date,
                shift,
                f"cam{cam}"
            )
            os.makedirs(save_path, exist_ok=True)

            # Tạo tên file
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            filename = f"{timestamp}.jpg"
            file_path = os.path.join(save_path, filename)

            # Lưu ảnh
            cv2.imwrite(file_path, frame)
            print(f"Đã lưu ảnh tại: {file_path}")

        except Exception as e:
            print(f"Lỗi khi lưu ảnh camera {cam}: {e}")
            traceback.print_exc()

    def save_picture_ng(self, cam, frame):
        try:
            if frame is None or frame.size == 0:
                print("Không thể lưu - Frame rỗng")
                return

            base_path = r"E:\save_ng"

            now = datetime.now()
            current_time = now.time()

            # Xác định ca làm việc
            if dt_time(8, 0) <= current_time <= dt_time(20, 0):
                shift = "ca_ngay"
            elif current_time >= dt_time(21, 0) or current_time <= dt_time(6, 0):
                shift = "ca_dem"
            else:
                shift = "ngoai_ca"

            # Xác định ngày lưu (ca đêm tính cho ngày hôm trước)
            if shift == "ca_dem" and current_time <= dt_time(6, 0):
                save_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                save_date = now.strftime("%Y-%m-%d")

            # Tạo đường dẫn: Ngày / Ca / Cam
            save_path = os.path.join(
                base_path,
                save_date,
                shift,
                f"cam{cam}"
            )
            os.makedirs(save_path, exist_ok=True)

            # Tạo tên file
            timestamp = now.strftime("%H%M%S_%f")[:-3]
            filename = f"{timestamp}.jpg"
            file_path = os.path.join(save_path, filename)

            # Lưu ảnh
            cv2.imwrite(file_path, frame)
            print(f"Đã lưu ảnh tại: {file_path}")

        except Exception as e:
            print(f"Lỗi khi lưu ảnh camera {cam}: {e}")
            traceback.print_exc()

    def xl_queue(self):
        print(">>> enter xl_queue")
        while True:
            try:
                args = self.queue_xl_anh.get_nowait()
            except Empty:
                print(">>> xl_queue done")
                break

            future = self.executor.submit(self.process_image, *args)
            self.process_futures.append(future)


    def process_image(self, frame, cam, toado, anhgoc, roi_large, *models):
        print('process_images')

        try:
            print(f'Processing image from camera {cam}.')
            has_ng = False
            processed_frame = frame.copy()

            gray_ref = cv2.cvtColor(anhgoc, cv2.COLOR_BGR2GRAY)
            gray_new = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            zones = self.compute_orb_dxdy(gray_ref, gray_new, roi_large)
            self.draw_orb_zones(processed_frame, roi_large, cam)

            local_results = []  # ✅ LOCAL, thay cho results_queue

            for point in toado:
                try:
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

                    h, w = processed_frame.shape[:2]
                    new_x = max(0, min(new_x, w - point["SIZE"]))
                    new_y = max(0, min(new_y, h - point["SIZE"]))

                    newbox = (new_x, new_y, point["SIZE"])

                    crop_image = frame[
                                 new_y:new_y + point["SIZE"],
                                 new_x:new_x + point["SIZE"]
                                 ].copy()

                    if crop_image.size == 0:
                        continue

                except Exception as e:
                    print(f"Lỗi khi cắt ảnh theo tọa độ: {e}")
                    continue

                model = None
                if cam == 0:
                    model = models[0]

                elif cam == 1:
                    if point["POINT"] in [0, 2, 3, 5]:
                        model = models[0]

                    if point["POINT"] in [1, 4, 6, 7]:
                        model = models[1]

                    if point["POINT"] in [8, 10, 9, 11]:
                        model = models[2]


                elif cam == 2:
                    if point["POINT"] in [4, 9, 5, 10, 6, 11]:
                        model = models[0]

                    if point["POINT"] in [0, 7, 8, 13]:
                        model = models[1]

                    if point["POINT"] in [1, 2, 3, 12]:
                        model = models[2]

                elif cam == 3:
                    if point["POINT"] in [29, 70, 26, 33, 71]:
                        model = models[0]

                    if point["POINT"] in [30, 34, 31, 39, 36]:
                        model = models[1]

                    if point["POINT"] in [40, 37, 79, 28, 32]:
                        model = models[2]

                elif cam == 4:
                    if point["POINT"] in [41,43,44,69]:
                        model = models[0]

                    if point["POINT"] in [47,48,49,50,0]:
                        model = models[1]

                    if point["POINT"] in [65,66,67,68]:
                        model = models[2]

                    if point["POINT"] in [45,46,82,76]:
                        model = models[3]

                elif cam == 5:
                    if point["POINT"] in [51, 52, 80]:
                        model = models[0]

                    if point["POINT"] in [55, 72, 74]:
                        model = models[1]

                    if point["POINT"] in [53, 77]:
                        model = models[2]

                elif cam == 6:
                    if point["POINT"] in [61,56,57,58]:
                        model = models[0]

                    if point["POINT"] in [78,60,62,63]:
                        model = models[1]

                    if point["POINT"] in [64, 75, 59]:
                        model = models[2]

                try:
                    if model is None:
                        raise ValueError("Điểm chưa được gán model")
                    _name, _prob = model.classify(crop_image)
                except Exception as exc:
                    print(f"CAM{cam} D{point['POINT']}: {exc}")
                    _name, _prob = "NG_AI_ERROR", 0.0
                status_icon = "✅" if "OK" in _name and _prob > 0.8 else "❌"
                print(
                    f"{status_icon} CAM{cam}_D{point['POINT']} | | Result: {_name} | Prob: {_prob} ({_prob * 100:.2f}%)")
                self.results_queue.put((processed_frame, point, crop_image, _name, _prob, cam))

                local_results.append(
                    (point, crop_image, _name, _prob, newbox)
                )

                if "NUTSO" in point:
                    self.so_nut_an[point["NUTSO"]] = processed_frame

            # ===== VẼ TOÀN BỘ KẾT QUẢ =====
            for point, crop_image, _name, _prob, newbox in local_results:
                self.draw_result_on_frame(
                    processed_frame, crop_image, point, _name, _prob, cam, newbox
                )
            if self.D_NG==1:
                self.D_NG =0
                print(f'cam {cam} NGGGGGGGGG')
                self.save_picture_ng(cam,processed_frame)

            # ===== RESIZE + PUSH UI =====
            cv2.putText(processed_frame, f'CAM {cam}',
                        (950, 100), cv2.FONT_HERSHEY_COMPLEX,
                        2, (0, 255, 0), 2)

            resized = cv2.resize(processed_frame, (1050, 500),
                                 interpolation=cv2.INTER_AREA)

            self.ui_queue.put({
                "type": "image",
                "frame": resized
            })

        except Exception:
            print(traceback.format_exc())

    def ui_loop(self):
        try:
            while not self.ui_queue.empty():
                data = self.ui_queue.get_nowait()

                if data["type"] == "progress":
                    self.widget_station_infor.label_7.config(
                        text=f'{data["current"]}/{data["total"]}',
                        fg='blue'
                    )

                elif data["type"] == "image":
                    self.update_image(data["frame"])

                elif data["type"] == "counter":
                    if "ok" in data:
                        self.widget_station_infor.label_11.config(text=data["ok"])
                    if "ng" in data:
                        self.widget_station_infor.label_12.config(text=data["ng"])
                    if "all" in data:
                        self.widget_station_infor.label_13.config(text=data["all"])

                elif data["type"] == "ng_point":
                    self.widget_result_check.listNGbox.insert(tk.END, data["text"])

                elif data["type"] == "final_result":
                    result = data["result"]
                    self.widget_result_check.label2.configure(
                        text=result,
                        bg='red' if result == 'NG' else 'green'
                    )
        except Exception as e:
            print("UI loop error:", e)

        self.after(20, self.ui_loop)

    def capture_and_process_vemuc(self, cap, toado, model):
        print(f"capture_and_process_vemuc")
        try:
            ret, frame = cap.read()
            for point in toado:
                crop_image = frame[
                    point["Y"] : point["Y"] + point["SIZE"],
                    point["X"] : point["X"] + point["SIZE"],
                ]
                _name, _prob = model.classify(crop_image)
                print("name:", {_name})
                print("prob: ", {_prob})
                if "NGg" in _name:
                    cv2.rectangle(
                        frame,
                        (point["X"], point["Y"]),
                        (point["X"] + point["SIZE"], point["Y"] + point["SIZE"]),
                        (0, 0, 255),
                        5,
                    )
                    text = f"D_{point['POINT']}"
                    cv2.putText(
                        frame,
                        text,
                        (point["X"], point["Y"]),
                        cv2.FONT_HERSHEY_COMPLEX,
                        1,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                    cao = self.widget_result_check.label_image_1.winfo_height()
                    rong = self.widget_result_check.label_image_1.winfo_width()
                    resized_image = cv2.resize(
                        frame, (rong, cao), interpolation=cv2.INTER_AREA
                    )
                    self.update_image(resized_image)
                    messagebox.showerror(
                        "WARRING!!", "Bút Hết Mực\n\nHãy Thay Bút!!!"
                    )
                    self.gui_kq_vemuc = True
                    self.executor.submit(self.guikqng_vemuc)
                else:
                    cv2.rectangle(
                        frame,
                        (point["X"], point["Y"]),
                        (point["X"] + point["SIZE"], point["Y"] + point["SIZE"]),
                        (0, 255, 0),
                        5,
                    )
                    text = f"D_{point['POINT']}"
                    cv2.putText(
                        frame,
                        text,
                        (point["X"], point["Y"]),
                        cv2.FONT_HERSHEY_COMPLEX,
                        1,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                    cao = self.widget_result_check.label_image_1.winfo_height()
                    rong = self.widget_result_check.label_image_1.winfo_width()
                    resized_image = cv2.resize(
                        frame, (rong, cao), interpolation=cv2.INTER_AREA
                    )
                    self.update_image(resized_image)
                    self.gui_kq_vemuc = True
                    self.executor.submit(self.guikqok_vemuc)

        except:
            print(traceback.format_exc())


    def guikqok(self):
        while self.gui_kq:
            self.ser.write(b'\x33')
            print('send 0x33')
            time.sleep(0.3)

    def guikqng(self):
        while self.gui_kq:
            self.ser.write(b'\x34')
            print('send 0x34')
            time.sleep(0.3)

    def repeat_ink_skip_result(self, acknowledged):
        while not acknowledged.wait(0.3):
            with self.lifecycle:
                if self.closing or acknowledged.is_set():
                    return
                self.ser.write(b"\x35")

    def guikqok_vemuc(self):
        while self.gui_kq_vemuc:
            self.ser.write(b"\x35")
            print("send 0x3555555555555555555")
            time.sleep(0.3)

    def guikqng_vemuc(self):
        while self.gui_kq_vemuc:
            self.ser.write(b"\x36")
            print("send 0x366666666666666666666")
            time.sleep(0.3)

    def update_image(self, frame):
        # Chuyển ảnh từ BGR (OpenCV) sang RGB (Tkinter)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Chuyển đổi ảnh OpenCV sang ảnh PIL
        im_pil = Image.fromarray(image)

        # Chuyển đổi ảnh PIL thành ảnh Tkinter
        imgtk = ImageTk.PhotoImage(image=im_pil)

        # Cập nhật ảnh vào label_image_1
        self.widget_result_check.label_image_1.imgtk = imgtk  # Lưu tham chiếu ảnh
        self.widget_result_check.label_image_1.configure(image=imgtk)  # Cập nhật ảnh mới

    def draw_result_on_frame(self, frame, crop_image, point, _name, _prop, cam,newbox):
        x_new, y_new, size_new = newbox
        is_ok = ('OK' in _name and _prop > 0.8)

        if is_ok:
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)
            self.D_NG=1
            attr_name = f"cam{cam}"  # Tạo tên thuộc tính như cam10_VT2
            widget = getattr(self.widget_buttom, attr_name, None)  # Lấy thuộc tính nếu có
            if widget:
                widget.config(bg='violet', fg='red')

            # ❗ CHỈ GHI DATA – KHÔNG ĐỤNG UI
            self.list_ng.append(crop_image)
            label = f'D{point["POINT"]}_CAM{cam}'
            self.lable_ng.append(label)

            # ✅ ĐẨY SANG UI QUEUE
            self.ui_queue.put({
                "type": "ng_point",
                "text": f"D{point['POINT']}_CAM {cam}"
            })

        # Vẽ box OK / NG
        cv2.rectangle(
            frame,
            (x_new,y_new),
            (x_new + size_new, y_new + size_new),
            color, 5
        )

        cv2.putText(
            frame,
            f"D_{point['POINT']}",
            (point['X'], point['Y'] - 10),
            cv2.FONT_HERSHEY_COMPLEX,
            1, color, 2
        )

    def on_closing(self):
        try:
            self.save_total_check()
        except:
            pass

        self.closing = True
        if self.ink_skip_ack is not None:
            self.ink_skip_ack.set()
        self.gui_kq = self.gui_kq_vemuc = False
        self.ser.close()


        for cap in [self.cap0, self.cap1, self.cap2, self.cap3,
                    self.cap4, self.cap5, self.cap6]:
            try:
                if cap is not None:
                    cap.release()
            except:
                pass

        try:
            self.executor.shutdown(wait=False)
        except:
            pass

        self.destroy()

    def demtime(self):
        def update_timer():
            if self.stop:  # Kiểm tra trạng thái
                self.dem += 1
                self.update_label()
                self.after(1000, update_timer)  # Gọi lại sau 1 giây (1000 ms)

        # Bắt đầu cập nhật
        update_timer()

    def update_label(self):
        self.widget_station_infor.label_6.configure(text=str(self.dem) + " s")

    def show_image_click_list(self, event):
        selected_index = app_ui.widget_result_check.listNGbox.curselection()

        if not selected_index:
            print("Không có mục nào được chọn.")
            return  # Thoát khỏi hàm nếu không có mục nào được chọn

        i = selected_index[0]

        if i >= len(self.list_ng):  # Kiểm tra nếu i vượt quá index hợp lệ
            print(f"Lỗi: chỉ số {i} vượt quá phạm vi của list_ng (độ dài {len(self.list_ng)})")
            return

        # Đóng ảnh trước đó
        cv2.destroyAllWindows()

        # Lấy ảnh
        #
        # từ list_ng
        crop_image = self.list_ng[i]

        # Resize ảnh
        image = cv2.resize(crop_image, (224, 224), interpolation=cv2.INTER_LINEAR)

        # Lấy tên của mục được chọn
        selected_lang = app_ui.widget_result_check.listNGbox.get(i)

        # Hiển thị ảnh
        cv2.imshow(selected_lang, image)
        cv2.waitKey(1)

    def check_barcode(self, even=None):
        self.ser.write(b'\x31')
        print('send x31')

    def print_running_threads(self):
        threads = threading.enumerate()  # Lấy danh sách các luồng đang chạy
        print(f"🧵 Số luồng đang chạy: {len(threads)}")

    def read_serial(self):
        print('cho cum vao an start')
        while not self.closing:
            try:
                data = self.ser.read(1)
                if self.closing:
                    break
                if data == b'\x01':  # kiem tra ket noi
                    print(f'data={data}')
                    data = 0
                    self.ser.write(b'\x30')
                    resetmaunutan = threading.Thread(target=self.doimau)
                    resetmaunutan.start()


                if data == b'\x02':  # bắt đầu check
                    print(f'data={data}')
                    data = 0
                    print(f'data={data}')
                    with self.lifecycle:
                        if self.closing or self.gui_kq or (self.cycle_job and not self.cycle_job.done()):
                            continue
                        self.starting_cycle = True
                    try:
                        if self.lanan == 0:
                            self.lanan = 1
                            self.check_all_camera()
                        else:
                            self.thuchien()
                    finally:
                        with self.lifecycle:
                            self.starting_cycle = False

                if data == b"\x06":  # th check muc
                    with self.lifecycle:
                        if self.closing or self.gui_kq_vemuc or (self.ink_job and not self.ink_job.done()):
                            continue
                        if self.model_vachmuc is None:
                            self.ser.write(b"\x38")
                            self.gui_kq_vemuc = True
                            self.ink_skip_ack = threading.Event()
                            self.ser.write(b"\x35")
                            print("PLC 0x06: bỏ qua đo mực theo cấu hình; đã gửi 0x38, 0x35, chờ 0x07")
                            self.executor.submit(self.repeat_ink_skip_result, self.ink_skip_ack)
                            continue
                        print(f"data={data}")
                        self.ser.write(b"\x38")
                        data = 0
                        self.ink_job = self.executor.submit(
                            self.capture_and_process_vemuc,
                            self.cam_map['cam3'],
                            self.toado_vemuc,
                            self.model_vachmuc,
                        )

                if self.gui_kq:
                    if data == b'\x05':
                        data = 0
                        print('Nhận tín hiệu check kết thúc')
                        self.gui_kq = False

                if self.gui_kq_vemuc:
                    if data == b'\x07':
                        data = 0
                        with self.lifecycle:
                            if self.ink_skip_ack is not None:
                                self.ink_skip_ack.set()
                                self.ink_skip_ack = None
                            self.gui_kq_vemuc = False
                        print("PLC 0x07: hoàn tất bước mực")

            except:
                print(traceback.format_exc())

    def doimau(self):
        cam_vt_list = [0,1,2,3,4,5,6]

        for cam in cam_vt_list:
            attr_name = f"cam{cam}"
            widget = getattr(self.widget_buttom, attr_name, None)
            if widget:
                widget.config(bg='green', fg='yellow')
            else:
                print(f"Không tìm thấy widget: {attr_name}")

    def kiemtra_xoafile(self,duongdan):
        danh_sach_file = os.listdir(duongdan)
        for tenfile in danh_sach_file:
            duong_dan_file = os.path.join(duongdan, tenfile)
            print(duong_dan_file)
            thoi_gian_tao = os.path.getctime(duong_dan_file)
            ngay_tao = datetime.fromtimestamp(thoi_gian_tao)
            print(ngay_tao)
            ngayconlai = datetime.now() - ngay_tao
            if datetime.now() - ngay_tao > timedelta(14):
                print(f'{duong_dan_file} qua lau')
                shutil.rmtree(duong_dan_file)
                print(f'{duong_dan_file}_da xoa')
            else:
                print(f'{duong_dan_file}_chua du ngay con {timedelta(14) - ngayconlai}')


if __name__ == '__main__':
    app_ui = Main_Application()
    thread_nhan = threading.Thread(target=app_ui.read_serial)
    thread_nhan.start()
    app_ui.widget_result_check.listNGbox.bind('<<ListboxSelect>>', app_ui.show_image_click_list)
    app_ui.protocol("WM_DELETE_WINDOW", app_ui.on_closing)
    app_ui.mainloop()
    if app_ui.restart_requested:
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
