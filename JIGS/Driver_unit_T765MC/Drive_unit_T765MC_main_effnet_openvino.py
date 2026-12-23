# from pylibdmtx.pylibdmtx import decode
# from queue import Empty
# from concurrent.futures import as_completed
from datetime import datetime, time as dt_time, timedelta
import tkinter as tk
import cv2
import os
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import openvino as ov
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


class ResultCheck(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.grid()
        self.rowconfigure(0, minsize=10, weight=1)
        self.rowconfigure(1, minsize=100, weight=1)
        self.rowconfigure(2, minsize=10, weight=1)
        self.rowconfigure(3, minsize=100, weight=1)
        self.columnconfigure(0, minsize=500, weight=1)
        self.columnconfigure(1, minsize=100, weight=1)
        self.columnconfigure(2, minsize=100, weight=1)
        self.columnconfigure(3, minsize=200, weight=1)

        self.label_image_1 = tk.Label(self, text="Hãy Cho Cụm Vào!!", font=("Arial", 50), fg='blue', width=0,
                                      borderwidth=1, relief='solid')
        self.label_image_1.grid(row=0, column=0, sticky=tk.N + tk.S + tk.E + tk.W, rowspan=4, columnspan=3)

        self.label1 = tk.Label(self, text="RESULT", font=("Arial BOLD", 15), borderwidth=1, relief='solid', bg='yellow')
        self.label1.grid(row=0, column=3, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label2 = tk.Label(self, text="None", font=("Arial", 50), bg='orange')
        self.label2.grid(row=1, column=3, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label3 = tk.Label(self, text="NG POINT", font=("Arial BOLD", 15), borderwidth=1, relief='solid',
                               bg='yellow')
        self.label3.grid(row=2, column=3, sticky=tk.N + tk.S + tk.E + tk.W)

        self.listNGbox = tk.Listbox(self, selectmode=tk.SINGLE, bg='pink', borderwidth=1, relief='solid', heigh=15,
                                    selectbackground='red')
        self.listNGbox.grid(row=3, column=3, sticky=tk.N + tk.S + tk.E + tk.W)

        self.scroll = tk.Scrollbar(self, orient=tk.VERTICAL, borderwidth=1, relief='solid')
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
        self.label_4 = tk.Label(self, text="DRIVER T765MC", font=("bold", 20), fg='gray')
        self.label_4.grid(column=1, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_2 = tk.Label(self, text="Body No:", font=("Arial", 20), fg='orange')
        self.label_2.grid(column=2, row=0, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_5 = tk.Label(self, text="None", font=("Arial", 20))
        self.label_5.grid(column=3, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_3 = tk.Label(self, text="Time check:", font=("Arial", 20), fg='orange')
        self.label_3.grid(column=0, row=1, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_6 = tk.Label(self, text="00", font=("Arial", 20))
        self.label_6.grid(column=1, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_20 = tk.Label(self, text="Destination:", font=("Arial", 20), fg='orange')
        self.label_20.grid(column=2, row=1, sticky=tk.N + tk.S + tk.E + tk.W)
        self.label_7 = tk.Label(self, text="None", font=("Arial", 20))
        self.label_7.grid(column=3, row=1, sticky=tk.N + tk.S + tk.E + tk.W)

        self.label_8 = tk.Label(self, text="Q'ty OK", font=("Arial", 20), fg='green')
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

        self.label_18 = tk.Label(self, text=" ", font=("Arial", 20), fg='blue')
        self.label_18.grid(column=7, row=0, sticky=tk.N + tk.S + tk.E + tk.W)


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

        self.cam0 = tk.Button(self, text="CAM 0", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam0)
        self.cam0.grid(column=0, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.cam1 = tk.Button(self, text="CAM 1", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam1)
        self.cam1.grid(column=1, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.cam2 = tk.Button(self, text="CAM 2", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam2)
        self.cam2.grid(column=2, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.cam3 = tk.Button(self, text="CAM 3", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam3)
        self.cam3.grid(column=3, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.cam4 = tk.Button(self, text="CAM 4", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam4)
        self.cam4.grid(column=4, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.cam5 = tk.Button(self, text="CAM 5", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam5)
        self.cam5.grid(column=5, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.cam6 = tk.Button(self, text="CAM 6", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam6)
        self.cam6.grid(column=6, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

        self.cam7 = tk.Button(self, text="CAM 7", fg='YELLOW', bg='green', width=10, height=2, command=self.hienthicam7)
        self.cam7.grid(column=7, row=0, sticky=tk.N + tk.S + tk.E + tk.W)

    def xlcam0(self):
        pass

    def hienthicam0(self):
        print('hienthicam0')
        try:
            if app_ui.so_nut_an[0] is not None:
                cv2.putText(app_ui.so_nut_an[0], 'CAM 0', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2,
                            cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[0], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new
            else:
                print("Camera 0 image is not available.")
        except:
            print(traceback.format_exc())

    def hienthicam1(self):
        print('hienthicam1')
        try:
            if app_ui.so_nut_an[1] is not None:
                cv2.putText(app_ui.so_nut_an[1], 'CAM 1', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2, cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[1], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new  # Giữ tham chiếu để tránh bị xóa bởi garbage collector
            else:
                print("Camera 1 image is not available.")
        except:
            print(traceback.format_exc())

    def hienthicam2(self):
        print('hienthicam2')
        try:
            if app_ui.so_nut_an[2] is not None:
                cv2.putText(app_ui.so_nut_an[2], 'CAM 2', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2, cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[2], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new
            else:
                print("Camera 2 image is not available.")
        except:
            print(traceback.format_exc())

    def hienthicam3(self):
        print('hienthicam3')
        try:
            if app_ui.so_nut_an[3] is not None:
                cv2.putText(app_ui.so_nut_an[3], 'CAM 3', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2, cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[3], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new  # Giữ tham chiếu để tránh bị xóa bởi garbage collector
            else:
                print("Camera 3 image is not available.")
        except:
            print(traceback.format_exc())

    def hienthicam4(self):
        print('hienthicam4')
        try:
            if app_ui.so_nut_an[4] is not None:
                cv2.putText(app_ui.so_nut_an[4], 'CAM 4', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2, cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[4], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new  # Giữ tham chiếu để tránh bị xóa bởi garbage collector
            else:
                print("Camera 4 image is not available.")
        except:
            print(traceback.format_exc())

    def hienthicam5(self):
        print('hienthicam5')
        try:
            if app_ui.so_nut_an[5] is not None:
                cv2.putText(app_ui.so_nut_an[5], 'CAM 5', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2, cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[5], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new  # Giữ tham chiếu để tránh bị xóa bởi garbage collector
            else:
                print("Camera 5 image is not available.")
        except:
            print(traceback.format_exc())

    def hienthicam6(self):
        print('hienthicam6')
        try:
            if app_ui.so_nut_an[6] is not None:
                cv2.putText(app_ui.so_nut_an[6], 'CAM 6', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2, cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[6], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new  # Giữ tham chiếu để tránh bị xóa bởi garbage collector
            else:
                print("Camera 6 image is not available.")
        except:
            print(traceback.format_exc())

    def hienthicam7(self):
        print('hienthicam7')
        try:
            if app_ui.so_nut_an[7] is not None:
                cv2.putText(app_ui.so_nut_an[7], 'CAM 7', (100, 100), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 255), 2, cv2.LINE_AA)
                im = cv2.cvtColor(app_ui.so_nut_an[7], cv2.COLOR_BGR2RGB)
                rs_im = cv2.resize(im, (1050, 510))
                ima = Image.fromarray(rs_im)
                new = ImageTk.PhotoImage(ima)
                app_ui.widget_result_check.label_image_1.configure(image=new)
                app_ui.widget_result_check.label_image_1.image = new  # Giữ tham chiếu để tránh bị xóa bởi garbage collector
            else:
                print("Camera 7 image is not available.")
        except:
            print(traceback.format_exc())


class Main_Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.closing = False
        self.reloading = False
        self.restart_requested = False
        self.build_ui()
        self.chup_vi_tri = 0
        self.so_cam_da_chup = 0
        self.camera_counter_lock = threading.Lock()
        self.xl = 0
        self.ng = 0
        self.lanxl = 0
        self.barcodes = None
        # self.databacode=None
        self.queue_xl_anh = queue.Queue()
        self.results_queue = queue.Queue()
        self.list_ng = []
        self.finish = 0
        self.so_nut_an = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        self.stop = False
        self.kq_ng = 0
        self.D_NG = 0
        self.start = False
        self.load_camera_from_ipconfig()
        self.init_all_cameras()
        self.Init_load_all_models()
        self.Init_load_toado()

        # Vùng dò ORB theo ảnh gốc của từng camera, dạng (x, y, width, height).
        # Thêm các vùng vào danh sách tương ứng và đặt ảnh chuẩn tại orb/camNvt1.jpg.
        self.ORB_ROI_LARGE_CAM0_VT1 = [
            {"name": "Vùng 1", "xywh": (804, 101, 721, 515)},
            {"name": "Vùng 2", "xywh": (965, 598, 337, 472)},
            {"name": "Vùng 3", "xywh": (565, 332, 290, 406)},
            {"name": "Vùng 4", "xywh": (654, 800, 180, 252)}
        ]
        self.ORB_ROI_LARGE_CAM1_VT1 = [
            {"name": "Vùng 1", "xywh": (1276, 330, 323, 323)},
            {"name": "Vùng 2", "xywh": (1740, 345, 180, 180)},
            {"name": "Vùng 3", "xywh": (1433, 0, 469, 469)}
        ]
        self.ORB_ROI_LARGE_CAM2_VT1 = [
            {"name": "Vùng 1", "xywh": (484, 124, 529, 378)},
            {"name": "Vùng 2", "xywh": (1032, 177, 180, 180)},
            {"name": "Vùng 3", "xywh": (452, 55, 180, 252)},
            {"name": "Vùng 4", "xywh": (1525, 180, 180, 180)}
        ]
        self.ORB_ROI_LARGE_CAM3_VT1 = [
            {"name": "Vùng 1", "xywh": (470, 633, 484, 346)},
            {"name": "Vùng 2", "xywh": (60, 12, 708, 506)},
            {"name": "Vùng 3", "xywh": (986, 559, 431, 308)},
            {"name": "Vùng 4", "xywh": (98, 605, 337, 337)},
            {"name": "Vùng 5", "xywh": (731, 353, 182, 255)},
            {"name": "Vùng 6", "xywh": (1327, 225, 252, 180)},
            {"name": "Vùng 7", "xywh": (1049, 425, 406, 290)},
            {"name": "Vùng 8", "xywh": (950, 366, 180, 180)},
            {"name": "Vùng 9", "xywh": (867, 864, 252, 180)},
            {"name": "Vùng 10", "xywh": (1569, 850, 252, 180)},
            {"name": "Vùng 11", "xywh": (1644, 638, 180, 252)},
            {"name": "Vùng 12", "xywh": (1327, 225, 252, 180)},
            {"name": "Vùng 13", "xywh": (854, 120, 406, 290)},
            {"name": "Vùng 14", "xywh": (1569, 850, 252, 180)}
        ]
        self.ORB_ROI_LARGE_CAM4_VT1 = [
            {"name": "Vùng 1", "xywh": (732, 403, 644, 644)},
            {"name": "Vùng 2", "xywh": (180, 351, 739, 528)},
            {"name": "Vùng 3", "xywh": (917, 209, 253, 253)}
        ]
        self.ORB_ROI_LARGE_CAM5_VT1 = [
            {"name": "Vùng 1", "xywh": (529, 472, 322, 322)}
        ]
        self.ORB_ROI_LARGE_CAM6_VT1 = [
            {"name": "Vùng 1", "xywh": (377, 566, 662, 473)},
            {"name": "Vùng 2", "xywh": (794, 216, 333, 238)},
            {"name": "Vùng 3", "xywh": (240, 218, 657, 469)},
            {"name": "Vùng 4", "xywh": (1332, 725, 252, 180)},
            {"name": "Vùng 5", "xywh": (1195, 167, 290, 406)},
            {"name": "Vùng 6", "xywh": (1491, 260, 180, 252)},
            {"name": "Vùng 7", "xywh": (996, 616, 180, 252)},
            {"name": "Vùng 8", "xywh": (1630, 483, 290, 406)},
            {"name": "Vùng 9", "xywh": (981, 0, 252, 180)}
        ]
        self.ORB_ROI_LARGE_CAM7_VT1 = [
            {"name": "Vùng 1", "xywh": (221, 799, 252, 180)},
            {"name": "Vùng 2", "xywh": (542, 180, 290, 290)},
            {"name": "Vùng 3", "xywh": (267, 401, 180, 180)}
        ]

        self.Init_orb()
        self.Init_load_orb()
        self.lable_ng = None
        self.qty_ok = 0
        self.qty_ng = 0
        self.qty_all = 0
        self.start_time = None
        self.lable_ng = []
        self.ng_points = []  # Danh sách điểm lỗi (nếu có)
        self.gui_kq = False
        self.gui_kq_cam8 = False
        self.cam_ng_set = set()
        self.ser = serial.Serial(port='COM1', baudrate=9600, timeout=10)
        self.xoafile()
        self.load_total_check()
        self.last_reset_date = datetime.now().date()  # Theo dõi ngày reset cuối
        # Khởi chạy thread kiểm tra 7h30
        reset_thread = threading.Thread(target=self.check_reset_at_7h30, daemon=True)
        reset_thread.start()

        self.executor = ThreadPoolExecutor(max_workers=30)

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
            json.dump(data, f)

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
                self.cam7 = int(lines[7].strip().split(':')[1])
                self.cam8 = int(lines[8].strip().split(':')[1])

                print(f'{self.cam0},{self.cam1},{self.cam2},{self.cam3},{self.cam4},{self.cam5},{self.cam6},{self.cam7}')
        except:
            print(traceback.format_exc())

    def load_toado(self, path):
        with open(path) as f:
            lines = f.readlines()[0:]
            return [json.loads(line.strip()) for line in lines]

    def Init_load_toado(self):
        try:
            with ThreadPoolExecutor(max_workers=20) as executor:
                self.toado_c0_sim = executor.submit(self.load_toado, 'point_config/cam0vt1.txt').result()
                self.toado_c1_sim = executor.submit(self.load_toado, 'point_config/cam1vt1.txt').result()
                self.toado_c2_sim = executor.submit(self.load_toado, 'point_config/cam2vt1.txt').result()
                self.toado_c3_sim = executor.submit(self.load_toado, 'point_config/cam3vt1.txt').result()
                self.toado_c4_sim = executor.submit(self.load_toado, 'point_config/cam4vt1.txt').result()
                self.toado_c5_sim = executor.submit(self.load_toado, 'point_config/cam5vt1.txt').result()
                self.toado_c6_sim = executor.submit(self.load_toado, 'point_config/cam6vt1.txt').result()
                self.toado_c7_sim = executor.submit(self.load_toado, 'point_config/cam7vt1.txt').result()
                self.toado_c8_sim = executor.submit(self.load_toado, 'point_config/cam8vt1.txt').result()  # check muc

        except:
            print(traceback.format_exc())

    def Init_orb(self):
        self.orb = cv2.ORB_create(nfeatures=500, fastThreshold=10, edgeThreshold=15)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def Init_load_orb(self):
        self.orb_references = {}
        reference_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orb")
        for cam in range(8):
            if not getattr(self, f"ORB_ROI_LARGE_CAM{cam}_VT1"):
                continue
            path = os.path.join(reference_dir, f"cam{cam}.jpg")
            reference = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if os.path.isfile(path) else None
            if reference is None:
                print(f"[ORB] CAM{cam}: không đọc được ảnh chuẩn {path}; dùng tọa độ gốc")
                continue
            self.orb_references[cam] = reference

    def compute_orb_dxdy(self, cam, frame):
        gray_ref = self.orb_references.get(cam)
        if gray_ref is None:
            return []
        gray_new = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray_new.shape != gray_ref.shape:
            print(f"[ORB] CAM{cam}: kích thước ảnh khác ảnh chuẩn; dùng tọa độ gốc")
            return []

        height, width = gray_ref.shape
        zones = []
        for zone in getattr(self, f"ORB_ROI_LARGE_CAM{cam}_VT1"):
            x, y, w, h = zone["xywh"]
            name = zone.get("name", zone["xywh"])
            if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
                print(f"[ORB] CAM{cam} {name}: vùng dò nằm ngoài ảnh; bỏ qua vùng")
                continue
            ref_zone = gray_ref[y:y + h, x:x + w]
            new_zone = gray_new[y:y + h, x:x + w]
            kp1, des1 = self.orb.detectAndCompute(ref_zone, None)
            kp2, des2 = self.orb.detectAndCompute(new_zone, None)
            if des1 is None or des2 is None:
                print(f"[ORB] CAM{cam} {name}: thiếu đặc trưng ORB; bỏ qua vùng")
                continue
            matches = self.bf.match(des1, des2)
            if len(matches) < 20:
                print(f"[ORB] CAM{cam} {name}: chỉ ghép được {len(matches)} điểm; bỏ qua vùng")
                continue
            dxs, dys = [], []
            for match in matches:
                x1, y1 = kp1[match.queryIdx].pt
                x2, y2 = kp2[match.trainIdx].pt
                dxs.append(x2 - x1)
                dys.append(y2 - y1)
            zones.append({**zone, "dxdy": (float(np.median(dxs)), float(np.median(dys)))})
        return zones

    @staticmethod
    def draw_orb_zones(image, zones, cam):
        for zone in zones:
            x, y, w, h = zone["xywh"]
            dx, dy = zone["dxdy"]
            color = (0, 255, 255) if abs(dx) < 1 and abs(dy) < 1 else (255, 255, 0)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                image, f"CAM{cam} dx={dx:.1f}, dy={dy:.1f}",
                (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 1, cv2.LINE_AA,
            )

    @staticmethod
    def align_inspection_point(point, zones, frame_shape):
        size = point["SIZE"]
        cx = point["X"] + size / 2
        cy = point["Y"] + size / 2
        dx, dy = 0.0, 0.0
        for zone in zones:
            zx, zy, zw, zh = zone["xywh"]
            if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                dx, dy = zone["dxdy"]
                break

        height, width = frame_shape[:2]
        new_x = max(0, min(int(point["X"] + dx), width - size))
        new_y = max(0, min(int(point["Y"] + dy), height - size))
        return {**point, "X": new_x, "Y": new_y}

    def build_ui(self):
        # self.start = time.time()
        self.title("Jig check Driver Unit T765MC")
        self.geometry('1200x900')
        self.grid()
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

        bar = tk.Menu(self)
        menu = tk.Menu(bar, tearoff=False)
        menu.add_command(label="Reload model", command=self.reload_models)
        menu.add_command(label="Reload chương trình", command=self.reload_program)
        bar.add_cascade(label="Reload", menu=menu)
        self.configure(menu=bar)
        self.reload_menu = menu

    def prepare_models(self):
        paths = {
            "model_c0_d0_sim": "cam0_1",
            "model_c0_d1_sim": "cam0_2",
            "model_c0_d2_sim": "cam0_3",
            "model_c1_d0_sim": "cam1_0",
            "model_c1_d1_sim": "cam1_1",
            "model_c2_d0_sim": "cam2_1",
            "model_c2_d1_sim": "cam2_2",
            "model_c2_d2_sim": "cam2_3",
            "model_c3_d0_sim": "cam3_0",
            "model_c3_d1_sim": "cam3_2",
            "model_c3_d2_sim": "cam3_3",
            "model_c3_d3_sim": "cam3_4",
            "model_c3_d4_sim": "cam3_5",
            "model_c3_d5_sim": "cam3_6",
            "model_c3_d6_sim": "cam3_7",
            "model_c3_d7_sim": "cam3_8",
            "model_c4_d0_sim": "cam4_1",
            "model_c4_d1_sim": "cam4_2",
            "model_c4_d2_sim": "cam4_3",
            "model_c5_d0_sim": "cam5_0",
            "model_c6_d0_sim": "cam6_1",
            "model_c6_d1_sim": "cam6_2",
            "model_c6_d2_sim": "cam6_3",
            "model_c6_d3_sim": "cam6_4",
            "model_c6_d4_sim": "cam6_5",
            "model_c6_d5_sim": "cam6_6",
            "model_c7_d0_sim": "cam7_0",
            "model_c8_sim": "cam8_1406",
        }
        core = ov.Core()
        core.set_property({"ENABLE_MMAP": False})
        loaded = {}
        for key, stem in paths.items():
            path = BASE_DIR / "openvino_effnet" / stem / "model.xml"
            # CAM8 hiện dùng phản hồi PLC trực tiếp theo cấu hình của trạm.
            if key == "model_c8_sim" and not path.parent.exists():
                loaded[key] = None
                continue
            try:
                model = OpenVinoClassifier(path, core)
                model.classify(np.zeros((model.size, model.size, 3), np.uint8))
            except Exception as exc:
                raise RuntimeError(f"{path}: {exc}") from exc
            loaded[key] = model
        return loaded

    def Init_load_all_models(self):
        vars(self).update(self.prepare_models())

    def busy(self):
        return self.start or self.stop or self.gui_kq or self.gui_kq_cam8

    def reload_models(self):
        if self.reloading or self.closing:
            return
        self.reloading = True
        future = self.executor.submit(self.prepare_models)
        self.reload_menu.entryconfigure(0, state="disabled", label="Đang nạp model…")
        self.reload_menu.entryconfigure(1, state="disabled")

        def finish():
            if self.closing:
                return
            if not future.done() or self.busy():
                self.after(200, finish)
                return
            try:
                vars(self).update(future.result())
            except Exception as exc:
                messagebox.showerror("Giữ model cũ", str(exc), parent=self)
            else:
                messagebox.showinfo("Reload", "Đã nạp lại model.", parent=self)
            finally:
                self.reloading = False
                self.reload_menu.entryconfigure(0, state="normal", label="Reload model")
                self.reload_menu.entryconfigure(1, state="normal")
        self.after(200, finish)

    def reload_program(self):
        if self.reloading or self.closing:
            return
        if self.busy():
            messagebox.showwarning("Reload", "Hãy đợi kết thúc chu kỳ và xác nhận PLC.", parent=self)
            return
        if not messagebox.askyesno("Reload chương trình", "Khởi động lại T765MC và kết nối lại thiết bị?", parent=self):
            return
        if self.busy():
            messagebox.showwarning("Reload", "Trạm đang kiểm tra.", parent=self)
            return
        try:
            compile(Path(__file__).read_bytes(), __file__, "exec")
        except (OSError, SyntaxError, ValueError) as exc:
            messagebox.showerror("Lỗi mã nguồn", str(exc), parent=self)
            return
        self.restart_requested = True
        self.on_closing()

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

    def kiemtra_xoafile(self,duongdan):
        danh_sach_file = os.listdir(duongdan)
        for tenfile in danh_sach_file:
            duong_dan_file = os.path.join(duongdan, tenfile)
            print(duong_dan_file)
            thoi_gian_tao = os.path.getctime(duong_dan_file)
            ngay_tao = datetime.fromtimestamp(thoi_gian_tao)
            print(ngay_tao)
            ngayconlai = datetime.now() - ngay_tao
            if datetime.now() - ngay_tao > timedelta(15):
                print(f'{duong_dan_file} qua lau')
                shutil.rmtree(duong_dan_file)
                print(f'{duong_dan_file}_da xoa')
            else:
                print(f'{duong_dan_file}_chua du ngay con {timedelta(15) - ngayconlai}')

    def xoafile(self):
        duongdan = r"E:\save_all_file"
        duongdan1 = r"E:\save_file_ng"
        self.kiemtra_xoafile(duongdan)
        self.kiemtra_xoafile(duongdan1)

    def init_all_cameras(self):
        with ThreadPoolExecutor(max_workers=8) as executor:  # Đảm bảo số worker đúng
            self.cap0, self.cap1, self.cap2, self.cap3, self.cap4, \
            self.cap5, self.cap6, self.cap7, self.cap8 = executor.map(
                self.Init_camera,
                [self.cam0, self.cam1, self.cam2, self.cam3, self.cam4,
                 self.cam5, self.cam6, self.cam7, self.cam8])

    def thuchien(self, event=None):
            if self.closing or self.busy():
                return
            try:
                cv2.destroyAllWindows()
                self.start = True
                self.start_time = time.time()
                self.widget_result_check.label_image_1.configure(text="Starting check", image='')
                self.widget_station_infor.label_5.configure(text="NONE", fg='blue')
                self.widget_result_check.label2.configure(text="None", bg='blue')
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
                self.finish = 0
                self.kq_ng = 0
                self.stop = True
                self.barcodes = None
                # self.databacode = None
                self.lable_ng = []
                print(f'xllllllllllllllll={self.lanxl}')
                self.executor.submit(self.process_camera_1)
                dem_time = threading.Thread(target=self.demtime)
                dem_time.start()
            except:
                print(traceback.format_exc())

    def process_camera_1(self):
        try:
            print('process_camera_1')
            if len(self.list_ng) > 0:
                self.list_ng.clear()

            if self.so_cam_da_chup > 0:
                self.so_cam_da_chup = 0

            modelcam0 = (self.model_c0_d0_sim, self.model_c0_d1_sim, self.model_c0_d2_sim)
            modelcam1 = (self.model_c1_d0_sim, self.model_c1_d1_sim)
            modelcam2 = (self.model_c2_d0_sim, self.model_c2_d1_sim, self.model_c2_d2_sim)
            modelcam3 = (self.model_c3_d0_sim, self.model_c3_d1_sim, self.model_c3_d2_sim, self.model_c3_d3_sim,
                         self.model_c3_d4_sim, self.model_c3_d5_sim, self.model_c3_d6_sim, self.model_c3_d7_sim)
            modelcam4 = (self.model_c4_d0_sim, self.model_c4_d1_sim, self.model_c4_d2_sim)
            modelcam5 = self.model_c5_d0_sim
            modelcam6 = (self.model_c6_d0_sim, self.model_c6_d1_sim, self.model_c6_d2_sim, self.model_c6_d3_sim,
                         self.model_c6_d4_sim, self.model_c6_d5_sim)
            modelcam7 = self.model_c7_d0_sim

            self.executor.submit(self.capture_and_process, 0, self.cap0, self.toado_c0_sim, *modelcam0)
            self.executor.submit(self.capture_and_process, 1, self.cap1, self.toado_c1_sim, *modelcam1)
            self.executor.submit(self.capture_and_process, 2, self.cap2, self.toado_c2_sim, *modelcam2)
            self.executor.submit(self.capture_and_process, 3, self.cap3, self.toado_c3_sim, *modelcam3)
            self.executor.submit(self.capture_and_process, 4, self.cap4, self.toado_c4_sim, *modelcam4)
            self.executor.submit(self.capture_and_process, 5, self.cap5, self.toado_c5_sim, modelcam5)
            self.executor.submit(self.capture_and_process, 6, self.cap6, self.toado_c6_sim, *modelcam6)
            self.executor.submit(self.capture_and_process, 7, self.cap7, self.toado_c7_sim, modelcam7)

        except:
            print(traceback.format_exc())

    def capture_and_process(self, cam_so, cap, toado, *models):
        print(f'cam {cam_so}')
        try:
            ret, _ = cap.read()
            if ret:
                ret, frame = cap.read()
                self.queue_xl_anh.put((frame, cam_so, toado, *models))
                self.so_cam_da_chup += 1
                self.save_picture(cam_so, frame)
                print(f'so cam da chup {self.so_cam_da_chup}')
                if self.so_cam_da_chup == 8:
                    self.so_cam_da_chup = 0
                    print('chup du 8 cam')
                    self.executor.submit(self.xl_queue)
                    self.finish = 1
            else:
                print(f'khong doc dươc cam {cam_so}')
                messagebox.showinfo("Cảnh Báo !!", f"Cam {cam_so} NG")

        except:
            print(traceback.format_exc())

    def capture_and_process_cam8(self, cap, toado, model):
        print(f'capture_and_process_cam8')
        try:
            ret, _ = cap.read()
            if ret:
                ret, frame = cap.read()
                for point in toado:
                    crop_image = frame[point["Y"]:point["Y"] + point["SIZE"], point["X"]:point["X"] + point["SIZE"]]
                    _name, _prob = model.classify(crop_image)
                    self.executor.submit(self.guikqok_cam8)
                    # if 'NG' in _name:
                    #     cv2.rectangle(frame, (point['X'], point['Y']),
                    #                   (point['X'] + point['SIZE'], point['Y'] + point['SIZE']),
                    #                   (0, 0, 255), 5)
                    #     text = f"D_{point['POINT']}"
                    #     cv2.putText(frame, text, (point['X'], point['Y']),
                    #                 cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 1, cv2.LINE_AA)
                    #     cao = self.widget_result_check.label_image_1.winfo_height()
                    #     rong = self.widget_result_check.label_image_1.winfo_width()
                    #     # Resize ảnh theo kích thước widget
                    #     resized_image = cv2.resize(frame, (rong, cao), interpolation=cv2.INTER_AREA)
                    #     self.update_image(resized_image)
                    #     self.gui_kq_cam8 = True
                    #     self.executor.submit(self.guikqng_cam8)
                    #     # messagebox.showerror("WARRING!!", "Bút Hết Mực\n\nHãy Thay Bút!!!")
                    #     return
                    #
                    # else:
                    #     cv2.rectangle(frame, (point['X'], point['Y']),
                    #                   (point['X'] + point['SIZE'], point['Y'] + point['SIZE']),
                    #                   (0, 255, 0), 5)
                    #     text = f"D_{point['POINT']}"
                    #     cv2.putText(frame, text, (point['X'], point['Y']),
                    #                 cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 1, cv2.LINE_AA)
                    #     cao = self.widget_result_check.label_image_1.winfo_height()
                    #     rong = self.widget_result_check.label_image_1.winfo_width()
                    #     # Resize ảnh theo kích thước widget
                    #     resized_image = cv2.resize(frame, (rong, cao), interpolation=cv2.INTER_AREA)
                    #     self.update_image(resized_image)
                    #     self.gui_kq_cam8 = True

                    #     return

            else:
                print(f'khong doc dươc cam 8')
                messagebox.showinfo("Cảnh Báo !!", f"Cam 8 NG")

        except:
            print(traceback.format_exc())

    def save_picture(self, cam, frame):
        try:
            if frame is None or frame.size == 0:
                print("Không thể lưu - Frame rỗng")
                return

            base_path = r"E:\save_all_file"
            current_date = datetime.now().strftime("%Y-%m-%d")

            folder_name = f'cam{cam}'

            # Tạo đường dẫn lưu trữ: F:\save_all_file\<Ngày>\<Barcode>
            save_path = os.path.join(base_path, current_date, folder_name)
            os.makedirs(save_path, exist_ok=True)

            # Tạo tên file với timestamp (để tránh trùng lặp)
            timestamp = datetime.now().strftime("%H%M%S_%f")[:-3]
            filename = f"{timestamp}.jpg"
            file_path = os.path.join(save_path, filename)

            cv2.imwrite(file_path, frame)
            print(f"Đã lưu ảnh camera {cam} tại: {file_path}")

        except Exception as e:
            print(f"Lỗi khi lưu ảnh camera {cam}: {str(e)}")
            traceback.print_exc()

    def save_picture_ng(self, cam, frame):
        try:
            if frame is None or frame.size == 0:
                print("Không thể lưu ảnh NG - Frame rỗng")
                return

            base_path = r"E:\save_file_ng"
            current_date = datetime.now().strftime("%Y-%m-%d")

            folder_name = f'cam{cam}'

            save_path = os.path.join(base_path, current_date, folder_name, "NG_images")
            os.makedirs(save_path, exist_ok=True)

            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"NG_cam{cam}_{timestamp}.jpg"
            file_path = os.path.join(save_path, filename)

            cv2.imwrite(file_path, frame)
            print(f"Đã lưu ảnh NG camera {cam} tại: {file_path}")

        except Exception as e:
            print(f"Lỗi khi lưu ảnh NG camera {cam}: {str(e)}")
            traceback.print_exc()
    # def save_picture(self, cam, frame):
    #     try:
    #         # Lấy ngày hiện tại theo định dạng YYYY-MM-DD
    #         current_date = datetime.now().strftime("%Y-%m-%d")
    #
    #         # Đường dẫn chính
    #         path = r"C:\Users\User\Desktop\saveall"
    #
    #         # Tạo thư mục theo ngày
    #         date_folder = os.path.join(path, current_date)
    #         os.makedirs(date_folder, exist_ok=True)
    #
    #         # Tạo thư mục camera trong thư mục ngày
    #         cam_folder = os.path.join(date_folder, f'cam{cam}')
    #         os.makedirs(cam_folder, exist_ok=True)
    #
    #         # # Tạo thư mục vị trí trong thư mục camera
    #         # position_folder = os.path.join(cam_folder, f'VT_{self.chup_vi_tri}')
    #         # os.makedirs(position_folder, exist_ok=True)
    #
    #         # Lấy danh sách các tệp ảnh hiện có trong thư mục vị trí
    #         files = glob.glob(os.path.join(cam_folder, '*.jpg'))
    #
    #         # Tạo tên file mới dựa trên số lượng tệp hiện tại
    #         new_file_name = os.path.join(cam_folder, f'{len(files) + 1}.jpg')
    #
    #         # Lưu ảnh
    #         cv2.imwrite(new_file_name, frame)
    #     except:
    #         print(traceback.format_exc())
    #
    # def save_picture_ng(self, so_nut_an, frame):
    #     try:
    #         # Lấy ngày hiện tại theo định dạng YYYY-MM-DD
    #         current_date = datetime.now().strftime("%Y-%m-%d")
    #
    #         # Đường dẫn chính
    #         path = r"C:\Users\User\Desktop\saveng"
    #
    #         # Tạo thư mục theo ngày
    #         date_folder = os.path.join(path, current_date)
    #         os.makedirs(date_folder, exist_ok=True)
    #
    #         # Tạo thư mục camera
    #         cam_folder = os.path.join(date_folder, f'cam{so_nut_an}')
    #         os.makedirs(cam_folder, exist_ok=True)
    #
    #         # # Tạo thư mục theo vị trí trong thư mục camera
    #         # position_folder = os.path.join(cam_folder, f'VT_{self.chup_vi_tri}')
    #         # os.makedirs(position_folder, exist_ok=True)
    #
    #         # Lấy danh sách các tệp ảnh hiện có trong thư mục vị trí
    #         files = glob.glob(os.path.join(cam_folder, '*.jpg'))
    #
    #         # Tạo tên file mới dựa trên số lượng tệp hiện tại
    #         new_file_name = os.path.join(cam_folder, f'{len(files) + 1}.jpg')
    #
    #         # Lưu ảnh
    #         cv2.imwrite(new_file_name, frame)
    #     except:
    #         print(traceback.format_exc())

    def xl_queue(self):
        print('xl_queue')
        try:
            while not self.queue_xl_anh.empty():
                self.process_image(*self.queue_xl_anh.get())
        except:
            print(traceback.format_exc())

    def process_image(self, frame, cam, toado, *models):
        self.lanxl += 1
        print(f'lan xu ly= {self.lanxl}')
        try:
            print(f'Processing image from camera {cam}.')
            zones = self.compute_orb_dxdy(cam, frame)
            processed_frame = frame.copy()
            self.draw_orb_zones(processed_frame, zones, cam)
            for configured_point in toado:
                point = self.align_inspection_point(configured_point, zones, frame.shape)
                print(f'point :{point}')
                x, y, size = point["X"], point["Y"], point["SIZE"]
                crop_image = frame[y:y + size, x:x + size].copy()
                model = None
                if cam == 0:
                    if point["POINT"] in [1, 2, 3, 4, 5]:
                        model = models[0]

                    if point["POINT"] in [6, 7, 8, 9, 10]:
                        model = models[1]

                    if point["POINT"] in [11, 12, 13]:
                        model = models[2]

                elif cam == 1:
                    if point["POINT"] in [1, 2, 3]:
                        model = models[0]

                    if point["POINT"] in [4, 5, 6]:
                        model = models[1]

                elif cam == 2:
                    if point["POINT"] in [1, 2]:
                        model = models[0]

                    if point["POINT"] in [3, 4]:
                        model = models[1]

                    if point["POINT"] in [5, 6]:
                        model = models[2]

                elif cam == 3:
                    if point["POINT"] in [1, 2, 4, 5, 16]:
                        model = models[0]

                    if point["POINT"] in [6, 7, 8, 9, 10]:
                        model = models[1]

                    if point["POINT"] in [11, 12, 13, 14, 15]:
                        model = models[2]

                    if point["POINT"] in [17, 19, 20, 24]:
                        model = models[3]

                    if point["POINT"] in [18, 21, 22, 23, 25]:
                        model = models[4]

                    if point["POINT"] in [26, 27, 28, 29, 30]:
                        model = models[5]

                    if point["POINT"] in [31]:
                        model = models[6]

                    if point["POINT"] in [3]:
                        model = models[7]

                elif cam == 4:
                    if point["POINT"] in [1, 2, 3, 4, 5]:
                        model = models[0]

                    if point["POINT"] in [6, 7, 8, 9, 10]:
                        model = models[1]

                    if point["POINT"] in [11, 12, 13]:
                        model = models[2]

                elif cam == 5:
                    if point["POINT"] in [1, 2, 3, 4]:
                        model = models[0]

                elif cam == 6:
                    if point["POINT"] in [1, 2, 3, 4, 5]:
                        model = models[0]

                    if point["POINT"] in [6, 7, 8, 9]:
                        model = models[1]

                    if point["POINT"] in [11, 13, 14, 15]:
                        model = models[2]

                    if point["POINT"] in [16, 17, 18, 19, 20]:
                        model = models[3]

                    if point["POINT"] in [22]:
                        model = models[4]

                    if point["POINT"] in [21]:
                        model = models[5]

                elif cam == 7:
                    if point["POINT"] in [1, 2, 3]:
                        model = models[0]

                try:
                    _name, _prob = model.classify(crop_image)
                except Exception as exc:
                    print(f"CAM{cam} D{point['POINT']}: {exc}")
                    _name, _prob = "NG_AI_ERROR", 0.0
                status_icon = "✅" if "OK" in _name and _prob > 0.7 else "❌"
                print(
                    f"{status_icon} CAM{cam}_D{point['POINT']} | | Result: {_name} | Prob: {_prob} ({_prob * 100:.2f}%)")
                # self.results_list.append((point, crop_image, _name, _prob, cam))
                self.results_queue.put((processed_frame, point, crop_image, _name, _prob, cam))

                if len(self.lable_ng) > 0:
                    try:
                        self.lable_ng.sort(key=lambda x: int(x.split('_')[1][3:]))
                    except Exception as e:
                        print(f"Lỗi khi sắp xếp lable_ng: {str(e)}")

                # Kiểm tra nếu có khóa "NUTSO" thì lưu ảnh vào `so_nut_an`
                if "NUTSO" in point:
                    self.so_nut_an[point["NUTSO"]] = processed_frame
                else:
                    print("Khóa 'NUTSO' không tồn tại trong point")

                # Sau khi xử lý xong, vẽ kết quả lên ảnh
                while not self.results_queue.empty():
                    processed_frame, point, crop_image, _name, _prob, cam = self.results_queue.get()
                    self.draw_result_on_frame(processed_frame, crop_image, point, _name, _prob, cam)

                # Cập nhật ảnh hiển thị trong giao diện
            cao = self.widget_result_check.label_image_1.winfo_height()
            rong = self.widget_result_check.label_image_1.winfo_width()
            self.resized_image = cv2.resize(processed_frame, (rong, cao), interpolation=cv2.INTER_AREA)
            self.update_image(self.resized_image)

            if self.lanxl == 8:
                print(f'lan xu ly =={self.lanxl}')
                print('finishhhhhhhhhhhhhhhhhhhhhhhhhhhhhh simmmmmmmmmmmmmmmmmmm')

                self.finish = 0
                self.stop = False
                if len(self.list_ng) > 0:
                    try:
                        print('KET QUA NG')
                        self.kq_ng += 1
                        self.lable_ng.sort(key=lambda x: int(x.split('_')[1][3:]))
                        chuoi_label = "; ".join(self.lable_ng)
                        print(chuoi_label)
                        f = open(r"C:\Users\User\Desktop\luu_du_lieu.csv", 'a+')
                        thoigian = datetime.now()
                        kq = 'NG'
                        f.write('{},{},{},\n'.format(kq, thoigian.strftime('%Y-%m-%d %H:%M:%S'), chuoi_label))
                        print('daluu')
                        f.close()
                        self.qty_ng += 1
                        self.qty_all += 1
                        self.widget_station_infor.label_12.config(text=self.qty_ng)
                        self.widget_station_infor.label_13.config(text=self.qty_all)

                        self.gui_kq = True
                        self.executor.submit(self.guikqng)
                        self.display_results()
                    except:
                        print(traceback.format_exc())
                else:
                    try:
                        print('KET QUA OK')
                        self.lable_ng.sort(key=lambda x: int(x.split('_')[1][3:]))
                        chuoi_label = "; ".join(self.lable_ng)
                        print(chuoi_label)
                        f = open(r"C:\Users\User\Desktop\luu_du_lieu.csv", 'a+')
                        thoigian = datetime.now()
                        kq = 'NG'
                        f.write('{},{},{},\n'.format(kq, thoigian.strftime('%Y-%m-%d %H:%M:%S'), chuoi_label))
                        print('daluu')
                        f.close()
                        self.qty_ok += 1
                        self.qty_all += 1
                        self.widget_station_infor.label_11.config(text=self.qty_ok)
                        self.widget_station_infor.label_13.config(text=self.qty_all)
                        self.gui_kq = True
                        self.executor.submit(self.guikqok)
                        self.display_results()
                    except:
                        print(traceback.format_exc())

            if self.lanxl == 8:
                self.start = False

            # Update image only once after all processing is done
            self.update_image(self.resized_image)

        except:
            print(traceback.format_exc())

    def guikqok(self):
        while self.gui_kq:
            self.ser.write(b'\x33')
            print('send 0x38')
            time.sleep(0.3)

    def guikqng(self):
        while self.gui_kq:
            self.ser.write(b'\x34')
            print('send 0x39')
            time.sleep(0.3)

    def guikqok_cam8(self):
        while self.gui_kq_cam8:
            self.ser.write(b'\x35')
            print('send 0x355555555555')
            time.sleep(0.3)

    def guikqng_cam8(self):
        while self.gui_kq_cam8:
            self.ser.write(b'\x36')
            print('send 0x366666666666666')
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
        # Cập nhật giao diện người dùng ngay lập tức
        self.update_idletasks()

    def display_results(self):
        end_time = time.time()
        cycle_time = end_time - self.start_time
        print(f'Cycle time: {cycle_time}s')
        result = 'NG' if self.list_ng else 'OK'
        self.widget_result_check.label2.configure(text=result, bg='red' if result == 'NG' else 'green')

        for cam_id in range(8):
            btn = getattr(self.widget_buttom, f'cam{cam_id}')
            btn.configure(bg='red' if cam_id in self.cam_ng_set else 'green')

        self.cam_ng_set.clear()

    def draw_result_on_frame(self, frame, crop_image, point, _name, _prop, cam):
        if 'OK' in _name and _prop > 0.7:
            color = (0, 255, 0)  # Xanh lá cây
        else:
            self.list_ng.append(crop_image)
            self.cam_ng_set.add(cam)
            color = (0, 0, 255)  # Đỏ
            self.D_NG = 1  # Bật biến NG lên
            self.lable_ng.append(f'D{point["POINT"]}' + '_' + f'CAM{cam}')
            text1 = f"D{point['POINT']}_CAM {point['socam']}_WSD: {point['WSD']}"
            self.widget_result_check.listNGbox.insert('end', text1)
            self.save_picture_ng(cam, frame)

        cv2.rectangle(frame, (point['X'], point['Y']), (point['X'] + point['SIZE'], point['Y'] + point['SIZE']), color,
                      5)
        text = f"D_{point['POINT']}"
        cv2.putText(frame, text, (point['X'], point['Y']), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 1, cv2.LINE_AA)

    def on_closing(self):
        self.closing = True
        self.gui_kq = self.gui_kq_cam8 = self.stop = False
        self.ser.close()
        self.cap0.release()
        self.cap1.release()
        self.cap2.release()
        self.cap3.release()
        self.cap4.release()
        self.cap5.release()
        self.cap6.release()
        self.cap7.release()
        self.cap8.release()
        self.save_total_check()
        print('close all cam')
        self.executor.shutdown(wait=False)
        super().destroy()

    def bat_dau(self):
        print('bat dau nhe')
        try:
            if self.start==False:
                app_ui.bind("<q>", self.thuchien)
            else:
                print('chuong trình dang chay')
        except:
            print(traceback.format_exc())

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

        if i > len(self.list_ng):  # Kiểm tra nếu i vượt quá index hợp lệ
            print(f"Lỗi: chỉ số {i} vượt quá phạm vi của list_ng (độ dài {len(self.list_ng)})")
            return

        # Đóng ảnh trước đó
        cv2.destroyAllWindows()

        # Lấy ảnh từ list_ng
        crop_image = self.list_ng[i]

        # Resize ảnh
        image = cv2.resize(crop_image, (160, 160), interpolation=cv2.INTER_LINEAR)

        # Lấy tên của mục được chọn
        selected_lang = app_ui.widget_result_check.listNGbox.get(i)

        # Hiển thị ảnh
        cv2.imshow(selected_lang, image)
        cv2.waitKey(1)

    def print_running_threads(self):
        threads = threading.enumerate()  # Lấy danh sách các luồng đang chạy
        print(f"🧵 Số luồng đang chạy: {len(threads)}")
        for thread in threads:
            print(f"🔹 {thread.name} (Daemon: {thread.daemon})")

    def check_reset_at_7h30(self):
        """Tự động reset giá trị về 0 lúc 7h30 sáng"""
        while True:
            now = datetime.now()
            # Kiểm tra nếu là 7h30 và chưa reset trong ngày này
            if now.time() >= dt_time(7, 30, 0) and now.date() != self.last_reset_date:
                self.qty_all = 0
                self.qty_ok = 0
                self.qty_ng = 0
                self.last_reset_date = now.date()  # Đánh dấu đã reset
                self.save_total_check()  # Lưu ngay lập tức
                print("Đã reset giá trị về 0 lúc 7h30 sáng")

                # Cập nhật UI ngay lập tức
                self.widget_station_infor.label_11.config(text=self.qty_ok)
                self.widget_station_infor.label_12.config(text=self.qty_ng)
                self.widget_station_infor.label_13.config(text=self.qty_all)

            time.sleep(60)  # Kiểm tra mỗi 60 giây

    def read_serial(self):
        print('cho cum vao an start')
        while not self.closing:
            try:
                data = self.ser.read(1)
                if data == b'\x01':  # kiem tra ket noi
                    print(f'data={data}')
                    data = 0
                    self.ser.write(b'\x30')

                if data == b'\x02':  # bat dau check
                    print(f'data={data}')
                    data = 0
                    self.after(0, self.thuchien)

                if self.gui_kq:
                    if data == b'\x05':
                        data = 0
                        self.gui_kq = False
                        print('100000000000000000000000000000000000000000')

                if self.gui_kq_cam8:
                    if data == b'\x07':
                        data = 0
                        self.gui_kq_cam8 = False
                        print('111111111111111111111111111111111111111111')

                if data == b'\x06':  # bat dau check muc
                    print(f'data={data}')
                    data = 0
                    # self.executor.submit(self.capture_and_process_cam8, self.cap8, self.toado_c8_sim, self.model_c8_sim)
                    # self.executor.submit(self.guikqok_cam8)
                    self.ser.write(b'\x35')
            except:
                print(traceback.format_exc())


if __name__ == '__main__':
    app_ui = Main_Application()
    app_ui.bat_dau()
    thread_nhan = threading.Thread(target=app_ui.read_serial)
    thread_nhan.start()
    app_ui.protocol("WM_DELETE_WINDOW", app_ui.on_closing)
    app_ui.widget_result_check.listNGbox.bind('<<ListboxSelect>>', app_ui.show_image_click_list)
    app_ui.mainloop()
    if app_ui.restart_requested:
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
