from core.app_runtime import AppRuntime, JigConfig

AppRuntime.redirect_stdio()

from database.app_logging import MAIN_LOG

import copy
import ctypes
import gc
import glob
import json
import math
import multiprocessing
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
import unicodedata
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from ctypes import wintypes
from datetime import datetime, timedelta
from pathlib import Path
from queue import Empty
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageTk
from pyzbar import pyzbar

from database.inspection_statistics import (
    InspectionFrameStore, ShiftSchedule, create_inspection_check, delete_inspection_check,
    get_recent_production_dates, get_statistics_recipes, init_statistics_database,
    query_body_history, query_statistics_checks,
    update_final_status
)
from core.comgrab3 import enumerate_cameras
from core.effnet_onnx import OnnxBackend  # model phân loại: EfficientNet .onnx (train bằng A_TRAIN/train_cls_v4.py)
from core.gpu_device import GpuSession
from core.recipe_lock import RecipeLock
from core.segnet_onnx import SegNetOnnx  # model segmentation: UNet .onnx (train bằng LAB_segment)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MAIN_LOG.info("onnxruntime version: %s; providers: %s; module: %s",
              ort.__version__, ort.get_available_providers(), ort.__file__)


# ================= BARCODE READER =================
class BarcodeReader:
    """Đọc barcode bằng pyzbar; định dạng mã theo dự án lấy từ BARCODE_FORMAT trong jig_config.json.

    BARCODE_FORMAT = {"PATTERN": "<regex khớp toàn bộ mã sau chuẩn hóa>", "NORMALIZE": "NONE" | "UPPER_ALNUM"}
    Ví dụ jig hiện tại: {"PATTERN": "^[A-Z0-9]{10}$", "NORMALIZE": "UPPER_ALNUM"}.
    """

    FORMAT_KEYS = ("PATTERN", "NORMALIZE")
    NORMALIZE_MODES = ("NONE", "UPPER_ALNUM")

    def __init__(self, barcode_format):
        if not isinstance(barcode_format, dict):
            raise ValueError(f"BARCODE_FORMAT phải là object có khóa {self.FORMAT_KEYS}, nhận được {barcode_format!r}")
        missing = [key for key in self.FORMAT_KEYS if key not in barcode_format]
        unknown = sorted(set(barcode_format).difference(self.FORMAT_KEYS))
        if missing or unknown:
            raise ValueError(f"BARCODE_FORMAT thiếu khóa={missing}, khóa thừa={unknown}: {barcode_format!r}")
        pattern = barcode_format["PATTERN"]
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"BARCODE_FORMAT.PATTERN phải là chuỗi regex khác rỗng, nhận được {pattern!r}")
        try:
            self.pattern = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"BARCODE_FORMAT.PATTERN={pattern!r} không phải regex hợp lệ: {exc}") from exc
        normalize_mode = barcode_format["NORMALIZE"]
        if normalize_mode not in self.NORMALIZE_MODES:
            raise ValueError(
                f"BARCODE_FORMAT.NORMALIZE={normalize_mode!r} không hợp lệ; chọn một trong {self.NORMALIZE_MODES}")
        self.normalize_mode = normalize_mode

    def read(self, frame, roi):
        """Trả mã đầu tiên khớp PATTERN trong vùng roi=(x1, y1, x2, y2), không có thì None."""
        gray = cv2.cvtColor(self.crop(frame, roi), cv2.COLOR_BGR2GRAY)
        for decoded in pyzbar.decode(gray):
            barcode = self.normalize(decoded.data.decode("utf-8", errors="ignore"))
            if self.pattern.fullmatch(barcode):
                return barcode
        return None

    def normalize(self, value):
        if self.normalize_mode == "UPPER_ALNUM":
            return re.sub(r"[^A-Z0-9]", "", value.upper())
        return value

    @staticmethod
    def crop(frame, roi):
        if frame is None or frame.size == 0:
            raise ValueError("Barcode frame is empty")
        if not isinstance(roi, (list, tuple)) or len(roi) != 4 or any(type(value) is not int for value in roi):
            raise ValueError(f"Barcode ROI must contain four integers (x1, y1, x2, y2), got {roi!r}")
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Barcode ROI={roi!r} is outside frame {width}x{height}")
        return frame[y1:y2, x1:x2]


# ================= SYSTEM CONFIG =================
class SystemConfig:
    # --- THEO JIG: mọi thuộc tính = None trong class này nạp từ config\jig_config.json trong thư mục dữ liệu (AppRuntime.APP_DIR) bằng load_jig_config()
    # khi khởi động; kiểu và miền giá trị kiểm tra ở JigConfig (app_runtime.py) ---
    # WINDOW_TITLE: tiêu đề cửa sổ
    # BODY_HISTORY_NG_ONLY: False = hiện cả body OK và NG
    # SHIFT_SCHEDULE: {"DAY_START", "DAY_END", "NIGHT_START", "NIGHT_END"} giờ "HH:MM"; ca đêm qua nửa đêm,
    #   hai ca nối liền từng phút; dùng chung cho sản lượng, ảnh lưu, lịch sử body, DB thống kê
    # UNIT_SELECTOR_COLUMNS: 2 hoặc 4
    # NUM_VT: số vị trí VT1..VTn getD cho chọn khi tạo điểm (main đọc mọi VT có trong recipe)
    # PLC_SIMULATOR_ENABLED, PLC_SLAVE_ID
    # PLC_CONNECTION: "TCP" dùng PLC_HOST, PLC_PORT; "SERIAL" dùng PLC_COM_PORT, PLC_BAUDRATE
    # PLC_PROGRAM_GROUPS: {group: [tên recipe]}; group là giá trị gửi D5
    # DEFAULT_PLC_PROGRAM: group mặc định, phải có trong PLC_PROGRAM_GROUPS
    # NO_BARCODE_PROGRAM_GROUPS: recipe không đọc barcode
    # AUTO_BARCODE_RUN / AUTO_BARCODE_PM: False = cụm thiếu barcode nhận NG trong RUN / PM mode
    # BARCODE_CAMERAES: tên recipe -> UNIT_ID -> {"camera", "roi" (x1, y1, x2, y2), "step"};
    #   CUM_1 là cụm mặc định, multi: CUM_1 là barcode thứ nhất, CUM_2 thứ hai, ...;
    #   UNIT_ID thừa được bỏ qua; chỉ bắt buộc "camera", thiếu roi = full frame, thiếu step = 1
    # BARCODE_FORMAT: {"PATTERN": regex mã sau chuẩn hóa, "NORMALIZE": "NONE" | "UPPER_ALNUM"}
    # CAMERA_LOCATION_REFS: {"camN": location_id USB}
    # CAMERAS_ROTATE_180: {group: ["camN"]}; group/camera không tồn tại thì bỏ qua (chỉ cảnh báo)
    # CAMERA_WIDTH, CAMERA_HEIGHT, AI_DEVICE: số GPU (thiếu hoặc sai thì 0); model phân loại + segmentation .onnx chạy CUDA
    #   trên GPU này (onnxruntime-gpu 1.26.0); GPU không chạy được thì tự chạy CPU và ghi WARNING vào log
    WINDOW_TITLE = None
    BODY_HISTORY_NG_ONLY = None
    SHIFT_SCHEDULE = None
    UNIT_SELECTOR_COLUMNS = None
    NUM_VT = None
    PLC_SIMULATOR_ENABLED = None
    PLC_CONNECTION = None
    PLC_HOST = None
    PLC_PORT = None
    PLC_COM_PORT = None
    PLC_BAUDRATE = None
    PLC_SLAVE_ID = None
    PLC_PROGRAM_GROUPS = None
    DEFAULT_PLC_PROGRAM = None
    NO_BARCODE_PROGRAM_GROUPS = None
    AUTO_BARCODE_RUN = None
    AUTO_BARCODE_PM = None
    BARCODE_CAMERAES = None
    BARCODE_FORMAT = None
    CAMERA_LOCATION_REFS = None
    CAMERAS_ROTATE_180 = None
    CAMERA_WIDTH = None
    CAMERA_HEIGHT = None
    AI_DEVICE = None

    # --- UI ---
    # ALLOW_DELETE_STATISTICS_RECORDS: True = cho phép xóa bản ghi thống kê trên UI
    # UI_IMAGE_UPDATE_INTERVAL: giây giữa 2 lần vẽ lại ảnh camera
    ALLOW_DELETE_STATISTICS_RECORDS = None
    UI_IMAGE_UPDATE_INTERVAL = None

    # --- PATHS (cố định theo thư mục chứa EXE, không cấu hình) ---
    BASE_DIR = str(AppRuntime.APP_DIR)
    RECIPES_DIR = os.path.join(BASE_DIR, "recipes")
    SAVE_ROOT_DIR = BASE_DIR
    TOTAL_PRODUCTION_FILE = os.path.join(BASE_DIR, "database", "sanluong.json")
    BARCODE_COUNTER_FILE = os.path.join(BASE_DIR, "database", "barcode_counter.json")

    # --- SAVE FILES ---
    # Tên thư mục lưu ảnh, code dùng trực tiếp (save_crop_all có retention riêng): không cấu hình
    SAVE_CATEGORIES = (
        "save_all_file", "save_file_ng", "save_crop_all",
        "save_crop_ng",
    )
    # MAX_PENDING_SAVE_TASKS: số task lưu ảnh tối đa đang chờ, vượt thì bỏ ảnh mới
    # SAVE_EXECUTOR_SHUTDOWN_TIMEOUT: giây chờ lưu ảnh xong khi đóng app
    # SAVE_RETENTION_DAYS: số ngày giữ ảnh của save_all_file, save_file_ng, save_crop_ng
    # SAVE_CROP_ALL_RETENTION_DAYS: số ngày giữ ảnh của save_crop_all
    MAX_PENDING_SAVE_TASKS = None
    SAVE_EXECUTOR_SHUTDOWN_TIMEOUT = None
    SAVE_RETENTION_DAYS = None
    SAVE_CROP_ALL_RETENTION_DAYS = None

    # --- PLC ---
    # PLC_POLL_SECONDS: chu kỳ đọc PLC
    # PLC_CMD_REG: PLC trigger step (D1) | PLC_DONE_REG: PC báo xong step (D0)
    # PLC_RESULT_REG: PC gửi KQ (D3) | PLC_READY_REG: =0 PLC yêu cầu thị trường (D4)
    # PLC_PROG_REG: PC gửi tín hiệu thị trường (D5)
    # PLC_PROG_SENT_REG: PC báo đã ghi D5, PLC trả về 0 sau khi nhận (D6)
    # PLC_RESET_REG: =1 PLC yêu cầu dừng chu trình (D9)
    # PLC_RESET_ENABLED: False = không đọc/không xử lý PLC_RESET_REG (PLC không có thanh ghi dừng chu trình)
    # PLC_D6_HANDSHAKE_ENABLED: False cho PLC chỉ dùng D4 và D5
    # PLC_SEND_NG_ON_D9: True = gửi KQ NG khi PLC yêu cầu dừng chu trình
    # PLC_RESULT_OK / PLC_RESULT_NG: giá trị ghi vào PLC_RESULT_REG
    # PLC_ERR_THRESHOLD: số lần đọc lỗi liên tiếp trước khi kết nối lại
    # PLC_RECONNECT_INTERVAL: giây tối thiểu giữa 2 lần kết nối lại
    # PLC_D5_SEND_DELAY_SECONDS: delay trước khi ghi D5 | PLC_D5_RESEND_INTERVAL_SECONDS: chu kỳ ghi lại D5
    PLC_POLL_SECONDS = None
    PLC_CMD_REG = None
    PLC_DONE_REG = None
    PLC_RESULT_REG = None
    PLC_READY_REG = None
    PLC_PROG_REG = None
    PLC_PROG_SENT_REG = None
    PLC_RESET_REG = None
    PLC_RESET_ENABLED = None
    PLC_D6_HANDSHAKE_ENABLED = None
    PLC_SEND_NG_ON_D9 = None
    PLC_RESULT_OK = None
    PLC_RESULT_NG = None
    PLC_ERR_THRESHOLD = None
    PLC_RECONNECT_INTERVAL = None
    PLC_D5_SEND_DELAY_SECONDS = None
    PLC_D5_RESEND_INTERVAL_SECONDS = None

    # --- BARCODE ---
    # BARCODE_TIMEOUT_SECONDS: thời gian chờ đọc 1 barcode | BARCODE_WORKERS: số luồng đọc barcode
    BARCODE_TIMEOUT_SECONDS = None
    BARCODE_WORKERS = None

    # --- CAMERAS ---
    # CAMERA_BUFFER_SIZE: CAP_PROP_BUFFERSIZE | CAMERA_FOURCC: null = mặc định driver, hoặc 4 ký tự (vd "MJPG")
    # CAMERA_STARTUP_TIMEOUT_PER_CAMERA_SECONDS: giây chờ mở mỗi camera
    # CAMERA_SHUTDOWN_WARN_SECONDS: giây chờ đóng camera trước khi cảnh báo
    # CAMERA_IDLE_INTERVAL / CAMERA_ACTIVE_INTERVAL: giây giữa 2 lần đọc frame khi rảnh / khi đang chụp
    # CAMERA_ACTIVE_WINDOW: giây giữ chế độ đọc nhanh sau mỗi lần chụp
    CAMERA_BUFFER_SIZE = None
    CAMERA_FOURCC = None
    # CAMERA_SIMULATOR_DIR: null = camera USB thật; đường dẫn thư mục (tương đối theo thư mục dữ liệu) = camera giả,
    #   xem CameraSimulator
    CAMERA_SIMULATOR_DIR = None
    CAMERA_STARTUP_TIMEOUT_PER_CAMERA_SECONDS = None
    CAMERA_SHUTDOWN_WARN_SECONDS = None
    CAMERA_IDLE_INTERVAL = None
    CAMERA_ACTIVE_INTERVAL = None
    CAMERA_ACTIVE_WINDOW = None

    # --- CAPTURE ---
    # DEFAULT_CAPTURE_DELAY_SECONDS: delay chụp khi recipe không khai báo cho step
    # CAPTURE_FRAME_RETRIES x CAPTURE_FRAME_RETRY_SLEEP: thời gian chờ frame mới khi chụp
    DEFAULT_CAPTURE_DELAY_SECONDS = None
    CAPTURE_FRAME_RETRIES = None
    CAPTURE_FRAME_RETRY_SLEEP = None

    # --- ORB ---
    # ORB_FEATURES, ORB_FAST_THRESHOLD, ORB_EDGE_THRESHOLD: tham số cv2.ORB_create
    # ORB_MIN_MATCHES: số match tối thiểu để căn ảnh theo ảnh mẫu
    ORB_FEATURES = None
    ORB_FAST_THRESHOLD = None
    ORB_EDGE_THRESHOLD = None
    ORB_MIN_MATCHES = None

    # --- AI ---
    # MODEL_WARMUP_WORKERS: số luồng warmup model | AI_POINT_TIMEOUT_SECONDS: timeout AI mỗi điểm
    # AI_MAX_CONCURRENT_WORKERS: số luồng AI | ENABLE_BATCH_INFERENCE, AI_MAX_BATCH_SIZE: suy luận theo batch
    # AI_BATCH_TOTAL_TIMEOUT: timeout cho mỗi 4 task AI của một step
    MODEL_WARMUP_WORKERS = None
    AI_POINT_TIMEOUT_SECONDS = None
    AI_MAX_CONCURRENT_WORKERS = None
    ENABLE_BATCH_INFERENCE = None
    AI_MAX_BATCH_SIZE = None
    AI_BATCH_TOTAL_TIMEOUT = None

    # --- THREAD POOLS ---
    # EXECUTOR_WORKERS: luồng xử lý chung và luồng lưu ảnh | EXECUTOR_CAPTURE_WORKERS: luồng chụp ảnh
    EXECUTOR_WORKERS = None
    EXECUTOR_CAPTURE_WORKERS = None

    # --- HELPERS ---
    @classmethod
    def load_jig_config(cls):
        """Nạp các thông số theo jig từ jig_config.json; gọi một lần trước khi tạo UI/PLC/camera."""
        for key, value in JigConfig.load().items():
            setattr(cls, key, value)
        cls.validate_jig_config()

    @classmethod
    def validate_jig_config(cls):
        context = str(JigConfig.path())
        try:
            GpuSession.device_id(cls.AI_DEVICE)
        except ValueError as exc:
            raise ValueError(f"{context}: {exc}") from exc
        for camera in cls.CAMERA_LOCATION_REFS:
            if not re.fullmatch(r"cam[1-9][0-9]*", camera):
                raise ValueError(f"{context}: CAMERA_LOCATION_REFS key {camera!r} must be camN (N >= 1)")
        if cls.DEFAULT_PLC_PROGRAM not in cls.PLC_PROGRAM_GROUPS:
            raise ValueError(
                f"{context}: DEFAULT_PLC_PROGRAM={cls.DEFAULT_PLC_PROGRAM!r} is not a group of "
                f"PLC_PROGRAM_GROUPS={sorted(cls.PLC_PROGRAM_GROUPS)!r}")
        grouped = {}
        for group, recipes in cls.PLC_PROGRAM_GROUPS.items():
            for recipe in recipes:
                clean = recipe.strip().lower()
                if clean in grouped:
                    raise ValueError(
                        f"{context}: recipe {recipe!r} is in PLC_PROGRAM_GROUPS {grouped[clean]!r} and {group!r}")
                grouped[clean] = group
        recipe_dirs = sorted(
            name for name in os.listdir(cls.RECIPES_DIR) if os.path.isdir(os.path.join(cls.RECIPES_DIR, name))
        ) if os.path.isdir(cls.RECIPES_DIR) else []
        missing_dirs = sorted(
            recipe for recipes in cls.PLC_PROGRAM_GROUPS.values() for recipe in recipes
            if recipe.strip().lower() not in {name.strip().lower() for name in recipe_dirs})
        ungrouped = [name for name in recipe_dirs if name.strip().lower() not in grouped]
        if missing_dirs or ungrouped:
            raise ValueError(
                f"{context}: PLC_PROGRAM_GROUPS does not match {cls.RECIPES_DIR}: "
                f"recipes without folder={missing_dirs!r}, folders without group={ungrouped!r}")
        unknown_no_barcode = [name for name in cls.NO_BARCODE_PROGRAM_GROUPS if name.strip().lower() not in grouped]
        if unknown_no_barcode:
            raise ValueError(
                f"{context}: NO_BARCODE_PROGRAM_GROUPS has recipes missing from PLC_PROGRAM_GROUPS: "
                f"{unknown_no_barcode!r}")
        for recipe, units in cls.BARCODE_CAMERAES.items():
            if recipe.strip().lower() not in grouped:
                raise ValueError(f"{context}: BARCODE_CAMERAES recipe {recipe!r} is missing from PLC_PROGRAM_GROUPS")
            for unit, config in units.items():
                if config.get("camera") not in cls.CAMERA_LOCATION_REFS:
                    raise ValueError(
                        f"{context}: BARCODE_CAMERAES recipe={recipe!r}, UNIT_ID={unit!r}: "
                        f"camera={config.get('camera')!r} is missing from CAMERA_LOCATION_REFS")
        BarcodeReader(cls.BARCODE_FORMAT)
        cls.validate_plc_registers(context)
        try:
            ShiftSchedule.configure(cls.SHIFT_SCHEDULE)
        except ValueError as exc:
            raise ValueError(f"{context}: {exc}") from exc

    @classmethod
    def plc_input_registers(cls):
        """Thanh ghi PC đọc mỗi vòng: D1, D4 và D9 nếu PLC_RESET_ENABLED."""
        registers = [cls.PLC_CMD_REG, cls.PLC_READY_REG]
        if cls.PLC_RESET_ENABLED:
            registers.append(cls.PLC_RESET_REG)
        return tuple(registers)

    @classmethod
    def plc_connection_text(cls):
        if cls.PLC_CONNECTION == "TCP":
            return f"TCP {cls.PLC_HOST}:{cls.PLC_PORT}, slave_id={cls.PLC_SLAVE_ID}"
        return f"SERIAL {cls.PLC_COM_PORT}, baudrate={cls.PLC_BAUDRATE}, slave_id={cls.PLC_SLAVE_ID}"

    @classmethod
    def validate_plc_registers(cls, context):
        from pc_plc_package.pc_plc import PlcModbusClient

        names = ["PLC_CMD_REG", "PLC_DONE_REG", "PLC_RESULT_REG", "PLC_READY_REG", "PLC_PROG_REG"]
        if cls.PLC_RESET_ENABLED:
            names.append("PLC_RESET_REG")
        if cls.PLC_D6_HANDSHAKE_ENABLED:
            names.append("PLC_PROG_SENT_REG")
        addresses = {}
        for name in names:
            register = getattr(cls, name)
            try:
                address = PlcModbusClient._addr(register, cls.PLC_CONNECTION)
            except ValueError as exc:
                raise ValueError(f"{context}: {name}={register!r} is not a PLC word register: {exc}") from exc
            if address in addresses:
                raise ValueError(f"{context}: {name}={register!r} and {addresses[address]} use the same PLC register")
            addresses[address] = f"{name}={register!r}"
        if cls.PLC_RESULT_OK == cls.PLC_RESULT_NG:
            raise ValueError(
                f"{context}: PLC_RESULT_OK and PLC_RESULT_NG must differ, both are {cls.PLC_RESULT_OK!r}")

    @classmethod
    def get_plc_program_for_model(cls, model_name):
        clean = str(model_name).strip().lower()
        for prog, models in cls.PLC_PROGRAM_GROUPS.items():
            for m in models:
                if clean == str(m).strip().lower():
                    return prog
        raise ValueError(
            f"Recipe {model_name!r} is not in PLC_PROGRAM_GROUPS={cls.PLC_PROGRAM_GROUPS!r}; "
            "add the exact recipe name to its PLC program group")

    @classmethod
    def should_skip_barcode(cls, model_name):
        clean = str(model_name).strip().lower()
        return any(clean == model.strip().lower() for model in cls.NO_BARCODE_PROGRAM_GROUPS)

    @staticmethod
    def point_dimensions(point):
        if "WIDTH" in point or "HEIGHT" in point:
            if "WIDTH" not in point or "HEIGHT" not in point:
                raise ValueError(f"Rectangle point requires both WIDTH and HEIGHT: {point!r}")
            width, height = point["WIDTH"], point["HEIGHT"]
        else:
            if "SIZE" not in point:
                raise ValueError(f"Point requires SIZE or WIDTH/HEIGHT: {point!r}")
            width = height = point["SIZE"]
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError(f"Invalid point dimensions: {point!r}; use positive integer SIZE or WIDTH/HEIGHT")
        return width, height

    @classmethod
    def point_box(cls, point):
        width, height = cls.point_dimensions(point)
        return int(point["X"]), int(point["Y"]), width, height

    @classmethod
    def validate_point_box(cls, point):
        width, height = cls.point_dimensions(point)
        x, y = point.get("X"), point.get("Y")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in (x, y)):
            raise ValueError(f"Point requires numeric X and Y: {point!r}")
        if x < 0 or y < 0 or x + width > cls.CAMERA_WIDTH or y + height > cls.CAMERA_HEIGHT:
            raise ValueError(
                f"Point ROI x={x}, y={y}, w={width}, h={height} exceeds camera frame "
                f"{cls.CAMERA_WIDTH}x{cls.CAMERA_HEIGHT}: {point!r}")

    @staticmethod
    def validate_point_threshold(point):
        if "THRESHOLD" not in point:
            return
        value = point["THRESHOLD"]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"Point THRESHOLD must be a number in (0, 1], got {value!r}: {point!r}")


class UnitConfiguration:
    def __init__(self, points_cfg, presence_points, context, seg_checks=None):
        self.context = str(context)
        self.points_cfg = points_cfg
        self.points = {}
        self.units = {}
        self.point_units = {}
        for group, points in points_cfg.items():
            for point in points:
                if not isinstance(point, dict):
                    raise ValueError(f"{context}: {group}, expected point object, got {point!r}")
                point_id = point.get("POINT")
                if type(point_id) is not int or point_id < 0:
                    raise ValueError(f"{context}: {group}, invalid POINT={point_id!r}")
                key = f"{group}_D{point_id}"
                if key in self.points:
                    raise ValueError(f"{context}: duplicate point {key}")
                unit = self.unit_id(point, f"{context}: {key}")
                self.points[key] = point
                self.point_units[key] = unit
                self.units.setdefault(unit, {"presence": None, "inspection": set()})
                self.units[unit]["inspection"].add(key)

        self.presence_points = set()
        for key in self.validate_presence_points(presence_points, context):
            if key not in self.points:
                raise ValueError(f"{context}: presence point {key} is missing from active point configs")
            unit = self.point_units[key]
            group = self.units[unit]
            if group["presence"] is not None:
                raise ValueError(
                    f"{context}: unit {self.unit_label(unit)} has multiple presence points: {group['presence']}, {key}")
            group["presence"] = key
            group["inspection"].remove(key)
            self.presence_points.add(key)
        segment_units = set()
        for sk, check in (seg_checks or {}).items():
            if not isinstance(check, dict) or not isinstance(check.get("REGIONS"), list):
                raise ValueError(f"{context}: SEGMENTATION {sk} requires a REGIONS list")
            for region in check["REGIONS"]:
                if not isinstance(region, dict):
                    raise ValueError(f"{context}: SEGMENTATION {sk}: invalid region={region!r}")
                unit = self.unit_id(region, f"{context}: SEGMENTATION {sk}")
                self.units.setdefault(unit, {"presence": None, "inspection": set()})
                if region.get("ENABLE") is True:
                    segment_units.add(unit)
        for unit, group in self.units.items():
            if not group["inspection"] and unit not in segment_units:
                raise ValueError(f"{context}: unit {self.unit_label(unit)} has no inspection points")

    def barcode_cameras(self, model_name, steps):
        if SystemConfig.should_skip_barcode(model_name):
            return {}
        configs = SystemConfig.BARCODE_CAMERAES.get(model_name)
        if not isinstance(configs, dict):
            raise ValueError(
                f"{self.context}: BARCODE_CAMERAES recipe={model_name!r} must be an object; "
                f"config={configs!r}. Use the exact recipe name as the BARCODE_CAMERAES key.")
        missing = set(self.units).difference(configs)
        if missing:
            missing_points = {
                unit: sorted(self.units[unit]["inspection"]
                             | ({self.units[unit]["presence"]} if self.units[unit]["presence"] else set()))
                for unit in sorted(missing)}
            raise ValueError(
                f"{self.context}: BARCODE_CAMERAES recipe={model_name!r} is missing UNIT_IDs "
                f"{sorted(missing)!r} (points: {missing_points!r}); config={list(configs)!r}. "
                "Use the exact recipe name as the BARCODE_CAMERAES key. "
                "Use CUM_1 for barcode 1, CUM_2 for barcode 2, etc.; "
                "each point UNIT_ID must match its barcode configuration key.")
        extra = set(configs).difference(self.units)
        if extra:
            MAIN_LOG.warning(
                "%s: BARCODE_CAMERAES recipe=%r có UNIT_ID thừa, bỏ qua: %r",
                self.context, model_name, sorted(extra))
        barcode_cameras = {}
        for unit in self.units:
            config = configs[unit]
            context = f"{self.context}: recipe={model_name!r}, UNIT_ID={unit!r}, config={config!r}"
            if not isinstance(config, dict) or "camera" not in config:
                raise ValueError(f"{context}: expected camera (roi/step are optional)")
            if not isinstance(config["camera"], str) or config["camera"] not in SystemConfig.CAMERA_LOCATION_REFS:
                raise ValueError(f"{context}: camera is missing from CAMERA_LOCATION_REFS")
            step = config.get("step", 1)
            if type(step) is not int or step not in steps:
                raise ValueError(f"{context}: barcode step must be in {sorted(steps)!r}")
            roi = config.get("roi")
            if roi is None:
                MAIN_LOG.warning(
                    "%s: không có roi, dùng full frame %dx%d",
                    context, SystemConfig.CAMERA_WIDTH, SystemConfig.CAMERA_HEIGHT)
                roi = (0, 0, SystemConfig.CAMERA_WIDTH, SystemConfig.CAMERA_HEIGHT)
            if (not isinstance(roi, (list, tuple)) or len(roi) != 4
                    or any(type(value) is not int for value in roi)):
                raise ValueError(f"{context}: roi must contain four integers (x1, y1, x2, y2)")
            x1, y1, x2, y2 = roi
            if not (0 <= x1 < x2 <= SystemConfig.CAMERA_WIDTH
                    and 0 <= y1 < y2 <= SystemConfig.CAMERA_HEIGHT):
                raise ValueError(f"{context}: roi exceeds configured camera dimensions")
            barcode_cameras[unit] = copy.deepcopy(config)
            barcode_cameras[unit]["roi"] = tuple(roi)
            barcode_cameras[unit]["step"] = step
        return barcode_cameras

    @staticmethod
    def unit_id(point, context):
        if "UNIT_ID" not in point:
            return "CUM_1"
        value = point["UNIT_ID"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{context}: UNIT_ID must be a nonempty string, got {value!r}")
        if value != value.strip():
            raise ValueError(f"{context}: UNIT_ID must not contain surrounding whitespace: {value!r}")
        return value

    @staticmethod
    def unit_label(unit):
        return "CUM_1" if unit is None else unit

    @staticmethod
    def unit_sort_key(unit):
        return tuple(int(part) if part.isdigit() else part
                     for part in re.split(r"(\d+)", UnitConfiguration.unit_label(unit)))

    @staticmethod
    def validate_presence_points(points, context):
        if not isinstance(points, list):
            raise ValueError(f"{context}: PRESENCE_POINTS must be a list of strings")
        seen = set()
        for index, key in enumerate(points):
            if not isinstance(key, str) or not re.fullmatch(r"CAM(0|[1-9][0-9]*)_VT(0|[1-9][0-9]*)_D(0|[1-9][0-9]*)",
                                                            key):
                raise ValueError(f"{context}: PRESENCE_POINTS[{index}]={key!r}; expected CAM1_VT1_D10")
            if key in seen:
                raise ValueError(f"{context}: duplicate presence point {key}")
            seen.add(key)
        return points

    @staticmethod
    def load_presence_points(recipe_dir):
        path = Path(recipe_dir) / "special_points.json"
        try:
            with path.open(encoding="utf-8") as file:
                data = json.load(file)
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read {path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected an object with optional PRESENCE_POINTS list")
        return UnitConfiguration.validate_presence_points(data.get("PRESENCE_POINTS", []), path)


class SegmentationInspector:
    def __init__(self, config, configuration, active_groups, context):
        self.context = str(context)
        if not isinstance(config, dict) or set(config) != {"MODELS", "CHECKS"}:
            raise ValueError(f"{context}: SEGMENTATION requires MODELS and CHECKS; config={config!r}")
        self.model_configs = copy.deepcopy(config["MODELS"])
        self.checks = copy.deepcopy(config["CHECKS"])
        self.models = {}
        if not isinstance(self.model_configs, dict) or not self.model_configs:
            raise ValueError(f"{context}: SEGMENTATION.MODELS must be a nonempty object")
        if not isinstance(self.checks, dict) or not self.checks:
            raise ValueError(f"{context}: SEGMENTATION.CHECKS must be a nonempty object")
        for key, settings in self.model_configs.items():
            self._validate_model_config(key, settings)
        for sk, check in self.checks.items():
            detail = f"{context}: SEGMENTATION {sk}, config={check!r}"
            if sk not in active_groups or not isinstance(check, dict):
                raise ValueError(f"{detail}: expected an active PLC camera/position and check object")
            if (not isinstance(check.get("MODEL_KEY"), str)
                    or check["MODEL_KEY"] not in self.model_configs):
                raise ValueError(f"{detail}: MODEL_KEY not found in SEGMENTATION.MODELS")
            regions = check.get("REGIONS")
            if not isinstance(regions, list) or not regions:
                raise ValueError(f"{detail}: REGIONS must be a nonempty list")
            seen = set()
            for region in regions:
                if not isinstance(region, dict):
                    raise ValueError(f"{detail}: expected region object, got {region!r}")
                region_id = region.get("REGION_ID")
                if not isinstance(region_id, str) or not region_id.strip() or region_id in seen:
                    raise ValueError(f"{detail}: invalid or duplicate REGION_ID={region_id!r}")
                seen.add(region_id)
                if (not isinstance(region.get("UNIT_ID"), str)
                        or region["UNIT_ID"] not in configuration.units):
                    raise ValueError(f"{detail}: unknown or missing UNIT_ID in region={region!r}")
                if type(region.get("ENABLE")) is not bool:
                    raise ValueError(f"{detail}: region={region!r} requires boolean ENABLE (true/false)")
                self._region_box(region, SystemConfig.CAMERA_WIDTH, SystemConfig.CAMERA_HEIGHT)

    MODEL_FIELDS = {"PATH", "THRESHOLD", "MIN_AREA", "NG_CLASSES", "MIN_ASSIGN_RATIO",
                    "AMBIGUITY_MARGIN", "TIMEOUT_SECONDS"}

    def _validate_model_config(self, key, settings):
        context = f"{self.context}: SEGMENTATION model={key!r}, config={settings!r}"
        if not isinstance(settings, dict):
            raise ValueError(f"{context}: expected fields {sorted(self.MODEL_FIELDS)!r}")
        missing = sorted(self.MODEL_FIELDS.difference(settings))
        extra = sorted(set(settings).difference(self.MODEL_FIELDS))
        if missing or extra:
            raise ValueError(f"{context}: missing fields {missing!r}, unknown fields {extra!r}; "
                             f"expected {sorted(self.MODEL_FIELDS)!r}")
        if not isinstance(settings["PATH"], str) or not settings["PATH"].lower().endswith(".onnx"):
            raise ValueError(f"{context}: PATH must identify a segmentation .onnx model")
        if type(settings["MIN_AREA"]) is not int or settings["MIN_AREA"] < 1:
            raise ValueError(f"{context}: MIN_AREA must be a positive integer (pixels)")
        for field in ("THRESHOLD", "MIN_ASSIGN_RATIO", "AMBIGUITY_MARGIN", "TIMEOUT_SECONDS"):
            value = settings[field]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{context}: {field} must be finite numeric")
            if field == "TIMEOUT_SECONDS":
                valid = value > 0
            elif field == "AMBIGUITY_MARGIN":
                valid = 0 <= value < 1
            elif field == "THRESHOLD":
                valid = 0 < value < 1
            else:
                valid = 0 < value <= 1
            if not valid:
                raise ValueError(f"{context}: {field} is out of range")
        labels = settings["NG_CLASSES"]
        if (not isinstance(labels, list) or not labels
                or any(not isinstance(label, str) or not label.strip() for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError(f"{context}: NG_CLASSES must contain unique nonempty class names")

    def _region_box(self, region, width, height):
        context = f"{self.context}: region={region!r}, frame={width}x{height}"
        box = tuple(region.get(field) for field in ("X", "Y", "W", "H"))
        if any(type(value) is not int for value in box):
            raise ValueError(f"{context}: region requires integer X, Y, W, H")
        x, y, w, h = box
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError(f"{context}: X/Y must be nonnegative, W/H positive and region must fit frame")
        return box

    def load_models(self, resolve_path):
        enabled_models = {check["MODEL_KEY"] for check in self.checks.values()
                          if any(region["ENABLE"] for region in check["REGIONS"])}
        for key, settings in self.model_configs.items():
            if key not in enabled_models:
                continue
            try:
                path = resolve_path(settings["PATH"])
                model = SegNetOnnx(path, SystemConfig.AI_DEVICE, threshold=settings["THRESHOLD"],
                                   min_area=settings["MIN_AREA"])
                # Model xuất ra một kênh sigmoid (một lớp lỗi), nên NG_CLASSES phải đúng bằng classes của model
                if settings["NG_CLASSES"] != model.backend.names or len(model.backend.names) != 1:
                    raise ValueError(f"NG_CLASSES={settings['NG_CLASSES']!r} must equal the model classes "
                                     f"{model.backend.names!r} (one sigmoid output channel)")
                model._infer_lock = threading.Lock()
                self.models[key] = model
                self._predict(np.zeros((SystemConfig.CAMERA_HEIGHT, SystemConfig.CAMERA_WIDTH, 3),
                                       dtype=np.uint8), key)
                MAIN_LOG.info("SEG loaded: recipe=%s, model=%s, path=%s, settings=%r",
                              self.context, key, path, settings)
            except Exception as exc:
                raise RuntimeError(
                    f"{self.context}: SEG model={key!r}, config={settings!r}: {exc}") from exc

    def _predict(self, frame, model_key):
        settings = self.model_configs[model_key]
        model = self.models[model_key]
        if not model._infer_lock.acquire(timeout=settings["TIMEOUT_SECONDS"]):
            raise TimeoutError(f"SEG model={model_key!r}: inference lock timed out; config={settings!r}")
        try:
            result = model.predict(frame)
        finally:
            model._infer_lock.release()
        height, width = frame.shape[:2]
        prob = result.prob
        # Bản đồ xác suất hỏng (NaN, ngoài [0, 1]) phải thành lỗi AI, không được hiểu là "không có vùng NG"
        if prob.shape != (height, width) or not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
            raise RuntimeError(f"SEG model={model_key!r}: invalid probability map shape={prob.shape!r}, "
                               f"frame={frame.shape!r}, finite={bool(np.isfinite(prob).all())}")
        label = model.backend.names[0]
        instances = []
        for index, defect in enumerate(result.defects):
            x, y, w, h = defect.box
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
                raise RuntimeError(f"SEG instance={index}: box={defect.box!r} outside frame {width}x{height}")
            if defect.mask.shape != (h, w) or int(np.count_nonzero(defect.mask)) != defect.area:
                raise RuntimeError(f"SEG instance={index}: mask shape={defect.mask.shape!r}, "
                                   f"area={defect.area} do not match box={defect.box!r}")
            if not settings["THRESHOLD"] <= defect.confidence <= 1:
                raise RuntimeError(f"SEG instance={index}: confidence={defect.confidence!r} out of range")
            mask = np.zeros((height, width), dtype=bool)
            mask[y:y + h, x:x + w] = defect.mask
            instances.append((label, defect.confidence, mask))
        return instances

    def inspect(self, frame, sk):
        check = self.checks[sk]
        settings = self.model_configs[check["MODEL_KEY"]]
        height, width = frame.shape[:2]
        regions = {}
        units = {region["UNIT_ID"]: {"ng_count": 0, "objects": [], "errors": []}
                 for region in check["REGIONS"]}
        for region in check["REGIONS"]:
            if not region["ENABLE"]:
                continue
            x, y, w, h = self._region_box(region, width, height)
            unit = region["UNIT_ID"]
            if unit not in regions:
                regions[unit] = np.zeros((height, width), dtype=np.uint8)
            mask = regions[unit]
            mask[y:y + h, x:x + w] = 1
        if not regions:
            return {"units": units, "error": None}
        # Vùng lỗi đã lọc theo THRESHOLD và MIN_AREA trong SegNetOnnx; mask cỡ khung hình
        for index, (label, confidence, mask) in enumerate(self._predict(frame, check["MODEL_KEY"])):
            area = int(np.count_nonzero(mask))
            if not area:
                raise RuntimeError(f"SEG {sk}: NG instance={index}, class={label!r} has an empty mask")
            scores = {unit: float(np.count_nonzero(mask & (region > 0))) / area
                      for unit, region in regions.items()}
            candidates = sorted(((score, unit) for unit, score in scores.items() if score > 0), reverse=True)
            if not candidates:
                continue
            best, unit = candidates[0]
            ambiguous = len(candidates) > 1 and (
                    best < settings["MIN_ASSIGN_RATIO"]
                    or best - candidates[1][0] <= settings["AMBIGUITY_MARGIN"])
            if best < settings["MIN_ASSIGN_RATIO"] and not ambiguous:
                continue
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            obj = {"instance_id": index, "class": label, "confidence": confidence,
                   "scores": scores, "box": (x, y, w, h), "mask": mask[y:y + h, x:x + w].copy(),
                   "assigned": not ambiguous}
            if ambiguous:
                error = (f"SEG {sk}: ambiguous UNIT_ID, model={check['MODEL_KEY']!r}, "
                         f"instance={index}, scores={scores!r}, config={settings!r}")
                for _, candidate in candidates:
                    units[candidate]["errors"].append(error)
                    units[candidate]["objects"].append(obj)
            else:
                units[unit]["ng_count"] += 1
                units[unit]["objects"].append(obj)
        return {"units": units, "error": None}


class PresencePointEvaluator:
    @staticmethod
    def evaluate(key, result):
        if result is None:
            raise ValueError(f"Presence {key}: missing inference result")
        point, _, name, probability, _, _, model_type, error = result
        if model_type == "error":
            raise ValueError(f"Presence {key}: {error or name}")
        label = name.upper()
        has_ok, has_ng = "OK" in label, "NG" in label
        if has_ok == has_ng:
            raise ValueError(
                f"Presence {key}: invalid class={name!r}, probability={probability}, "
                f"threshold={point.get('THRESHOLD', 0.85)}; expected OK or NG")
        # Confidence handling for presence is deferred; quality thresholds remain unchanged.
        return "PRESENT" if has_ok else "ABSENT"


class CycleUnitEvaluator:
    def __init__(self, configuration):
        self.configuration = configuration

    def evaluate(self, results, is_point_ok, point_errors, seg_checks, seg_results):
        units = {}
        presence_states = {}
        errors = {}
        points = {}
        ng_points = []
        seg_ng_checks = {}
        for unit, group in self.configuration.units.items():
            presence = group["presence"]
            try:
                if presence and presence in point_errors:
                    raise ValueError(f"Presence {presence}: {point_errors[presence]}")
                state = (PresencePointEvaluator.evaluate(presence, results.get(presence))
                         if presence else "PRESENT")
            except ValueError as error:
                presence_states[unit] = "ERROR"
                units[unit] = "ERROR"
                errors[unit] = [str(error)]
                points.update({key: "ERROR" for key in group["inspection"] | {presence}})
                continue
            presence_states[unit] = state
            if presence:
                points[presence] = state
            if state == "ABSENT":
                units[unit] = "ABSENT"
                points.update({key: "SKIPPED" for key in group["inspection"]})
                continue
            failed = False
            unit_errors = []
            for key in sorted(group["inspection"]):
                result = results.get(key)
                if result is None:
                    unit_errors.append(f"{key}: {point_errors.get(key) or 'missing inspection result'}")
                    points[key] = "ERROR"
                    continue
                if result[6] == "error" or key in point_errors:
                    unit_errors.append(f"{key}: {point_errors.get(key) or result[7] or result[2]}")
                    points[key] = "ERROR"
                    continue
                ok = is_point_ok(result[0], result[2], result[3], result[6])
                points[key] = "OK" if ok else "NG"
                if not ok:
                    failed = True
                    ng_points.append(key)
            for sk, check in seg_checks.items():
                if not any(region["UNIT_ID"] == unit and region["ENABLE"] for region in check["REGIONS"]):
                    continue
                seg_result = seg_results.get(sk)
                if seg_result is None:
                    unit_errors.append(f"SEG {sk}: missing required inspection result for UNIT_ID={unit!r}")
                    continue
                if seg_result["error"]:
                    unit_errors.append(seg_result["error"])
                    continue
                detail = seg_result["units"].get(unit)
                if detail is None:
                    unit_errors.append(f"SEG {sk}: missing UNIT_ID={unit!r} in result")
                    continue
                unit_errors.extend(detail["errors"])
                if detail["ng_count"] > 0:
                    failed = True
                    seg_ng_checks.setdefault(unit, []).append(sk)
            units[unit] = "ERROR" if unit_errors else ("NG" if failed else "OK")
            if unit_errors:
                errors[unit] = unit_errors
        return {
            "units": units,
            "presence": presence_states,
            "errors": errors,
            "points": points,
            "ng_points": tuple(sorted(ng_points)),
            "seg_ng_checks": seg_ng_checks,
            "ok": sum(state == "OK" for state in units.values()),
            "ng": sum(state == "NG" for state in units.values()),
            "error": sum(state == "ERROR" for state in units.values()),
            "empty": bool(units) and all(state == "ABSENT" for state in units.values()),
        }


class ImageSaveError(RuntimeError):
    """Lỗi ghi ảnh; không làm thay đổi kết quả kiểm tra của cụm."""


class CycleUnitState:
    def __init__(self, cycle_id, unit_id, barcode_camera):
        self.cycle_id = cycle_id
        self.unit_id = unit_id
        self.barcode_camera = barcode_camera
        self.presence = "UNKNOWN"
        self.barcode_status = "PENDING" if barcode_camera else "DISABLED"
        self.barcode_value = None
        self.record_barcode = None
        self.result = "PENDING"
        self.errors = []
        self.ng_points = ()
        self.seg_ng_checks = ()
        self.check_no = None
        self.save_status = "PENDING"
        self.counted = False
        self.frames = []
        self.image_path = None
        self.saved_frames = []


# ================= PLC SIMULATOR =================
class PlcSimulator:
    def __init__(self):
        self._lock = threading.RLock()
        self._connected = False
        self._registers = {
            SystemConfig.PLC_DONE_REG: 0,
            SystemConfig.PLC_CMD_REG: 0,
            SystemConfig.PLC_RESULT_REG: 0,
            SystemConfig.PLC_READY_REG: 1,
            SystemConfig.PLC_PROG_REG: 0,
        }
        if SystemConfig.PLC_RESET_ENABLED:
            self._registers[SystemConfig.PLC_RESET_REG] = 0
        if SystemConfig.PLC_D6_HANDSHAKE_ENABLED:
            self._registers[SystemConfig.PLC_PROG_SENT_REG] = 0
        self._d1_pulse = []

    def connect(self):
        with self._lock:
            self._connected = True
        MAIN_LOG.info("PLC simulator connected")
        return True

    def close(self):
        with self._lock:
            self._connected = False
            self._d1_pulse.clear()

    def _check_register(self, reg):
        if not self._connected:
            raise ConnectionError(f"PLC simulator is disconnected: register={reg!r}")
        if reg not in self._registers:
            raise ValueError(f"Unknown PLC simulator register: register={reg!r}")

    def read_reg(self, reg):
        with self._lock:
            self._check_register(reg)
            if reg == SystemConfig.PLC_CMD_REG and self._d1_pulse:
                self._registers[reg] = self._d1_pulse.pop(0)
                MAIN_LOG.info("PLC simulator pulse: %s=%s", reg, self._registers[reg])
            return self._registers[reg]

    def write_int16(self, reg, value):
        with self._lock:
            self._check_register(reg)
            if type(value) is not int or not -32768 <= value <= 32767:
                raise ValueError(f"Invalid PLC simulator int16: register={reg!r}, value={value!r}")
            if reg == SystemConfig.PLC_CMD_REG:
                self._d1_pulse.clear()
            self._registers[reg] = value
        MAIN_LOG.info("PLC simulator write: %s=%s", reg, value)

    def pulse_d1(self):
        with self._lock:
            self._check_register(SystemConfig.PLC_CMD_REG)
            if self._d1_pulse:
                raise RuntimeError("PLC simulator D1 pulse is still active; wait for the next polls")
            self._d1_pulse = [0, 1, 0]
        MAIN_LOG.info("PLC simulator requested D1 pulse")

    def snapshot(self):
        with self._lock:
            self._check_register(SystemConfig.PLC_CMD_REG)
            return dict(self._registers)


# ================= CAMERA SIMULATOR =================
class CameraSimulator:
    """Camera giả đọc ảnh từ thư mục thay cho camera USB.

    Mỗi thư mục con của CAMERA_SIMULATOR_DIR là một chu trình, chứa ảnh CAM<n>_VT<v>.<jpg|jpeg|png|bmp>;
    camera chỉ đọc barcode ở một step (không có điểm CAM/VT ở step đó) dùng ảnh CAM<n>_BARCODE.<ext>.
    Mỗi chu trình mới lấy thư mục kế tiếp theo thứ tự tên, hết thì quay lại thư mục đầu.
    Ảnh phải đúng CAMERA_WIDTH x CAMERA_HEIGHT và đã ở đúng chiều như camera chụp (không xoay CAMERAS_ROTATE_180).
    """

    IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

    def __init__(self, root):
        path = Path(root)
        if not path.is_absolute():
            path = AppRuntime.APP_DIR / path
        if not path.is_dir():
            raise FileNotFoundError(f"CAMERA_SIMULATOR_DIR is not a folder: {path}")
        self.root = path
        self.cycles = sorted((p for p in path.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
        if not self.cycles:
            raise ValueError(f"CAMERA_SIMULATOR_DIR has no cycle subfolders: {path}")
        self._lock = threading.Lock()
        self._cycle_index = -1
        self._targets = {}
        self._cache = {}
        # Ảnh đen khi chưa có step nào chụp camera đó (lúc khởi động, giữa các chu trình)
        self._idle_frame = np.zeros((SystemConfig.CAMERA_HEIGHT, SystemConfig.CAMERA_WIDTH, 3), dtype=np.uint8)

    def current_cycle(self):
        with self._lock:
            return self.cycles[self._cycle_index].name if self._cycle_index >= 0 else None

    def start_cycle(self):
        with self._lock:
            self._cycle_index = (self._cycle_index + 1) % len(self.cycles)
            self._targets = {}
            self._cache = {}
            folder = self.cycles[self._cycle_index]
        MAIN_LOG.info("Camera simulator cycle %d/%d: %s", self._cycle_index + 1, len(self.cycles), folder)
        return folder.name

    def set_step(self, pairs, barcode_cams):
        """pairs: [(cam, vt)] của step; barcode_cams: camera đọc barcode ở step."""
        with self._lock:
            for cam, vt in pairs:
                self._targets[cam] = f"CAM{cam}_VT{vt}"
            for cam in set(barcode_cams).difference(cam for cam, _ in pairs):
                self._targets[cam] = f"CAM{cam}_BARCODE"

    def read(self, cam):
        with self._lock:
            name = self._targets.get(cam)
            if name is None:
                return self._idle_frame.copy()
            folder = self.cycles[self._cycle_index]
            frame = self._cache.get((folder, name))
        if frame is None:
            frame = self._load(folder, name)
            with self._lock:
                self._cache[(folder, name)] = frame
        return frame.copy()

    def _load(self, folder, name):
        matches = [p for p in folder.iterdir()
                   if p.is_file() and p.stem.upper() == name and p.suffix.lower() in self.IMAGE_EXTS]
        if not matches:
            raise FileNotFoundError(f"Missing simulator image {name}.<{'|'.join(self.IMAGE_EXTS)}> in {folder}")
        if len(matches) > 1:
            raise ValueError(f"Several simulator images for {name} in {folder}: {[p.name for p in matches]}")
        frame = cv2.imdecode(np.fromfile(str(matches[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode simulator image: {matches[0]}")
        expected = (SystemConfig.CAMERA_HEIGHT, SystemConfig.CAMERA_WIDTH)
        if frame.shape[:2] != expected:
            raise ValueError(f"Simulator image {matches[0]} is {frame.shape[1]}x{frame.shape[0]}, "
                             f"expected {expected[1]}x{expected[0]}")
        return frame


class CameraKey:
    @staticmethod
    def cam_token(name):
        """'CAM3' / 'cam3' / 3 -> '3' (giữ nguyên dạng chuỗi như recipe khai báo)."""
        return str(name).upper().replace("CAM", "")

    @staticmethod
    def point_group_key(cam, vitri):
        """Khóa nhóm điểm kiểm tra, ví dụ 'CAM3_VT2'."""
        return f"CAM{CameraKey.cam_token(cam)}_VT{vitri}"


# ================= RECIPE MANAGER =================
class RecipeManager:
    def __init__(self):
        self.recipes_dir = SystemConfig.RECIPES_DIR
        self.available_models = self._scan_models()
        self.current_model_display = None
        self.current_model_folder = None
        self.current_plc_program = SystemConfig.DEFAULT_PLC_PROGRAM
        self.plc_step_delays = {}

        self.plc_steps = {}
        self.orb_rois = {}
        self.points_cfg = {}
        self.presence_points = []
        self.unit_configuration = None
        self.barcode_cameras = {}
        self.ref_imgs = {}
        self.orb_ref_cache = {}

        self.ai_models = {}
        self.segmentation = None
        self.model_files = set()  # file model đã nạp (tính dấu vết thay đổi recipe)
        self.model_groups = {}
        self.total_points = 0

        self.orb_local = threading.local()

    def _get_orb_tools(self):
        if not hasattr(self.orb_local, "orb"):
            self.orb_local.orb = cv2.ORB_create(
                nfeatures=SystemConfig.ORB_FEATURES,
                fastThreshold=SystemConfig.ORB_FAST_THRESHOLD,
                edgeThreshold=SystemConfig.ORB_EDGE_THRESHOLD)
            self.orb_local.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        return self.orb_local.orb, self.orb_local.bf

    def _scan_models(self):
        models = {}
        if not os.path.exists(self.recipes_dir):
            return models
        for d in sorted(os.listdir(self.recipes_dir)):
            if os.path.isdir(os.path.join(self.recipes_dir, d)):
                models[d.strip()] = d
        return models

    def _resolve_model_path(self, raw_path, suffix):
        """Tìm file model trong các vị trí model của recipe.
        suffix: ".onnx" cho cả model phân loại (MODEL_PATHS) và model segmentation."""
        if not isinstance(raw_path, str) or not raw_path.lower().endswith(suffix):
            raise ValueError(f"Model path must point to a {suffix} file: {raw_path!r}")
        nr = os.path.normpath(raw_path)
        bn = os.path.basename(nr)
        mdir = (os.path.join(self.recipes_dir, self.current_model_folder)
                if self.current_model_folder else "")
        if os.path.isabs(nr):
            if os.path.isfile(nr):
                self.model_files.add(nr)
                return nr
            raise FileNotFoundError(f"Model {suffix} file not found: {nr}")

        cands = [
            os.path.join(mdir, nr) if mdir else "",
            os.path.join(SystemConfig.BASE_DIR, nr),
            os.path.join(SystemConfig.BASE_DIR, "models", nr),
            os.path.join(SystemConfig.BASE_DIR, "models", bn),
            os.path.join(SystemConfig.BASE_DIR, "model_goc", nr),
            os.path.join(SystemConfig.BASE_DIR, "model_goc", bn),
            os.path.join(SystemConfig.BASE_DIR, "model_train", nr),
            os.path.abspath(nr),
        ]
        for c in cands:
            if c and os.path.isfile(c):
                self.model_files.add(os.path.abspath(c))
                return c
        raise FileNotFoundError(
            f"Model {suffix} file '{raw_path}' not found for recipe "
            f"'{self.current_model_display}'. Searched: {cands}")

    def _load_points_file(self, fname):
        std_key = self._standardize_key(os.path.basename(fname))
        pts = []
        errs = 0
        try:
            with open(fname, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    ls = line.strip()
                    if not ls:
                        continue
                    bi = ls.find("{")
                    if bi > 0:
                        ls = ls[bi:]
                    try:
                        point = json.loads(ls)
                        SystemConfig.validate_point_box(point)
                        SystemConfig.validate_point_threshold(point)
                        pts.append(point)
                    except json.JSONDecodeError as e:
                        errs += 1
                        print(f"WARN: Invalid JSON in {os.path.basename(fname)}:{line_no}: {e}")
                    except ValueError as e:
                        raise ValueError(f"line {line_no}: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Unable to read points file {fname}: {e}") from e
        if errs:
            raise ValueError(f"Points file {fname} contains {errs} invalid JSON lines")
        return std_key, pts, errs

    def get_needed_cam_ids(self):
        needed = set()
        needed.update(int(CameraKey.cam_token(config["camera"]))
                      for config in self.barcode_cameras.values())
        for k in self.points_cfg.keys():
            m = re.match(r'CAM(\d+)_VT\d+', k)
            if m:
                needed.add(int(m.group(1)))
        for pairs in self.plc_steps.values():
            for cam, _ in pairs:
                needed.add(int(CameraKey.cam_token(cam)))
        return needed

    def _precompute_orb_refs(self):
        self.orb_ref_cache.clear()
        orb, _ = self._get_orb_tools()
        for std_key, roi_list in self.orb_rois.items():
            if not roi_list:
                continue
            gray_ref = self.ref_imgs.get(std_key)
            if gray_ref is None:
                MAIN_LOG.warning(
                    "ORB không có ảnh tham chiếu nên không bù được: recipe=%r, key=%s, "
                    "thiếu ảnh %s trong %s", self.current_model_display, std_key, std_key,
                    os.path.join(self.recipes_dir, self.current_model_folder or "", "reference_images"))
                continue
            h, w = gray_ref.shape[:2]
            cached = []
            for r in roi_list:
                x, y, rw, rh = r["xywh"]
                x1 = max(0, min(int(x), w - 1))
                y1 = max(0, min(int(y), h - 1))
                x2 = max(0, min(int(x + rw), w))
                y2 = max(0, min(int(y + rh), h))
                rz = gray_ref[y1:y2, x1:x2]
                if rz.size == 0:
                    MAIN_LOG.warning(
                        "ORB zone %r nằm ngoài ảnh tham chiếu: recipe=%r, key=%s, xywh=%r, ref=%dx%d",
                        r.get("name"), self.current_model_display, std_key, r["xywh"], w, h)
                    cached.append({"raw": r, "bbox": (x1, y1, x2, y2), "kp_pts": None, "des": None})
                    continue
                kp1, des1 = orb.detectAndCompute(rz, None)
                kp_pts = np.float32([kp.pt for kp in kp1]) if kp1 and des1 is not None else None
                if kp_pts is None:
                    MAIN_LOG.warning(
                        "ORB zone %r không có keypoint nên không bù được: recipe=%r, key=%s, xywh=%r",
                        r.get("name"), self.current_model_display, std_key, r["xywh"])
                cached.append({"raw": r, "bbox": (x1, y1, x2, y2), "kp_pts": kp_pts, "des": des1})
            self.orb_ref_cache[std_key] = cached

    @staticmethod
    def _read_json(path, parse=None):
        """Đọc JSON; mọi lỗi (mở file, JSON hỏng, parse) đều thành RuntimeError."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return parse(data) if parse else data
        except Exception as e:
            raise RuntimeError(f"Unable to read {path}: {e}") from e

    def load_recipe(self, model_display_name, progress_callback=None):
        cuda_ok, environment = GpuSession.check_environment()
        if cuda_ok:
            MAIN_LOG.info("GPU environment: %s", environment)
        else:
            MAIN_LOG.warning("GPU environment not usable, recipe %r will run AI on CPU (slower): %s",
                             model_display_name, environment)

        self._reset_for_recipe(model_display_name)
        if not self.current_model_folder:
            raise FileNotFoundError(f"Recipe directory not found: {model_display_name}")
        mdir = os.path.join(self.recipes_dir, self.current_model_folder)

        self._load_plc_steps(mdir)
        self._load_points(mdir)
        self.presence_points = UnitConfiguration.load_presence_points(mdir)
        model_paths = self._load_model_config(mdir)
        self._load_models(model_paths, progress_callback)
        if self.segmentation is not None:
            if progress_callback:
                progress_callback(100, "Đang nạp model segmentation...")
            self.segmentation.load_models(lambda raw_path: self._resolve_model_path(raw_path, ".onnx"))
        self._check_models_cover_points()
        self._load_orb_rois(mdir)
        self._load_reference_images(mdir)
        self._precompute_orb_refs()
        print(f"Recipe [{model_display_name}] | Points: {self.total_points} | "
              f"Models: {len(self.ai_models)} | ORBs: {len(self.orb_rois)} | "
              f"Refs: {len(self.ref_imgs)} | PLC {SystemConfig.PLC_PROG_REG} = {self.current_plc_program}")

    def _reset_for_recipe(self, model_display_name):
        self.current_model_display = model_display_name
        self.current_model_folder = self.available_models.get(model_display_name)
        self.current_plc_program = SystemConfig.get_plc_program_for_model(model_display_name)
        self.plc_step_delays.clear()

        self.ai_models.clear()
        self.segmentation = None
        self.model_files.clear()
        self.ref_imgs.clear()
        self.points_cfg.clear()
        self.presence_points = []
        self.unit_configuration = None
        self.barcode_cameras = {}
        self.orb_rois.clear()
        self.orb_ref_cache.clear()
        self.plc_steps = {}
        self.model_groups = {}
        self.total_points = 0
        gc.collect()

    def config_fingerprint(self):
        """Dấu vết (đường dẫn, mtime_ns, size) của mọi file cấu hình recipe đang nạp và file model đã nạp.

        Khác lúc nạp = getD / train đã sửa recipe; main chỉ báo, áp dụng khi chọn lại Unit.
        Bỏ qua: archive\\, dltrain*\\, MODELS\\ (thay bằng đúng file model đã nạp), thư mục tạm, file khóa, file .tmp.
        """
        if not self.current_model_folder:
            raise RuntimeError("No recipe is loaded")
        mdir = os.path.join(self.recipes_dir, self.current_model_folder)

        def raise_error(error):
            raise error

        paths = set(self.model_files)
        for root, dirs, files in os.walk(mdir, onerror=raise_error):
            dirs[:] = [d for d in dirs
                       if d != "archive" and not d.startswith(("dltrain", "tmp"))
                       and not (root == mdir and d == "MODELS")]
            for name in files:
                if (name.endswith(".tmp") or ".tmp." in name
                        or name in (RecipeLock.DLTRAIN, RecipeLock.DLTRAIN_SPLIT, RecipeLock.CONFIG)):
                    continue
                paths.add(os.path.join(root, name))
        entries = []
        for path in sorted(paths):
            stat = os.stat(path)
            entries.append((path, stat.st_mtime_ns, stat.st_size))
        return tuple(entries)

    def _load_plc_steps(self, mdir):
        p_file = os.path.join(mdir, "plc_steps.json")
        if not os.path.exists(p_file):
            return

        def parse(raw):
            steps = raw.get("STEPS")
            if not isinstance(steps, dict) or not steps:
                raise ValueError(f"Invalid STEPS in {p_file}: expected nonempty step/camera object, got {steps!r}")
            self.plc_steps = {}
            for step_key, groups in steps.items():
                if not isinstance(groups, list):
                    raise ValueError(
                        f"Invalid STEPS in {p_file}: step={step_key!r}, value={groups!r}; "
                        "expected a list of CAM1_VT1 strings")
                pairs = []
                for index, group in enumerate(groups):
                    match = (re.fullmatch(r"CAM(0|[1-9][0-9]*)_VT(0|[1-9][0-9]*)", group)
                             if isinstance(group, str) else None)
                    if match is None:
                        raise ValueError(
                            f"Invalid STEPS in {p_file}: step={step_key!r}, index={index}, "
                            f"value={group!r}; expected CAM1_VT1")
                    pairs.append((f"CAM{match[1]}", int(match[2])))
                self.plc_steps[int(step_key)] = pairs
            delays = raw.get("DELAY_SECONDS", {})
            if not isinstance(delays, dict):
                raise ValueError(
                    f"Invalid DELAY_SECONDS in {p_file}: expected step/seconds object, got {delays!r}")
            for step_key, value in delays.items():
                try:
                    step = int(step_key)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid DELAY_SECONDS step in {p_file}: step={step_key!r}, value={value!r}") from exc
                if step not in self.plc_steps:
                    continue
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"Invalid DELAY_SECONDS in {p_file}: step={step_key!r}, value={value!r}; "
                        "expected finite seconds >= 0")
                self.plc_step_delays[step] = value
            for step in self.plc_steps:
                self.plc_step_delays.setdefault(step, SystemConfig.DEFAULT_CAPTURE_DELAY_SECONDS)

        self._read_json(p_file, parse)

    def _load_points(self, mdir):
        pts_dir = os.path.join(mdir, "point_configs")
        if not os.path.exists(pts_dir):
            return
        active_groups = {
            CameraKey.point_group_key(pair[0], pair[1])
            for pairs in self.plc_steps.values()
            if isinstance(pairs, (list, tuple))
            for pair in pairs
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        }
        for fname in sorted(glob.glob(os.path.join(pts_dir, "*.txt"))):
            if self._standardize_key(os.path.basename(fname)) not in active_groups:
                continue
            std_key, pts, _ = self._load_points_file(fname)
            self.points_cfg[std_key] = pts
            self.total_points += len(pts)
            if not pts:
                print(f"WARN: {os.path.basename(fname)} is empty; {std_key} has 0 points")

    def _load_model_config(self, mdir):
        """Đọc MODEL_PATHS và MODEL_GROUPS trong models_used.json."""
        mod_file = os.path.join(mdir, "models_used.json")
        mod = self._read_json(mod_file)
        if not isinstance(mod, dict):
            raise ValueError(f"Invalid model configuration in {mod_file}: expected object, got {mod!r}")
        self._validate_recipe_config(mod.get("SEGMENTATION"))
        has_points = any(self.points_cfg.values())
        model_paths_to_load = mod.get("MODEL_PATHS", {})
        if not isinstance(model_paths_to_load, dict) or (has_points and not model_paths_to_load):
            raise ValueError(
                f"Recipe '{self.current_model_display}' is missing MODEL_PATHS in {mod_file}")

        self.model_groups = mod.get("MODEL_GROUPS", {})
        if not isinstance(self.model_groups, dict) or (has_points and not self.model_groups):
            raise ValueError(
                f"Recipe '{self.current_model_display}' is missing MODEL_GROUPS in {mod_file}")
        self._validate_model_groups(model_paths_to_load, mod_file)
        used = self._used_model_keys()
        unused = sorted(set(model_paths_to_load).difference(used))
        if unused:
            MAIN_LOG.warning("Recipe %r: bỏ qua MODEL_PATHS không dùng cho point nào trong plc_steps: %r",
                             self.current_model_display, unused)
        return {key: path for key, path in model_paths_to_load.items() if key in used}

    def _validate_model_groups(self, model_paths, config_path):
        for vt_key, cameras in self.model_groups.items():
            if not re.fullmatch(r"VT(0|[1-9][0-9]*)", vt_key):
                raise ValueError(f"Invalid MODEL_GROUPS key in {config_path}: {vt_key!r}; expected VT1, VT2, ...")
            if not isinstance(cameras, dict):
                raise ValueError(
                    f"Invalid MODEL_GROUPS in {config_path}: {vt_key}={cameras!r}; expected camera object")
            for cam_key, rules in cameras.items():
                if not re.fullmatch(r"CAM(0|[1-9][0-9]*)", cam_key):
                    raise ValueError(
                        f"Invalid MODEL_GROUPS key in {config_path}: {vt_key}/{cam_key!r}; expected CAM1, CAM2, ...")
                if not isinstance(rules, dict):
                    raise ValueError(
                        f"Invalid MODEL_GROUPS in {config_path}: {vt_key}/{cam_key}={rules!r}; "
                        "expected model/point-list object")
                if None in rules.values() and len(rules) > 1:
                    raise ValueError(
                        f"Invalid MODEL_GROUPS in {config_path}: {vt_key}/{cam_key}={rules!r}; "
                        "null (all points) cannot be combined with other models")
                assigned = {}
                for model_key, point_ids in rules.items():
                    if model_key not in model_paths:
                        raise ValueError(
                            f"MODEL_GROUPS references a missing MODEL_PATHS entry in {config_path}: "
                            f"{vt_key}/{cam_key}, model={model_key!r}, points={point_ids!r}")
                    if point_ids is not None and (
                            not isinstance(point_ids, list)
                            or any(type(point_id) is not int for point_id in point_ids)):
                        raise ValueError(
                            f"Invalid MODEL_GROUPS in {config_path}: {vt_key}/{cam_key}, "
                            f"model={model_key!r}, points={point_ids!r}; expected integer list or null")
                    for point_id in point_ids or ():
                        if point_id in assigned:
                            raise ValueError(
                                f"Invalid MODEL_GROUPS in {config_path}: {vt_key}/{cam_key}, point D{point_id} "
                                f"is assigned to both {assigned[point_id]!r} and {model_key!r}")
                        assigned[point_id] = model_key

    def _used_model_keys(self):
        """Model trong MODEL_GROUPS được chọn cho ít nhất một point của CAM/VT đang chạy."""
        used = set()
        for pairs in self.plc_steps.values():
            for cam, vt in pairs:
                point_ids = {point["POINT"] for point in self.points_cfg[CameraKey.point_group_key(cam, vt)]}
                for model_key, ids in self.model_groups.get(f"VT{vt}", {}).get(cam, {}).items():
                    if ids is None or point_ids.intersection(ids):
                        used.add(model_key)
        return used

    def _load_models(self, model_paths_to_load, progress_callback=None):
        model_display_name = self.current_model_display
        wc = {"done": 0, "total": max(1, len(model_paths_to_load))}
        wl = threading.Lock()
        if progress_callback:
            progress_callback(0, "Đang nạp dữ liệu...")

        def _load_and_warmup(item):
            m_name, raw_p = item
            try:
                full_p = self._resolve_model_path(raw_p, ".onnx")
                t0 = time.time()
                model = OnnxBackend(full_p, SystemConfig.AI_DEVICE)
                model._infer_lock = threading.Lock()
                model.model_name = m_name
                bs = max(1, SystemConfig.AI_MAX_BATCH_SIZE)
                warm_probs = model.predict_batch([np.zeros((224, 224, 3), dtype=np.uint8)] * bs)
                if warm_probs.shape != (bs, len(model.names)):
                    raise RuntimeError(f"Model .onnx returned probs shape {warm_probs.shape}, "
                                       f"expected ({bs}, {len(model.names)})")
                el = round(time.time() - t0, 2)
                with wl:
                    wc["done"] += 1
                    pct = int(wc["done"] * 100 / wc["total"])
                # In class names để verify thứ tự OK/NG không bị đảo
                print(f"   [{pct:>3}%] {m_name} warmup OK ({el}s) | classes={model.names}")
                print(f"      Model path: {full_p}")
                if progress_callback:
                    progress_callback(pct, f"Đã nạp {m_name} ({pct}%)")
                return m_name, model
            except Exception as e:
                MAIN_LOG.error(f"Load model {m_name} failed", exc_info=True)
                raise RuntimeError(
                    f"Unable to load model '{m_name}' ({raw_p}) for recipe "
                    f"'{model_display_name}': {e}") from e

        with ThreadPoolExecutor(max_workers=SystemConfig.MODEL_WARMUP_WORKERS) as ex:
            for m_name, obj in ex.map(_load_and_warmup, model_paths_to_load.items()):
                self.ai_models[m_name] = obj

    def _check_models_cover_points(self):
        """Mỗi điểm kiểm tra trong plc_steps phải chọn được một model."""
        for step, pairs in self.plc_steps.items():
            for pair in pairs:
                cam = CameraKey.cam_token(pair[0])
                vitri = pair[1]
                sk = CameraKey.point_group_key(pair[0], vitri)
                for point in self.points_cfg[sk]:
                    pid = point.get("POINT", "?")
                    model = self.select_model_for_point(cam, vitri, pid)
                    if model is None:
                        raise ValueError(
                            f"Recipe '{self.current_model_display}' is missing a model in MODEL_GROUPS for "
                            f"step {step}, {sk}, point D{pid}")
                    key = f"{sk}_D{pid}"
                    if key in self.unit_configuration.presence_points:
                        names = model.names
                        labels = names.values() if isinstance(names, dict) else names
                        labels = [str(label).upper() for label in labels]
                        if (any(("OK" in label) == ("NG" in label) for label in labels)
                                or not any("OK" in label for label in labels)
                                or not any("NG" in label for label in labels)):
                            raise ValueError(
                                f"Recipe '{self.current_model_display}', presence {key}: "
                                f"model classes must distinguish OK (present) and NG (empty), got {names!r}")

    def _load_orb_rois(self, mdir):
        o_file = os.path.join(mdir, "orb_rois.json")
        if not os.path.exists(o_file):
            return
        try:
            with open(o_file, 'r', encoding='utf-8') as f:
                raw_orb = json.load(f)
        except (OSError, ValueError) as e:
            raise ValueError(f"Unable to read {o_file}: {e}") from e
        if not isinstance(raw_orb, dict):
            raise ValueError(
                f"{o_file}: expected an object of CAM/VT -> zone list, "
                f"got {type(raw_orb).__name__}")
        for k, zones in raw_orb.items():
            m = re.fullmatch(r"cam(\d+)[_]?vt(\d+)", str(k).strip().lower())
            if not m:
                raise ValueError(
                    f"{o_file}: key {k!r} does not match CAMn_VTn; "
                    "ORB compensation would be silently ignored")
            std_key = f"CAM{m.group(1)}_VT{m.group(2)}"
            if std_key in self.orb_rois:
                raise ValueError(f"{o_file}: duplicate key after normalizing {k!r} -> {std_key}")
            if not isinstance(zones, list):
                raise ValueError(
                    f"{o_file}: {k!r} must be a list of zones, got {type(zones).__name__}")
            for index, zone in enumerate(zones):
                context = f"{o_file}: {k!r}[{index}]"
                if not isinstance(zone, dict) or not isinstance(zone.get("name"), str):
                    raise ValueError(f"{context}: expected an object with a string 'name': {zone!r}")
                xywh = zone.get("xywh")
                if (not isinstance(xywh, (list, tuple)) or len(xywh) != 4
                        or any(type(value) is not int for value in xywh)
                        or xywh[2] <= 0 or xywh[3] <= 0):
                    raise ValueError(
                        f"{context}: xywh must be four integers (x, y, positive w, positive h): {xywh!r}")
                x, y, w, h = xywh
                if x < 0 or y < 0 or x + w > SystemConfig.CAMERA_WIDTH or y + h > SystemConfig.CAMERA_HEIGHT:
                    raise ValueError(
                        f"{context}: xywh={xywh!r} exceeds camera frame "
                        f"{SystemConfig.CAMERA_WIDTH}x{SystemConfig.CAMERA_HEIGHT}")
            self.orb_rois[std_key] = zones

    def _load_reference_images(self, mdir):
        ref_dir = os.path.join(mdir, "reference_images")
        if os.path.exists(ref_dir):
            # Chỉ đọc ảnh nằm trực tiếp trong VT*/; bỏ qua lịch sử trong VT*/archive.
            loaded_paths = {}
            for ipath in sorted(glob.glob(os.path.join(ref_dir, "VT*", "*.*"))):
                if ipath.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img = cv2.imread(ipath, 0)
                    if img is not None:
                        key = self._standardize_key(os.path.basename(ipath))
                        if img.shape[:2] != (SystemConfig.CAMERA_HEIGHT, SystemConfig.CAMERA_WIDTH):
                            MAIN_LOG.warning(
                                "Ảnh tham chiếu ORB %s có kích thước %dx%d khác camera %dx%d; bù ORB có thể lệch: %s",
                                key, img.shape[1], img.shape[0],
                                SystemConfig.CAMERA_WIDTH, SystemConfig.CAMERA_HEIGHT, ipath)
                        if key in loaded_paths:
                            MAIN_LOG.warning(
                                "Trùng ảnh tham chiếu ORB cho %s: bỏ %s, dùng %s; chỉ nên giữ một file",
                                key, loaded_paths[key], ipath)
                        loaded_paths[key] = ipath
                        self.ref_imgs[key] = img
                    else:
                        MAIN_LOG.warning("Không đọc được ảnh tham chiếu ORB: path=%s", ipath)

    def _validate_recipe_config(self, segmentation_config=None):
        if not self.plc_steps:
            raise ValueError("Thiếu bước trong plc_steps.json")
        active_groups = {
            CameraKey.point_group_key(cam, vt)
            for pairs in self.plc_steps.values() for cam, vt in pairs
        }
        seg_checks = {}
        if segmentation_config:
            if (not isinstance(segmentation_config, dict)
                    or not isinstance(segmentation_config.get("CHECKS"), dict)):
                raise ValueError(f"Recipe {self.current_model_display!r}: SEGMENTATION requires CHECKS object")
            seg_checks = segmentation_config["CHECKS"]
        self.unit_configuration = UnitConfiguration(
            {key: self.points_cfg.get(key, []) for key in active_groups},
            self.presence_points, self.current_model_display, seg_checks)
        if segmentation_config:
            self.segmentation = SegmentationInspector(
                segmentation_config, self.unit_configuration, active_groups,
                os.path.join(self.recipes_dir, self.current_model_folder, "models_used.json"))
        errors = []
        for step, pairs in self.plc_steps.items():
            for cam, vt in pairs:
                sk = CameraKey.point_group_key(cam, vt)
                has_segment = any(region["ENABLE"] for region in seg_checks.get(sk, {}).get("REGIONS", []))
                if not self.points_cfg.get(sk) and not has_segment:
                    errors.append(f"Step {step}: '{sk}' has no points or enabled segmentation regions")
                self.points_cfg.setdefault(sk, [])
        if errors:
            raise ValueError(f"Recipe '{self.current_model_display}' is invalid: " + "; ".join(errors))
        self.barcode_cameras = self.unit_configuration.barcode_cameras(
            self.current_model_display, self.plc_steps)
        captured_groups = [CameraKey.point_group_key(cam, vt)
                           for pairs in self.plc_steps.values() for cam, vt in pairs]
        if len(captured_groups) != len(set(captured_groups)):
            raise ValueError(f"Recipe {self.current_model_display!r}: duplicate CAM/VT across PLC steps")

    def _standardize_key(self, name):
        m = re.search(r'cam(\d+)[_]?vt(\d+)', name.lower())
        if m:
            return f"CAM{m.group(1)}_VT{m.group(2)}"
        print(f"WARN: Could not parse '{name}'; using fallback: {name.upper()}")
        return name.upper()

    def compute_orb_dxdy(self, std_key, gray_new):
        cached = self.orb_ref_cache.get(std_key)
        zones = []
        if not cached or gray_new is None:
            return zones
        orb, bf = self._get_orb_tools()
        h_new, w_new = gray_new.shape[:2]
        for cz in cached:
            zone = dict(cz["raw"])
            x1, y1, x2, y2 = cz["bbox"]
            kp1_pts = cz["kp_pts"]
            des1 = cz["des"]
            x1c = max(0, min(x1, w_new - 1))
            y1c = max(0, min(y1, h_new - 1))
            x2c = max(0, min(x2, w_new))
            y2c = max(0, min(y2, h_new))
            nz = gray_new[y1c:y2c, x1c:x2c]
            if kp1_pts is None or des1 is None or nz.size == 0:
                zone["dxdy"] = (0.0, 0.0)
                zones.append(zone)
                continue
            kp2, des2 = orb.detectAndCompute(nz, None)
            if not kp2 or des2 is None:
                zone["dxdy"] = (0.0, 0.0)
                zones.append(zone)
                continue
            matches = bf.match(des1, des2)
            if len(matches) < SystemConfig.ORB_MIN_MATCHES:
                zone["dxdy"] = (0.0, 0.0)
                zones.append(zone)
                continue
            dxs, dys = [], []
            for m in matches:
                x1p, y1p = kp1_pts[m.queryIdx]
                x2p, y2p = kp2[m.trainIdx].pt
                dxs.append(x2p - x1p)
                dys.append(y2p - y1p)
            zone["dxdy"] = (float(np.median(dxs)), float(np.median(dys)))
            zones.append(zone)
        return zones

    def select_model_for_point(self, cam, vitri, pt_id):
        vt_key = f"VT{vitri}"
        cam_key = f"CAM{cam}"
        cam_rules = self.model_groups.get(vt_key, {}).get(cam_key, {})
        for m_key, pts_list in cam_rules.items():
            if pts_list is None or pt_id in pts_list:
                return self.ai_models.get(m_key)
        return None


# ================= UI COMPONENTS =================
class ResultImageCanvas(tk.Canvas):
    MIN_ZOOM = 1.0
    MAX_ZOOM = 8.0
    ZOOM_STEP = 1.2

    def __init__(self, parent, text):
        super().__init__(parent, width=1000, height=528, borderwidth=1,
                         relief="solid", highlightthickness=0, cursor="fleur")
        self.source_image = None
        self.original_image = None
        self.roi_views = []
        self.roi_menu = tk.Menu(self, tearoff=0)
        self.zoom = self.MIN_ZOOM
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.drag_position = None
        self.imgtk = None
        self.display_text = None
        self.bind("<MouseWheel>", self.on_mousewheel)
        self.bind("<Button-4>", self.on_mousewheel)
        self.bind("<Button-5>", self.on_mousewheel)
        self.bind("<ButtonPress-1>", self.start_drag)
        self.bind("<B1-Motion>", self.drag_image)
        self.bind("<ButtonRelease-1>", self.stop_drag)
        self.bind("<Button-3>", self.show_roi_menu)
        self.bind("<Configure>", self.render_image)
        self.show_text(text)

    def show_frame(self, frame, reset_view=True, roi_views=()):
        if frame is None or frame.size == 0:
            return
        self.show_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                        reset_view, roi_views)

    def show_image(self, image, reset_view=True, roi_views=()):
        self.roi_menu.unpost()
        self.roi_views = roi_views
        self.original_image = image
        self.source_image = image
        self.display_text = None
        if reset_view:
            self.zoom = self.MIN_ZOOM
            self.offset_x = 0.0
            self.offset_y = 0.0
        self.render_roi_colors()

    def show_text(self, text="", **_kw):
        self.roi_menu.unpost()
        self.roi_views = []
        self.original_image = None
        self.source_image = None
        self.imgtk = None
        self.display_text = text
        self.delete(tk.ALL)
        self.create_text(self.winfo_width() // 2, self.winfo_height() // 2, text=text,
                         font=_kw.get("font", ("Arial", 30)),
                         fill=_kw.get("fg", "blue"),
                         justify=tk.CENTER, tags="display_text")

    def show_roi_menu(self, event):
        self.roi_menu.unpost()
        if self.source_image is None:
            return "break"
        _, _, dw, dh, bx, by = self.get_display_geometry()
        iw, ih = self.source_image.size
        x = (event.x - bx - self.offset_x) * iw / dw
        y = (event.y - by - self.offset_y) * ih / dh
        for view in reversed(self.roi_views):
            left, top, width, height = view["bounds"]
            if not (left <= x < left + width and top <= y < top + height):
                continue
            fh, fw = view["frame"].shape[:2]
            rx, ry = (x - left) * fw / width, (y - top) * fh / height
            for roi in reversed(view["rois"]):
                if roi.get("read_only"):
                    continue
                xn, yn, width, height = roi["box"]
                if not roi["manual_ok"] and xn <= rx <= xn + width and yn <= ry <= yn + height:
                    self.roi_menu.delete(0, tk.END)
                    self.roi_menu.add_command(label="Chuyển OK",
                                              command=lambda r=roi: self.mark_roi_ok(r))
                    try:
                        self.roi_menu.tk_popup(event.x_root, event.y_root)
                    finally:
                        self.roi_menu.grab_release()
                    return "break"
        return "break"

    def mark_roi_ok(self, roi):
        roi["manual_ok"] = True
        self.render_roi_colors()

    def render_roi_colors(self):
        if not any(roi["manual_ok"] for view in self.roi_views for roi in view["rois"]):
            self.source_image = self.original_image
            self.render_image()
            return
        image = np.array(self.original_image)
        for view in self.roi_views:
            accepted = [roi for roi in view["rois"] if roi["manual_ok"]]
            if not accepted:
                continue
            mask = np.zeros(view["frame"].shape[:2], dtype=np.uint8)
            for roi in accepted:
                xn, yn, width, height = roi["box"]
                cv2.rectangle(mask, (xn, yn), (xn + width, yn + height), 255, 5)
                cv2.putText(mask, f"D_{roi['point']}", (xn, yn - 10),
                            cv2.FONT_HERSHEY_COMPLEX, 1, 255, 2)
            left, top, width, height = view["bounds"]
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
            image[top:top + height, left:left + width][mask > 0] = (0, 255, 0)
        self.source_image = Image.fromarray(image)
        self.render_image()

    def get_display_geometry(self):
        iw, ih = self.source_image.size
        cw = max(self.winfo_width(), 1)
        ch = max(self.winfo_height(), 1)
        sc = min(cw / iw, ch / ih)
        dw = max(1, round(iw * sc * self.zoom))
        dh = max(1, round(ih * sc * self.zoom))
        return cw, ch, dw, dh, (cw - dw) / 2, (ch - dh) / 2

    def constrain_offset(self):
        cw, ch, dw, dh, bx, by = self.get_display_geometry()
        self.offset_x = 0.0 if dw <= cw else min(max(self.offset_x, cw - bx - dw), -bx)
        self.offset_y = 0.0 if dh <= ch else min(max(self.offset_y, ch - by - dh), -by)

    def render_image(self, event=None):
        if self.source_image is None:
            if self.display_text is not None:
                self.coords("display_text", self.winfo_width() // 2, self.winfo_height() // 2)
            return
        cw, ch, dw, dh, bx, by = self.get_display_geometry()
        self.constrain_offset()
        iw, ih = self.source_image.size
        sx, sy = dw / iw, dh / ih
        ix, iy = bx + self.offset_x, by + self.offset_y
        sl = max(0, min(iw - 1, int(np.floor(-ix / sx))))
        st = max(0, min(ih - 1, int(np.floor(-iy / sy))))
        sr = max(sl + 1, min(iw, int(np.ceil((cw - ix) / sx))))
        sb = max(st + 1, min(ih, int(np.ceil((ch - iy) / sy))))
        rsp = Image.Resampling.BILINEAR if self.zoom <= 2.0 else Image.Resampling.LANCZOS
        vi = self.source_image.crop((sl, st, sr, sb)).resize(
            (max(1, round((sr - sl) * sx)), max(1, round((sb - st) * sy))), rsp)
        self.imgtk = ImageTk.PhotoImage(vi)
        self.delete(tk.ALL)
        self.create_image(ix + sl * sx, iy + st * sy, anchor=tk.NW, image=self.imgtk)

    def on_mousewheel(self, event):
        if self.source_image is None:
            return "break"
        zi = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
        nz = max(self.MIN_ZOOM, min(
            self.zoom * self.ZOOM_STEP if zi else self.zoom / self.ZOOM_STEP, self.MAX_ZOOM))
        if nz == self.zoom:
            return "break"
        _, _, dw, dh, bx, by = self.get_display_geometry()
        ix = (event.x - bx - self.offset_x) / dw
        iy = (event.y - by - self.offset_y) / dh
        self.zoom = nz
        _, _, ndw, ndh, nbx, nby = self.get_display_geometry()
        self.offset_x = event.x - nbx - ix * ndw
        self.offset_y = event.y - nby - iy * ndh
        self.render_image()
        return "break"

    def start_drag(self, event):
        if self.source_image is not None:
            self.drag_position = (event.x, event.y)
        return "break"

    def drag_image(self, event):
        if self.source_image is None or self.drag_position is None:
            return "break"
        lx, ly = self.drag_position
        self.offset_x += event.x - lx
        self.offset_y += event.y - ly
        self.drag_position = (event.x, event.y)
        self.render_image()
        return "break"

    def stop_drag(self, event):
        self.drag_position = None
        return "break"


class ResultCheck(tk.Frame):
    RESULT_COLORS = {"OK": "green", "NG": "red", "ABSENT": "gray",
                     "ERROR": "red", "PENDING": "blue"}

    def __init__(self, parent, pm_mode):
        super().__init__(parent)
        self.pm_mode = pm_mode
        self.grid(sticky="nsew")
        for i in range(4):
            self.rowconfigure(i, minsize=100 if i == 1 else 10,
                              weight=1 if i in (1, 3) else 0)
        for j in range(4):
            self.columnconfigure(j, minsize=500 if j == 0 else (100 if j < 3 else 240), weight=1)
        init_text = ("PM MODE\nHÃY CHO MÁY PM VÀO!! "
                     if self.pm_mode else "RUN MODE\nSẴN SÀNG CHẠY")
        self.label_image_1 = ResultImageCanvas(self, init_text)
        self.label_image_1.grid(row=0, column=0, rowspan=4, columnspan=3, sticky=tk.NSEW)
        self.label1 = tk.Label(self, text="RESULT", font=("Arial Bold", 15),
                               borderwidth=1, relief="solid", bg="yellow")
        self.label1.grid(row=0, column=3, sticky=tk.NSEW)
        self.unit_results_frame = tk.Frame(self)
        self.unit_results_frame.grid(row=1, column=3, sticky=tk.NSEW)
        self.unit_result_labels = {}
        self.unit_title_labels = {}
        self.set_units(())
        self.history_label = tk.Label(self,
                                      text="BODY NO NG" if SystemConfig.BODY_HISTORY_NG_ONLY else "BODY NO OK / NG",
                                      font=("Arial Bold", 15), borderwidth=1,
                                      relief="solid", bg="yellow")
        self.history_label.grid(row=2, column=3, sticky=tk.NSEW)
        self.history_listbox = tk.Listbox(self, selectmode=tk.SINGLE, borderwidth=1,
                                          relief="solid", exportselection=False)
        self.history_listbox.grid(row=3, column=3, sticky=tk.NSEW)
        self.history_scroll = tk.Scrollbar(self, orient=tk.VERTICAL,
                                           command=self.history_listbox.yview)
        self.history_listbox["yscrollcommand"] = self.history_scroll.set
        self.history_scroll.grid(row=3, column=3, sticky=tk.NS + tk.E)

    def set_units(self, units):
        for widget in self.unit_results_frame.winfo_children():
            widget.destroy()
        self.unit_result_labels.clear()
        self.unit_title_labels.clear()
        for unit in sorted(units, key=UnitConfiguration.unit_sort_key):
            cell = tk.Frame(self.unit_results_frame, bd=1, relief="solid")
            cell.pack(fill=tk.BOTH, expand=True)
            title = tk.Label(cell, text=UnitConfiguration.unit_label(unit),
                             font=("Arial Bold", 15), wraplength=0)
            title.pack(fill=tk.X)
            self.unit_title_labels[unit] = title
            label = tk.Label(cell, text="---", font=("Arial", 38), bg="orange")
            label.pack(fill=tk.BOTH, expand=True)
            self.unit_result_labels[unit] = label
        if not self.unit_result_labels:
            tk.Label(self.unit_results_frame, text="Chưa nạp cấu hình",
                     font=("Arial", 15), bg="orange").pack(fill=tk.BOTH, expand=True)

    def set_results(self, results):
        if set(results) != set(self.unit_result_labels):
            raise ValueError(
                f"Result units do not match UI: results={results!r}, "
                f"configured_units={tuple(self.unit_result_labels)!r}")
        for unit, state in results.items():
            self.unit_result_labels[unit].configure(
                text=state, bg=self.RESULT_COLORS[state],
                font=("Arial", 38))

    def set_unit_status(self, unit, result, barcode):
        if unit not in self.unit_result_labels:
            raise ValueError(
                f"Unit status has no UI cell: UNIT_ID={unit!r}, result={result!r}, "
                f"barcode={barcode!r}, configured_units={tuple(self.unit_result_labels)!r}")
        self.unit_result_labels[unit].configure(
            text="---" if result == "PENDING" else result,
            bg=self.RESULT_COLORS[result], font=("Arial", 38))
        title = UnitConfiguration.unit_label(unit)
        self.unit_title_labels[unit].configure(text=f"{title} ({barcode})" if barcode else title)

    def set_status(self, text, color):
        for label in self.unit_result_labels.values():
            label.configure(text=text, bg=color, font=("Arial", 38 if len(text) <= 6 else -26))


class StatisticsDetail(ttk.LabelFrame):
    def __init__(self, parent):
        super().__init__(parent, text="Chi tiết", padding=8)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        self.record = None
        self.image_paths = {}

        self.details = tk.Text(self, height=6, width=1, wrap=tk.WORD,
                               font=("Arial", 11), padx=6, pady=4, state=tk.DISABLED)
        scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.details.yview)
        self.details.configure(yscrollcommand=scrollbar.set)
        self.details.grid(row=0, column=0, sticky=tk.EW)
        scrollbar.grid(row=0, column=1, sticky=tk.NS)

        image_picker = ttk.Frame(self)
        image_picker.grid(row=1, column=0, columnspan=2, sticky=tk.EW, pady=(8, 6))
        ttk.Label(image_picker, text="Ảnh NG").pack(side=tk.LEFT, padx=(0, 8))
        self.open_image_button = ttk.Button(image_picker, text="MỞ ẢNH ĐANG CHỌN",
                                            command=self.open_selected_image, state=tk.DISABLED)
        self.open_image_button.pack(side=tk.RIGHT, padx=(8, 0))
        self.image_combo = ttk.Combobox(image_picker, state="disabled", width=1)
        self.image_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.image_combo.bind("<<ComboboxSelected>>", self.show_image)

        self.image_view = ResultImageCanvas(self, "")
        self.image_view.configure(width=1, height=1)
        self.image_view.grid(row=2, column=0, columnspan=2, sticky=tk.NSEW)
        self.image_view.bind("<Double-Button-1>", self.open_selected_image)
        self.image_view.show_text("Chọn một lượt kiểm tra", font=("Arial", 12))

    def show_record(self, record, shift_name):
        if record == self.record:
            return
        previous_image = ""
        if record and self.record and record["id"] == self.record["id"]:
            previous_image = self.image_combo.get()
        self.record = record
        self.image_paths = {}
        self.image_combo.set("")
        self.image_combo.configure(values=(), state="disabled")
        self.open_image_button.configure(state=tk.DISABLED)

        self.details.configure(state=tk.NORMAL)
        self.details.delete("1.0", tk.END)
        if record:
            self.details.insert("1.0",
                                f"Lần kiểm tra: {record['check_no']}\n"
                                f"Ca: {shift_name or '—'}\n"
                                f"Bắt đầu kiểm tra: {record['created_at'] or '—'}\n"
                                f"Cập nhật kết quả: {record['updated_at'] or '—'}\n"
                                f"Danh sách điểm NG: {record['ng_points'] or '—'}")
        self.details.configure(state=tk.DISABLED)
        self.details.yview_moveto(0)
        if record is None:
            self.image_view.show_text("Chọn một lượt kiểm tra", font=("Arial", 12))
            return

        try:
            frames = InspectionFrameStore.query(record["id"])
        except Exception:
            self.image_view.show_text("Không tải được danh sách ảnh NG", font=("Arial", 12), fg="red")
            MAIN_LOG.exception("Không đọc được danh sách ảnh NG: check_id=%s, barcode=%r",
                               record["id"], record["barcode"])
            raise
        if record["image_path"]:
            self.image_paths["Ảnh tổng hợp"] = record["image_path"]
        for frame in frames:
            camera_position = CameraKey.point_group_key(frame["camera"], frame["vitri"])
            self.image_paths[f"{camera_position} | Ảnh {frame['frame_no']}"] = frame["image_path"]
        if not self.image_paths:
            self.image_view.show_text("Không có ảnh NG", font=("Arial", 12))
            return

        self.image_combo.configure(values=tuple(self.image_paths), state="readonly")
        self.image_combo.set(previous_image if previous_image in self.image_paths
                             else next(iter(self.image_paths)))
        self.open_image_button.configure(state=tk.NORMAL)
        self.show_image()

    def show_image(self, event=None):
        path = self.image_paths.get(self.image_combo.get())
        if path is None:
            return
        try:
            with Image.open(path) as image:
                preview = image.convert("RGB")
        except OSError as exc:
            self.image_view.show_text("Không đọc được ảnh NG", font=("Arial", 12), fg="red")
            MAIN_LOG.exception("Không đọc được ảnh NG: check_id=%s, barcode=%r, path=%r",
                               self.record["id"], self.record["barcode"], path)
            raise OSError(f"Không đọc được ảnh NG: check_id={self.record['id']}, path={path!r}") from exc
        self.image_view.show_image(preview)

    def open_selected_image(self, event=None):
        path = self.image_paths.get(self.image_combo.get())
        if path is None:
            return "break"
        try:
            os.startfile(path)
        except OSError as exc:
            error = (f"Không mở được ảnh NG: check_id={self.record['id']}, "
                     f"path={path!r}, error={exc}")
            MAIN_LOG.exception(error)
            messagebox.showerror("Lỗi mở ảnh NG", error, parent=self.winfo_toplevel())
            raise OSError(error) from exc
        return "break"


class StationInfor(tk.Frame):
    def __init__(self, parent, pm_mode):
        super().__init__(parent, bd=2, relief="groove")
        self.pm_mode = pm_mode
        self.grid(sticky="nsew")
        for i, mw in enumerate([120, 100, 100, 100, 120, 120, 120]):
            self.columnconfigure(i, minsize=mw, weight=1)
        self.rowconfigure(0, minsize=50, weight=1)
        self.rowconfigure(1, minsize=50, weight=1)

        md = "-"
        if parent.recipe is not None and parent.recipe.current_model_display:
            md = (f"{parent.recipe.current_model_display} "
                  f"({SystemConfig.PLC_PROG_REG}={parent.recipe.current_plc_program})")

        # (tên thuộc tính, text, cột, hàng, màu chữ, cỡ chữ, in đậm)
        widgets = [
            ("label_1", "Unit:", 0, 0, "orange", 20, False),
            ("label_4", f"{md}", 1, 0, "black", 20, True),
            ("label_2", "Body No:", 2, 0, "orange", 17, False),
            ("label_5", "-", 3, 0, "black", 20, False),
            ("label_3", "Time:", 0, 1, "orange", 20, False),
            ("label_6", "0,00 s", 1, 1, "black", 20, False),
            ("label_20", "Checkpoint:", 2, 1, "orange", 20, False),
            ("label_7", "0", 3, 1, "black", 20, False),
            ("label_8", "Q'ty OK", 4, 0, "orange", 20, False),
            ("label_11", "0", 4, 1, "green", 20, False),
            ("label_9", "Q'ty NG", 5, 0, "red", 20, False),
            ("label_12", "0", 5, 1, "red", 20, False),
            ("label_10", "Total", 6, 0, "orange", 20, False),
            ("label_13", "0", 6, 1, "blue", 20, False),
        ]
        for attr, txt, col, row, fg, fs, bold in widgets:
            font = ("Arial", fs, "bold") if bold else ("Arial", fs)
            lbl = tk.Label(self, text=txt, font=font, fg=fg)
            lbl.grid(column=col, row=row, sticky=tk.NSEW)
            setattr(self, attr, lbl)
        # Báo recipe trên đĩa khác bản đang chạy (getD / train vừa lưu); chỉ hiện khi có thông báo
        self.label_recipe_notice = tk.Label(self, text="", font=("Arial", 14, "bold"), fg="black", bg="yellow")
        self.label_recipe_notice.grid(column=0, row=2, columnspan=7, sticky=tk.NSEW)
        self.label_recipe_notice.grid_remove()


class DynamicButtonFrame(tk.Frame):
    BUTTON_ROWS = 2

    def __init__(self, parent, pm_mode):
        super().__init__(parent, bd=5, relief="groove")
        self.grid(sticky="nsew")
        self.pm_mode = pm_mode
        self.selected_cam_buttons = []
        self.buttons = {}
        self.parent_app = parent
        for i in range(11):
            self.columnconfigure(i, minsize=10, weight=1)
        self.rowconfigure(0, minsize=10, weight=1)
        self.rowconfigure(1, minsize=10, weight=1)

    def rebuild_buttons(self, all_cam_keys, active_mode_keys=None):
        for w in self.winfo_children():
            w.destroy()
        self.buttons.clear()
        self.selected_cam_buttons.clear()
        if active_mode_keys is None:
            active_mode_keys = set(all_cam_keys)
        style = {"fg": "yellow", "width": 18, "height": 2, "bd": 2, "relief": "flat",
                 "font": ("Times New Roman", 11, "bold"), "highlightthickness": 0, "takefocus": 0}
        for idx, key in enumerate(all_cam_keys):
            active = key in active_mode_keys
            btn = tk.Button(self, text=key,
                            bg="GREEN" if active else "GRAY",
                            activebackground="#27ae60" if active else "GRAY",
                            activeforeground="white",
                            cursor="hand2" if active else "arrow",
                            state=tk.NORMAL if active else tk.DISABLED,
                            **style,
                            command=lambda k=key: self._show_cam(k))
            btn.grid(column=idx // self.BUTTON_ROWS, row=idx % self.BUTTON_ROWS,
                     sticky=tk.NSEW, padx=2, pady=2)
            self.buttons[key] = btn
        total = len(all_cam_keys)
        ng_pos = total % self.BUTTON_ROWS
        if self.parent_app.PM:
            col, row, rspan = (total + self.BUTTON_ROWS - 1) // self.BUTTON_ROWS, 0, 1
        elif ng_pos == 0:
            col, row, rspan = total // self.BUTTON_ROWS, 0, self.BUTTON_ROWS
        else:
            col, row, rspan = total // self.BUTTON_ROWS, ng_pos, 1
        if self.parent_app.selected_body_history is not None:
            self.btn_xem_ng = tk.Button(self, text="BACK", fg="white", bg="green",
                                        font=("Arial Bold", 13), width=15, height=1,
                                        takefocus=0, command=self.parent_app.back_to_latest_cycle)
        else:
            self.btn_xem_ng = tk.Button(self, text="XEM ẢNH NG", fg="white", bg="red",
                                        font=("Arial Bold", 13), width=15, height=1,
                                        takefocus=0, command=self.show_ng_frames)
        self.btn_xem_ng.grid(column=col, row=row, rowspan=rspan, sticky=tk.NSEW)
        if self.parent_app.PM:
            self.btn_pm_ok = tk.Button(self, text="PM OK", fg="white", bg="blue",
                                       font=("Arial Bold", 13), width=15, height=1,
                                       takefocus=0, command=self.parent_app.toggle_pm_mode)
            self.btn_pm_ok.grid(column=col, row=row + 1, sticky=tk.NSEW)

    def _clear_cam_button_highlight(self):
        for w, bg, fg, abg, afg, rlf in self.selected_cam_buttons:
            w.config(bg=bg, fg=fg, activebackground=abg, activeforeground=afg, relief=rlf)
        self.selected_cam_buttons.clear()

    def _highlight_cam_button(self, name):
        self._clear_cam_button_highlight()
        w = self.buttons.get(name)
        if not w or w.cget("state") == tk.DISABLED:
            return
        self.selected_cam_buttons.append((w, w.cget("bg"), w.cget("fg"),
                                          w.cget("activebackground"),
                                          w.cget("activeforeground"), w.cget("relief")))
        w.config(bg="white", fg="black", activebackground="white", activeforeground="black")

    def set_cam_button_color(self, key, bg, fg):
        w = self.buttons.get(key)
        if not w or w.cget("state") == tk.DISABLED:
            return
        for i, (sw, *_) in enumerate(self.selected_cam_buttons):
            if sw is w:
                self.selected_cam_buttons[i] = (w, bg, fg, w.cget("activebackground"),
                                                w.cget("activeforeground"), w.cget("relief"))
                w.config(bg="white", fg="black", activebackground="white", activeforeground="black")
                return
        w.config(bg=bg, fg=fg)

    def _show_cam(self, name):
        if self.parent_app.selected_body_history is not None:
            self.parent_app.show_body_history_camera(name)
            return
        self._highlight_cam_button(name)
        try:
            with self.parent_app.logical_frames_lock:
                frame = self.parent_app.logical_frames.get(name)
                roi_view = self.parent_app.logical_roi_views.get(name)
            if frame is None:
                print(f"Image is unavailable: {name}")
                return
            frame = frame.copy()
            cv2.putText(frame, name, (100, 100), cv2.FONT_HERSHEY_COMPLEX,
                        1, (0, 0, 255), 1, cv2.LINE_AA)
            self.parent_app.widget_result_check.label_image_1.show_frame(
                frame, roi_views=[roi_view] if roi_view is not None else [])
            self.parent_app.current_cam_name = name
            self.parent_app.last_display_mode = "cam"
        except Exception:
            MAIN_LOG.error("_show_cam exception", exc_info=True)

    def show_ng_frames(self):
        self._clear_cam_button_highlight()
        try:
            with self.parent_app.ng_frames_lock:
                snap = self.parent_app.get_run_ng_frames()
            if not snap:
                self.parent_app.widget_result_check.label_image_1.show_text(
                    image="", text="Không có ảnh trong lần kiểm tra này",
                    font=("Arial", 30), fg="gray")
                self.parent_app.last_display_mode = "text"
                return
            g, roi_views = self.parent_app.build_ng_grid(snap)
            if g is not None:
                self.parent_app.widget_result_check.label_image_1.show_frame(g, roi_views=roi_views)
                self.parent_app.last_display_mode = "ng_grid"
        except Exception:
            MAIN_LOG.error("show_ng_frames exception", exc_info=True)


class ProcessWindow:
    """Đưa cửa sổ của một tiến trình khác (getD mở từ main) lên trước."""
    SW_RESTORE = 9

    @classmethod
    def bring_to_front(cls, pid):
        user32 = ctypes.windll.user32
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def visit(hwnd, _):
            owner = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0:
                found.append(hwnd)
            return True

        user32.EnumWindows(visit, 0)
        for hwnd in found:
            if user32.IsIconic(hwnd):  # chỉ khôi phục khi đang thu nhỏ, giữ nguyên cửa sổ đang phóng to
                user32.ShowWindow(hwnd, cls.SW_RESTORE)
            user32.SetForegroundWindow(hwnd)
        return bool(found)


# ================= MAIN APPLICATION =================
class MainApplication(tk.Tk):
    def __init__(self):
        startup_started_at = time.perf_counter()
        super().__init__()
        MAIN_LOG.info("Startup timing: Tk initialization %.3fs", time.perf_counter() - startup_started_at)
        self.recipe = None
        self.total_points = 0
        self.window_title = SystemConfig.WINDOW_TITLE
        if SystemConfig.CAMERA_SIMULATOR_DIR is not None:
            self.window_title += " - CAMERA GIẢ"
        self.title(self.window_title)
        self.geometry("1200x900")
        self.grid()
        self.state("zoomed")
        self.rowconfigure(0, minsize=100, weight=1)
        self.rowconfigure(1, minsize=500, weight=1)
        self.rowconfigure(2, minsize=100, weight=1)
        self.columnconfigure(0, minsize=800, weight=1)

        # Mode state
        self.PM = True
        self.is_loading_recipe = False
        self.recipe_loaded = False
        # Dấu vết file của recipe đang chạy; load_id tăng mỗi lần áp dụng recipe để bỏ kết quả quét cũ
        self.recipe_load_id = 0
        self.recipe_fingerprint = None
        self.recipe_watch_busy = False
        self.getd_process = None
        self._startup_pending = True
        self._startup_thread = None
        self._startup_stage = "Khởi tạo ứng dụng"

        # Camera state
        self.camera_running = True
        self.camera_popup_showing = False

        # UI state
        self.stop = False
        self.timer_active = False
        self.timer_started_at = 0.0
        self.timer_lock = threading.Lock()
        self.dem = 0
        self.pointcheck = 0
        self.current_cam_name = None

        # Cycle buffers
        self.ng_cams = []
        self.logical_frames = {}
        self.logical_roi_views = {}
        self.history_ng_frames = []
        # Per-unit inspection state
        self.cycle_units = {}
        self.cycle_source_frames = {}
        self.display_cycle_id = None
        self.shutdown_cycle_thread = None
        self.body_history_records = []
        self.visible_body_history_records = []
        self.selected_body_history = None
        self.body_history_frames = {}
        self.body_history_frame_indices = {}
        self.body_history_cam_name = None
        self._barcode_counter = 0
        self._barcode_date = datetime.now().date()

        # Display cache
        self.last_display_mode = None
        self._last_image_update_ts = 0.0

        # Locks
        self.counter_lock = threading.Lock()
        self.camera_state_lock = threading.Lock()
        self.camera_open_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.frame_condition = threading.Condition(self.frame_lock)
        self.ng_frames_lock = threading.RLock()
        self.logical_frames_lock = threading.RLock()
        self.cycle_state_lock = threading.RLock()
        self.stats_lock = threading.RLock()
        self.plc_lock = threading.RLock()
        self.plc_io_lock = threading.RLock()
        self.plc_init_lock = threading.Lock()
        self.queue_put_lock = threading.Lock()
        self.allow_put_lock = threading.Lock()
        self.futures_lock = threading.Lock()
        self.save_tasks_lock = threading.Lock()
        self.save_space_lock = threading.Lock()
        self.pending_save_tasks = 0

        # Queues
        self.queue_xl_anh = queue.Queue()
        self.ui_queue = queue.Queue()

        # PLC state
        self.plc = None
        self.plc_control_running = threading.Event()
        self.allow_put = False
        self.process_futures = []
        self.runtime_futures = []
        self.queue_put_count_step = 0
        self.queue_put_count_failed = 0

        self.plc_last_d1 = 0
        self.plc_cycle_active = False
        self.plc_cycle_aborted = False
        self.plc_steps_captured = set()
        self.plc_step_in_progress = set()
        self.plc_next_step_index = 0

        self.plc_last_d4 = None
        self.plc_d5_next_send_ts = None
        self.plc_d5_send_lock = threading.Lock()

        # Cycle snapshot
        self.cycle_recipe_name = None
        self.cycle_pm_mode = False
        self.cycle_steps_snapshot = {}
        self.cycle_step_delays = {}
        self.cycle_expected_points = set()
        self.cycle_completed_points = set()
        self.cycle_point_errors = {}
        self.cycle_point_results = {}
        self.cycle_segmentation = None
        self.cycle_seg_checks = {}
        self.cycle_seg_results = {}
        self.cycle_unit_configuration = None
        self.cycle_assessment = None
        self.cycle_render_frames = {}
        self.cycle_finish_lock = threading.RLock()
        self.cycle_idle_event = threading.Event()
        self.cycle_idle_event.set()
        self.cycle_id = None

        # Statistics UI
        self.statistics_window = None
        self.statistics_tree = None
        self.statistics_detail = None
        self.statistics_rows = {}
        self.statistics_barcode_var = tk.StringVar()
        self.statistics_recipe_var = tk.StringVar(value="Tất cả")
        self.statistics_date_from_var = tk.StringVar()
        self.statistics_date_to_var = tk.StringVar()
        self.statistics_shift_var = tk.StringVar(value="All")
        self.statistics_filter_status_var = tk.StringVar(value="All")
        self.statistics_status_var = tk.StringVar(value="Showing all data")
        self.statistics_total_var = tk.StringVar(value="Tổng: 0")
        self.statistics_ok_var = tk.StringVar(value="OK: 0")
        self.statistics_ng_var = tk.StringVar(value="NG: 0")
        self.set_current_shift_statistics_filter()

        # Cameras
        self.camera_ids = ()
        self.camera_indices = {cid: -1 for cid in self.camera_ids}
        self.camera_generation = 0
        self.latest_frames = {cid: None for cid in self.camera_ids}
        # Monotonic time when the camera read began; updated atomically with frame.
        self.latest_frame_read_started = {cid: 0.0 for cid in self.camera_ids}
        self.camera_reader_threads = {}
        self.capture_activity = {cid: 0.0 for cid in self.camera_ids}
        self.camera_last_error = {cid: "" for cid in self.camera_ids}
        self.camera_last_seen = set()  # camera thấy được ở lần quét gần nhất
        self.camera_simulator = None  # CameraSimulator khi CAMERA_SIMULATOR_DIR khác null
        self._camera_stop_event = threading.Event()  # đánh thức các luồng camera khi đóng app

        # Executors
        self.executor_capture = None
        self.executor = None
        self.executor_ai = None
        self.executor_barcode = None
        self.barcode_reader = None
        self.executor_save = None
        self.qty_ok, self.qty_ng, self.qty_all = 0, 0, 0
        step_started_at = time.perf_counter()
        self.create_menu_bar()
        self._build_widgets(pm_mode=self.PM)
        self._init_ui_handlers()
        MAIN_LOG.info("Startup timing: UI construction %.3fs", time.perf_counter() - step_started_at)

        self.after(20, self.ui_loop)
        self.widget_result_check.label_image_1.show_text("ĐANG KHỞI TẠO...")
        self._set_startup_menu_state(tk.DISABLED)
        self.after(100, self._start_initialization)
        self.after_idle(lambda: MAIN_LOG.info(
            "Startup timing: first UI idle %.3fs", time.perf_counter() - startup_started_at))

        MAIN_LOG.info("Startup timing: MainApplication total %.3fs", time.perf_counter() - startup_started_at)
        print("MainApplication initialized")

    # ================= STARTUP BACKGROUND =================
    def _set_startup_menu_state(self, state):
        menu = self.nametowidget(self.cget("menu"))
        for index in range(menu.index(tk.END) + 1):
            if menu.type(index) != "tearoff":
                menu.entryconfigure(index, state=state)

    def _start_initialization(self):
        if not self.camera_running:
            return
        self._startup_thread = threading.Thread(
            target=self._initialize, name="ApplicationStartup", daemon=True)
        self._startup_thread.start()

    def _startup_progress(self, stage):
        if not self.camera_running:
            raise RuntimeError("Application closed during initialization")
        self._startup_stage = stage
        MAIN_LOG.info("Startup: %s", stage)
        self.ui_queue.put({"type": "startup_progress", "text": stage})

    def _initialize(self):
        try:
            self._startup_progress(f"Đọc danh sách recipe: {SystemConfig.RECIPES_DIR}")
            self.recipe = RecipeManager()
            self._startup_progress("Kiểm tra cấu hình camera và giao diện")
            if type(SystemConfig.UNIT_SELECTOR_COLUMNS) is not int or SystemConfig.UNIT_SELECTOR_COLUMNS not in (2, 4):
                raise ValueError(
                    f"UNIT_SELECTOR_COLUMNS phải là 2 hoặc 4: {SystemConfig.UNIT_SELECTOR_COLUMNS!r}")
            self.camera_ids = tuple(sorted(int(c[3:]) for c in SystemConfig.CAMERA_LOCATION_REFS))
            for group, cameras in SystemConfig.CAMERAS_ROTATE_180.items():
                if group not in SystemConfig.PLC_PROGRAM_GROUPS:
                    MAIN_LOG.warning(
                        "Bỏ qua CAMERAS_ROTATE_180 GROUP=%r: không có trong PLC_PROGRAM_GROUPS",
                        group)
                    continue
                unknown = set(cameras).difference(SystemConfig.CAMERA_LOCATION_REFS)
                if unknown:
                    MAIN_LOG.warning(
                        "Bỏ qua camera không có trong CAMERA_LOCATION_REFS: GROUP=%r, cameras=%r",
                        group, sorted(unknown))
            self.camera_indices = {cid: -1 for cid in self.camera_ids}
            self.latest_frames = {cid: None for cid in self.camera_ids}
            self.latest_frame_read_started = {cid: 0.0 for cid in self.camera_ids}
            self.capture_activity = {cid: 0.0 for cid in self.camera_ids}
            self.camera_last_error = {cid: "" for cid in self.camera_ids}
            self._startup_progress("Khởi tạo đọc barcode")
            self.barcode_reader = BarcodeReader(SystemConfig.BARCODE_FORMAT)
            self._startup_progress("Khởi tạo các luồng xử lý")
            self.executor_capture = ThreadPoolExecutor(max_workers=SystemConfig.EXECUTOR_CAPTURE_WORKERS)
            self.executor = ThreadPoolExecutor(max_workers=SystemConfig.EXECUTOR_WORKERS)
            self.executor_ai = ThreadPoolExecutor(max_workers=SystemConfig.AI_MAX_CONCURRENT_WORKERS)
            self.executor_barcode = ThreadPoolExecutor(max_workers=SystemConfig.BARCODE_WORKERS)
            self.executor_save = ThreadPoolExecutor(max_workers=SystemConfig.EXECUTOR_WORKERS)
            self._startup_progress(f"Khởi tạo database: {SystemConfig.SAVE_ROOT_DIR}")
            init_statistics_database(Path(SystemConfig.SAVE_ROOT_DIR) / "save_file_ng")
            self._startup_progress(f"Đọc bộ đếm barcode: {SystemConfig.BARCODE_COUNTER_FILE}")
            self._load_barcode_counter()
            self._startup_progress(f"Đọc dữ liệu sản lượng: {SystemConfig.TOTAL_PRODUCTION_FILE}")
            self.make_file()
            self._startup_progress("Xác định địa chỉ IP máy")
            ip_addr = self.get_local_ip()
            if ip_addr:
                self.ui_queue.put({"type": "startup_ip", "ip": ip_addr})
            if SystemConfig.CAMERA_SIMULATOR_DIR is not None:
                self._startup_progress(f"Camera giả: {SystemConfig.CAMERA_SIMULATOR_DIR}")
                self.camera_simulator = CameraSimulator(SystemConfig.CAMERA_SIMULATOR_DIR)
                MAIN_LOG.warning("CAMERA SIMULATOR: images from %s (%d cycle folders), USB cameras are not used",
                                 self.camera_simulator.root, len(self.camera_simulator.cycles))
            self._startup_progress("Xác định camera theo cấu hình USB")
            # Camera enumeration uses COM initialized on the UI thread.
            self._rescan_cameras_blocking()
            self._startup_progress("Mở camera và chờ hình ảnh")
            self._start_camera_readers()
            self._wait_for_startup_cameras()
            self._startup_progress(
                f"Kết nối PLC: {SystemConfig.plc_connection_text()}")
            self.start_check()
            self._startup_progress("Khởi tạo hoàn tất")
            self.ui_queue.put({"type": "startup_ready"})
        except Exception as exc:
            MAIN_LOG.exception("Initialization failed at %s", self._startup_stage)
            if self.camera_running:
                self.ui_queue.put({"type": "startup_error", "stage": self._startup_stage,
                                   "error": f"{type(exc).__name__}: {exc}"})

    def _wait_for_startup_cameras(self):
        timeout = SystemConfig.CAMERA_STARTUP_TIMEOUT_PER_CAMERA_SECONDS
        deadline = time.monotonic() + timeout
        with self.frame_condition:
            while self.camera_running:
                missing = [cid for cid in self.camera_ids if self.latest_frames[cid] is None]
                if not missing:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0 or any(self.camera_last_error[cid] for cid in missing):
                    reasons = {cid: self.camera_last_error[cid] or "Không nhận được hình trong thời gian chờ"
                               for cid in missing}
                    raise RuntimeError(f"Camera startup failed: timeout={timeout}s, cameras={reasons!r}")
                self.frame_condition.wait(timeout=remaining)
        raise RuntimeError("Application closed while waiting for camera startup")

    def _h_startup_progress(self, d):
        if self.camera_running:
            self.widget_result_check.label_image_1.show_text(d["text"])

    def _h_startup_ip(self, d):
        if not self.camera_running:
            return
        self.window_title = f"{self.window_title} - IP: {d['ip']}"
        self.title(self.window_title)

    def _h_startup_ready(self, d):
        if not self.camera_running:
            return
        self._startup_pending = False
        self._set_startup_menu_state(tk.NORMAL)
        self._restore_normal_display()
        threading.Thread(target=self._cleanup_old_files, name="OldFileCleanup", daemon=True).start()
        self.after(self.RECIPE_WATCH_MS, self._schedule_recipe_watch)
        self.show_model_selector()

    def _h_startup_error(self, d):
        if not self.camera_running:
            return
        self.widget_result_check.label_image_1.show_text("LỖI KHỞI TẠO", fg="red")
        try:
            messagebox.showerror(
                "Lỗi khởi tạo",
                f"Bước: {d['stage']}\n\n{d['error']}\n\nĐóng thông báo để kết thúc ứng dụng.",
                parent=self)
        finally:
            self.withdraw()
            self.on_closing()

    def _start_camera_readers(self):
        """Khởi động toàn bộ camera đã cấu hình, không phụ thuộc recipe."""
        started_at = time.perf_counter()
        for cid in self.camera_ids:
            self._start_camera_reader(cid)
        MAIN_LOG.info("Startup timing: camera reader threads %.3fs", time.perf_counter() - started_at)

    def _start_camera_reader(self, cam_id):
        """Mở một camera đã dừng; giữ nguyên reader nếu camera đang chạy."""
        with self.camera_state_lock:
            reader = self.camera_reader_threads.get(cam_id)
        if (reader is not None and reader.is_alive()
                and self.camera_last_error.get(cam_id)):
            reader.join(timeout=SystemConfig.CAMERA_STARTUP_TIMEOUT_PER_CAMERA_SECONDS)
        with self.camera_state_lock:
            if not self.camera_running:
                raise RuntimeError(f"Cannot open CAM{cam_id}: application is closing")
            reader = self.camera_reader_threads.get(cam_id)
            if reader is not None and reader.is_alive():
                return reader
            with self.frame_condition:
                self.latest_frames[cam_id] = None
                self.latest_frame_read_started[cam_id] = 0.0
                self.camera_last_error[cam_id] = ""
            target = self.camera_reader if self.camera_simulator is None else self.simulated_camera_reader
            reader = threading.Thread(target=target, args=(cam_id,),
                                      daemon=True, name=f"CamReader_{cam_id}")
            self.camera_reader_threads[cam_id] = reader
            reader.start()
            return reader

    def _ensure_cameras_ready(self, cam_ids):
        """Tránh nạp recipe và chụp step cùng mở lại một camera."""
        with self.camera_open_lock:
            self._open_required_cameras(cam_ids)

    def _open_required_cameras(self, cam_ids):
        """Chỉ mở lại camera cần dùng đang thiếu ảnh; lỗi thì báo popup và raise."""
        needed = set(cam_ids)
        if not needed:
            return
        failed = set(needed)
        try:
            unknown = needed.difference(self.camera_ids)
            if unknown:
                failed = unknown
                raise ValueError(f"Cameras {sorted(unknown)} are not configured in CAMERA_LOCATION_REFS")
            with self.camera_state_lock:
                readers = {cid: self.camera_reader_threads.get(cid) for cid in needed}
                stopped = {cid for cid, reader in readers.items()
                           if reader is None or not reader.is_alive()}
            with self.frame_lock:
                failed = stopped | {cid for cid in needed if self.latest_frames[cid] is None}
            if not failed:
                return

            if stopped:
                self._rescan_cameras_blocking()
                for cid in sorted(stopped):
                    readers[cid] = self._start_camera_reader(cid)
            readers = {cid: readers[cid] for cid in failed}
            timeout = SystemConfig.CAMERA_STARTUP_TIMEOUT_PER_CAMERA_SECONDS
            deadline = time.monotonic() + timeout
            with self.frame_condition:
                while self.camera_running:
                    failed = {cid for cid, reader in readers.items()
                              if not reader.is_alive() or self.latest_frames[cid] is None}
                    if not failed:
                        return
                    pending = {cid for cid in failed
                               if readers[cid].is_alive() and not self.camera_last_error[cid]}
                    if not pending:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self.frame_condition.wait(timeout=remaining)
            raise RuntimeError(f"Cameras {sorted(failed)} are not ready; open timeout={timeout}s")
        except Exception as exc:
            reasons = {cid: self.camera_last_error.get(cid) or str(exc) for cid in failed}
            MAIN_LOG.error("Unable to open required cameras %s: %s; reasons=%s",
                           sorted(needed), exc, reasons, exc_info=True)
            if self.camera_running:
                self.ui_queue.put({"type": "camera_startup_error", "cam_ids": sorted(failed),
                                   "reasons": reasons})
            raise RuntimeError(f"Required cameras unavailable: {reasons}") from exc

    def _cleanup_old_files(self):
        started_at = time.perf_counter()
        MAIN_LOG.info("Startup timing: old file cleanup started")
        try:
            self.xoafile_tatca()
        except Exception:
            print("ERROR: xoafile_tatca failed:")
            MAIN_LOG.error("xoafile_tatca exception", exc_info=True)
        finally:
            MAIN_LOG.info("Startup timing: old file cleanup finished in %.3fs", time.perf_counter() - started_at)

    # ================= CAMERA STATUS TEXT HELPERS =================
    def _set_camera_status_text(self, text, color="blue"):
        def _do():
            try:
                if hasattr(self, "widget_result_check"):
                    self.widget_result_check.label_image_1.show_text(
                        text=text, font=("Arial", 30), fg=color)
                    self.last_display_mode = "text"
            except Exception:
                pass

        try:
            self.after(0, _do)
        except Exception:
            pass

    def _restore_normal_display(self):
        try:
            if not hasattr(self, "widget_result_check"):
                return
            if self.selected_body_history is not None:
                return
            if self.is_loading_recipe:
                return
            if getattr(self, "plc_cycle_active", False):
                return
            if self.PM:
                txt = "PM MODE\nHÃY CHO MÁY PM VÀO!!"
            else:
                txt = "RUN MODE\nSẴN SÀNG CHẠY."
            self.widget_result_check.label_image_1.show_text(
                text=txt, font=("Arial", 30), fg="blue")
            self.last_display_mode = "text"
        except Exception:
            pass

    def _lazy_init_cameras_for_recipe(self):
        needed = self.recipe.get_needed_cam_ids()
        with self.camera_state_lock:
            self.camera_generation += 1
            generation = self.camera_generation
        if not needed:
            print("WARN: Recipe has no cameras")
            self._set_camera_status_text(
                "UNIT KHÔNG DÙNG CAMERA", color="orange")
            self.after(1500, self._restore_normal_display)
            return

        total = len(needed)
        print(f"Recipe requires {total} cameras: {sorted(needed)}")
        self._set_camera_status_text(f"⏳ ĐANG MỞ CAMERA... ({total} camera)", color="orange")
        try:
            self._ensure_cameras_ready(needed)
        except RuntimeError:
            # _ensure_cameras_ready đã gửi lỗi tới message box trên luồng UI.
            self.after(0, self._restore_normal_display)
            return
        else:
            status_text = f"✅ ĐÃ MỞ CAMERA\n({total}/{total} camera)"
            status_color = "green"
        if not self.camera_running:
            return
        with self.camera_state_lock:
            if generation != self.camera_generation:
                return
        self._set_camera_status_text(status_text, color=status_color)
        self.after(1500, self._restore_normal_display)

    def open_recipe_cameras(self):
        if not self.recipe_loaded or self.is_loading_recipe:
            return
        threading.Thread(target=self._lazy_init_cameras_for_recipe,
                         name="LazyCamInit", daemon=True).start()

    # ================= HELPERS =================
    @staticmethod
    def _sanitize_pairs(pairs):
        if not isinstance(pairs, (list, tuple)):
            return []
        return [(p[0], p[1]) for p in pairs
                if isinstance(p, (list, tuple)) and len(p) >= 2]

    @staticmethod
    def _safe_filename_part(s, maxlen=60):
        return re.sub(r'[\\/:*?"<>|\s]+', '_', str(s))[:maxlen]

    def _submit_save(self, fn, *args):
        with self.save_tasks_lock:
            if self.pending_save_tasks >= SystemConfig.MAX_PENDING_SAVE_TASKS:
                raise RuntimeError(f"Save queue is full: function={fn.__name__}, pending={self.pending_save_tasks}")
            self.pending_save_tasks += 1

        def _w():
            try:
                return fn(*args)
            finally:
                with self.save_tasks_lock:
                    self.pending_save_tasks = max(0, self.pending_save_tasks - 1)

        try:
            return self.executor_save.submit(_w)
        except RuntimeError as exc:
            with self.save_tasks_lock:
                self.pending_save_tasks = max(0, self.pending_save_tasks - 1)
            raise RuntimeError(f"Không thể gửi tác vụ lưu ảnh: function={fn.__name__}, error={exc}") from exc

    def _point_key(self, std_key, point_id):
        return f"{std_key}_D{point_id}"

    def track_runtime_future(self, future):
        with self.futures_lock:
            self.runtime_futures = [item for item in self.runtime_futures if not item.done()]
            self.runtime_futures.append(future)
        return future

    def _build_expected_points(self, steps_snapshot):
        expected = set()
        for step, pairs in (steps_snapshot or {}).items():
            for cam_name, vitri in self._sanitize_pairs(pairs):
                sk = CameraKey.point_group_key(cam_name, vitri)
                for pt in self.recipe.points_cfg.get(sk, []):
                    expected.add(self._point_key(sk, pt.get("POINT", "?")))
        return expected

    def _register_point_result(self, pk, result, cycle_id=None):
        with self.cycle_state_lock:
            if cycle_id is not None and (cycle_id != self.cycle_id or self.plc_cycle_aborted):
                return False
            self.cycle_point_results[pk] = result
            self.cycle_completed_points.add(pk)
            if result and len(result) >= 8 and result[6] == "error":
                self.cycle_point_errors[pk] = result[7] or result[2]
            return True

    @staticmethod
    def _is_point_ok(point, name, probability, model_type):
        if model_type == "error":
            return False
        if model_type == "cls":
            return "OK" in name.upper() and probability >= point.get("THRESHOLD", 0.85)
        return "OK" in name.upper()

    def _evaluate_cycle_points(self):
        with self.cycle_state_lock:
            results = dict(self.cycle_point_results)
            errs = dict(self.cycle_point_errors)
            seg_checks = dict(self.cycle_seg_checks)
            seg_results = dict(self.cycle_seg_results)
        assessment = CycleUnitEvaluator(self.cycle_unit_configuration).evaluate(
            results, self._is_point_ok, errs, seg_checks, seg_results)
        with self.cycle_state_lock:
            self.cycle_assessment = assessment
        return assessment

    def _is_system_busy(self):
        if self._startup_pending:
            return True, "Đang khởi tạo ứng dụng"
        if self.is_loading_recipe:
            return True, "Đang nạp Recipe"
        if self.plc_cycle_active:
            return True, "Đang trong chu trình PLC"
        with self.futures_lock:
            self.process_futures = [future for future in self.process_futures if not future.done()]
            self.runtime_futures = [future for future in self.runtime_futures if not future.done()]
            if self.process_futures or self.runtime_futures:
                return True, "Đang xử lý ảnh chu trình trước"
            if not self.queue_xl_anh.empty():
                return True, "Còn ảnh trong queue"
        return False, ""

    # ================= SHIFT / CLEANUP =================
    @staticmethod
    def _get_shift_and_date():
        """Ca và ngày sản xuất theo ShiftSchedule (SHIFT_SCHEDULE), giống DB thống kê."""
        now = datetime.now()
        shift_info = ShiftSchedule.get_shift_info(now)
        return shift_info["shift"], shift_info["date"], now

    def _get_dynamic_save_path(self, cat, cam, vitri, point=None):
        shift, sd, now = self._get_shift_and_date()
        mn = getattr(self.recipe, 'current_model_display', None) or 'DEFAULT_MODEL'
        parts = [SystemConfig.SAVE_ROOT_DIR, cat, mn, sd, shift, f"cam{cam}", f"vitri{vitri}"]
        if point is not None:
            parts.append(f"D{point}")
        fp = os.path.join(*parts)
        os.makedirs(fp, exist_ok=True)
        return fp, now

    def make_file(self):
        with self.stats_lock:
            data = self._read_production_data()
            self._write_production_data(data)

    def _read_production_data(self):
        shift, sd, _ = self._get_shift_and_date()
        path = SystemConfig.TOTAL_PRODUCTION_FILE
        empty_data = {"date": sd, "shift": shift, "recipes": {}}
        try:
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                return empty_data
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise RuntimeError(f"Unable to read production file '{path}': {e}") from e
        if (not isinstance(data, dict) or not isinstance(data.get("date"), str)
                or not isinstance(data.get("shift"), str)
                or not isinstance(data.get("recipes"), dict)):
            raise ValueError(f"Production file '{path}' has an invalid date/shift/recipes structure")
        for recipe_name, counts in data["recipes"].items():
            if (not isinstance(recipe_name, str) or not isinstance(counts, dict)
                    or any(type(counts.get(key)) is not int or counts[key] < 0
                           for key in ("ok", "ng", "all"))
                    or counts["all"] != counts["ok"] + counts["ng"]):
                raise ValueError(f"Production file '{path}' has an invalid counter for recipe '{recipe_name}'")
        if data["date"] != sd or data["shift"] != shift:
            return empty_data
        return data

    def _write_production_data(self, data):
        path = SystemConfig.TOTAL_PRODUCTION_FILE
        tmp = path + ".tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except OSError as e:
            raise RuntimeError(f"Unable to write production file '{path}': {e}") from e

    def _body_history_directory(self, recipe_name, production_date, shift):
        return os.path.join(SystemConfig.SAVE_ROOT_DIR, "save_file_ng",
                            recipe_name, production_date, shift)

    def load_body_history(self):
        recipe_name = self.recipe.current_model_display
        self.body_history_records = []
        if not recipe_name:
            self.refresh_body_history_display()
            return
        shift_info = ShiftSchedule.get_shift_info()
        self.body_history_records = query_body_history(
            recipe_name, shift_info["date"], shift_info["shift"])
        self.refresh_body_history_display()

    def refresh_body_history_display(self):
        history_listbox = self.widget_result_check.history_listbox
        history_listbox.delete(0, tk.END)
        self.visible_body_history_records = []
        for record in self.body_history_records:
            if SystemConfig.BODY_HISTORY_NG_ONLY and record["result"] != "NG":
                continue
            self.visible_body_history_records.append(record)
            history_listbox.insert(tk.END,
                                   f"{record['time']} | {record['barcode']} | "
                                   f"CHECK {record['check_no']} | {record['result']}")
            history_listbox.itemconfig(tk.END, fg="green" if record["result"] == "OK" else "red")
        if self.selected_body_history is not None:
            for index, record in enumerate(self.visible_body_history_records):
                if record["id"] == self.selected_body_history["id"]:
                    history_listbox.selection_set(index)
                    break
            else:
                self.clear_body_history_selection()
                self.widget_result_check.label_image_1.show_text("Chọn Body No để xem ảnh lịch sử")

    def save_body_history_image(self, barcode, recipe_name, ng_grid):
        if ng_grid is None:
            raise ValueError(f"Thiếu ảnh NG để lưu lịch sử: barcode={barcode!r}, recipe={recipe_name!r}")
        shift, production_date, now = self._get_shift_and_date()
        history_dir = self._body_history_directory(recipe_name, production_date, shift)
        image_dir = os.path.join(history_dir, "history_images")
        os.makedirs(image_dir, exist_ok=True)
        image_name = f"{self._safe_filename_part(barcode, 120)}_{now:%H%M%S_%f}.jpg"
        full_image_path = os.path.abspath(os.path.join(image_dir, image_name))
        self._write_image(full_image_path, ng_grid, f"ảnh NG history, barcode={barcode!r}")
        return full_image_path

    def show_selected_body_history(self, event=None):
        selected = self.widget_result_check.history_listbox.curselection()
        if not selected:
            return
        record = self.visible_body_history_records[selected[0]]
        if self.selected_body_history is not None and self.selected_body_history["id"] == record["id"]:
            self.widget_button._clear_cam_button_highlight()
            self.show_body_history_grid()
            return
        frames = InspectionFrameStore.query(record["id"])
        self.selected_body_history = record
        self.body_history_frames = {}
        self.body_history_frame_indices = {}
        self.body_history_cam_name = None
        for frame in frames:
            key = CameraKey.point_group_key(frame["camera"], frame["vitri"])
            self.body_history_frames.setdefault(key, []).append(frame)
        self.rebuild_button_grid()
        self.show_body_history_grid()

    def read_body_history_image(self, image_path):
        record = self.selected_body_history
        frame = cv2.imread(image_path) if image_path else None
        if frame is None:
            error_text = (f"Không đọc được ảnh lịch sử: path={image_path!r}, "
                          f"barcode={record['barcode']!r}, check_no={record['check_no']}")
            self.widget_result_check.label_image_1.show_text("Không đọc được ảnh lịch sử", fg="red")
            messagebox.showerror("Lỗi ảnh lịch sử", error_text, parent=self)
            raise FileNotFoundError(error_text)
        return frame

    def show_body_history_grid(self):
        record = self.selected_body_history
        if record["result"] == "OK":
            self.widget_result_check.label_image_1.show_text(
                f"BODY NO {record['barcode']} OK\nKhông có ảnh NG", fg="green")
            return
        frame = self.read_body_history_image(record["image_path"])
        self.widget_result_check.label_image_1.show_frame(frame)
        self.last_display_mode = "history_grid"

    def show_body_history_camera(self, name):
        record = self.selected_body_history
        frames = self.body_history_frames.get(name, [])
        if not frames:
            self.widget_result_check.label_image_1.show_text(
                f"Body No {record['barcode']}\n{name}: Không có ảnh NG")
            return
        index = (self.body_history_frame_indices.get(name, -1) + 1) % len(frames)
        frame = self.read_body_history_image(frames[index]["image_path"])
        self._label_cell(frame,
                         f"{record['barcode']} | CHECK {record['check_no']} | {name} | {index + 1}/{len(frames)}")
        self.body_history_frame_indices[name] = index
        self.body_history_cam_name = name
        self.widget_button._highlight_cam_button(name)
        self.widget_result_check.label_image_1.show_frame(frame)
        self.last_display_mode = "history_cam"

    def clear_body_history_selection(self):
        if self.selected_body_history is None:
            return
        self.selected_body_history = None
        self.body_history_frames = {}
        self.body_history_frame_indices = {}
        self.body_history_cam_name = None
        self.widget_result_check.history_listbox.selection_clear(0, tk.END)
        self.rebuild_button_grid()
        with self.cycle_state_lock:
            ng_cams = tuple(self.ng_cams)
        for key in ng_cams:
            self.widget_button.set_cam_button_color(key, "violet", "red")

    def back_to_latest_cycle(self):
        """Thoát xem lịch sử Body No, hiện lại ảnh NG của cycle mới nhất."""
        self.clear_body_history_selection()
        self.widget_button.show_ng_frames()

    def read_production_counts(self, recipe_name):
        """Số lượng OK/NG/tổng đã lưu của recipe; chỉ đọc, gán vào qty_* khi recipe mới được áp dụng."""
        if not recipe_name:
            raise ValueError("Select a recipe before reading production data")
        with self.stats_lock:
            counts = self._read_production_data()["recipes"].get(recipe_name)
        return dict(counts) if counts is not None else {"ok": 0, "ng": 0, "all": 0}

    def ghifile(self, recipe_name, delta_ok, delta_ng):
        if not recipe_name:
            raise ValueError("Select a recipe before writing production data")
        if any(type(value) is not int or value < 0 for value in (delta_ok, delta_ng)):
            raise ValueError(f"Invalid production quantities: ok={delta_ok!r}, ng={delta_ng!r}")
        with self.stats_lock:
            data = self._read_production_data()
            counts = data["recipes"].get(recipe_name, {"ok": 0, "ng": 0, "all": 0}).copy()
            counts["ok"] += delta_ok
            counts["ng"] += delta_ng
            counts["all"] += delta_ok + delta_ng
            data["recipes"][recipe_name] = counts
            self._write_production_data(data)
            return counts

    def kiemtra_xoafile(self, cat):
        cp = os.path.join(SystemConfig.SAVE_ROOT_DIR, cat)
        os.makedirs(cp, exist_ok=True)
        retention_days = (SystemConfig.SAVE_CROP_ALL_RETENTION_DAYS if cat == "save_crop_all"
                          else SystemConfig.SAVE_RETENTION_DAYS)
        now = datetime.now()
        for model in os.listdir(cp):
            mp = os.path.join(cp, model)
            if not os.path.isdir(mp):
                continue
            for df in os.listdir(mp):
                dp = os.path.join(mp, df)
                if not os.path.isdir(dp):
                    continue
                try:
                    try:
                        ft = datetime.strptime(df, "%Y-%m-%d")
                    except ValueError:
                        ft = datetime.fromtimestamp(os.path.getmtime(dp))
                    if now - ft > timedelta(days=retention_days):
                        shutil.rmtree(dp)
                        print(f"Deleted: {dp}")
                except Exception:
                    pass

    def xoafile_tatca(self):
        for cat in SystemConfig.SAVE_CATEGORIES:
            self.kiemtra_xoafile(cat)

    def xoa_ngay_cu_nhat(self, limit, keep_dir):
        """Xoá các thư mục ngày cũ nhất trong SAVE_CATEGORIES để giải phóng dung lượng.

        keep_dir là thư mục chứa ảnh đang ghi; chỉ xoá những ngày cũ hơn ngày đang ghi
        nên không mất dữ liệu của ca hiện tại.
        """
        keep_day = None
        for parent in Path(keep_dir).parents:
            try:
                keep_day = datetime.strptime(parent.name, "%Y-%m-%d")
            except ValueError:
                continue
            break
        candidates = []
        for cat in SystemConfig.SAVE_CATEGORIES:
            cat_dir = Path(SystemConfig.SAVE_ROOT_DIR) / cat
            if not cat_dir.is_dir():
                continue
            for model_dir in cat_dir.iterdir():
                if not model_dir.is_dir():
                    continue
                for day_dir in model_dir.iterdir():
                    if not day_dir.is_dir():
                        continue
                    try:
                        day = datetime.strptime(day_dir.name, "%Y-%m-%d")
                    except ValueError:
                        day = datetime.fromtimestamp(day_dir.stat().st_mtime)
                    if keep_day is not None and day >= keep_day:
                        continue
                    candidates.append((day, day_dir))
        removed = 0
        for _, day_dir in sorted(candidates, key=lambda item: item[0])[:limit]:
            try:
                shutil.rmtree(day_dir)
            except OSError as exc:
                MAIN_LOG.warning("Không xoá được thư mục ngày cũ: path=%s, error=%s", day_dir, exc)
                continue
            removed += 1
            MAIN_LOG.warning("Đã xoá thư mục ngày cũ để giải phóng dung lượng: path=%s", day_dir)
        return removed

    # ================= CAMERA =================
    def resolve(self, keep_valid_on_miss=False):
        if self.camera_simulator is not None:
            # Camera giả: không dò camera USB
            with self.camera_state_lock:
                self.camera_last_seen = set(self.camera_ids)
            return {}
        cams = enumerate_cameras()
        l2i = {}
        for c in cams:
            loc = (c["location_id"] or "").strip().upper()
            if loc and loc != "N/A":
                l2i[loc] = c["index"]
        found = {}
        for name, ref in SystemConfig.CAMERA_LOCATION_REFS.items():
            key = (ref or "").strip().upper()
            found[int(name[3:])] = l2i.get(key, -1)
        taken = {idx for idx in found.values() if idx >= 0}
        res = {}
        with self.camera_state_lock:
            for cid, idx in found.items():
                old = self.camera_indices[cid]
                if idx < 0 and keep_valid_on_miss and old >= 0 and old not in taken:
                    idx = old
                res[f"cam{cid}"] = idx
                if old != idx:
                    self.camera_indices[cid] = idx
                    with self.frame_lock:
                        self.latest_frames[cid] = None
                        self.latest_frame_read_started[cid] = 0.0
                    print(f"Resolved camera cam{cid}: {old} -> {idx}")
            self.camera_last_seen = {cid for cid, i in found.items() if i >= 0}
        return res

    def _rescan_cameras_blocking(self, timeout=10.0):
        if threading.current_thread() is threading.main_thread():
            self.resolve()
            return True
        ev = threading.Event()
        request = {"type": "camera_rescan", "reason": "open required cameras", "event": ev}
        self.ui_queue.put(request)
        deadline = time.monotonic() + timeout
        while not ev.wait(0.1):
            if not self.camera_running:
                raise RuntimeError("Application closed while waiting for camera enumeration")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Camera rescan did not finish on the UI thread within {timeout}s")
        if request.get("error"):
            raise RuntimeError(f"Camera rescan failed: {request['error']}")
        return True

    def _h_camera_rescan(self, d):
        try:
            if not self.camera_running:
                raise RuntimeError("Cannot enumerate cameras: application is closing")
            reason = d.get("reason")
            if reason:
                print(f"Re-scanning cameras ({reason})")
            self.resolve()
        except Exception as exc:
            d["error"] = str(exc)
            MAIN_LOG.error("Camera rescan failed", exc_info=True)
        finally:
            ev = d.get("event")
            if ev is not None:
                ev.set()

    def _menu_show_resolve(self):
        if self.camera_simulator is not None:
            messagebox.showinfo("Kết nối camera",
                                f"Đang dùng camera giả, không dùng camera USB.\n\n"
                                f"Thư mục: {self.camera_simulator.root}\n"
                                f"Chu trình hiện tại: {self.camera_simulator.current_cycle() or '(chưa chạy)'}"
                                f" / {len(self.camera_simulator.cycles)} thư mục")
            return
        res = self.resolve(keep_valid_on_miss=True)
        with self.camera_state_lock:
            seen = set(self.camera_last_seen)
        with self.frame_lock:
            live = {cid for cid, f in self.latest_frames.items() if f is not None}
        lines = ["Kết nối camera hiện tại:\n"]
        for k, v in sorted(res.items(), key=lambda kv: int(kv[0][3:])):
            cid = int(k[3:])
            if cid in seen:
                st, idx_txt = "✅", f"chỉ số {v}"
            elif v >= 0:
                st, idx_txt = "⚠️", f"chỉ số {v} (không thấy khi quét, giữ chỉ số cũ)"
            else:
                st, idx_txt = "❌", "không tìm thấy"
            extra = " | đang bật, " + ("có hình" if cid in live else "CHƯA có hình")
            lines.append(f"{st} {k}: {idx_txt}{extra}")
        messagebox.showinfo("Kết nối camera", "\n".join(lines))

    def close_allcam(self):
        with self.camera_state_lock:
            self.camera_generation += 1
        with self.frame_lock:
            for cid in self.camera_ids:
                self.latest_frames[cid] = None
                self.latest_frame_read_started[cid] = 0.0
        print("Camera closure requested")

    def init_camera(self, idx):
        if idx is None or idx < 0:
            return None
        cap = None
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                return None
            if SystemConfig.CAMERA_FOURCC:
                cap.set(cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*SystemConfig.CAMERA_FOURCC))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, SystemConfig.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SystemConfig.CAMERA_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, SystemConfig.CAMERA_BUFFER_SIZE)
            try:
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if (aw, ah) != (SystemConfig.CAMERA_WIDTH, SystemConfig.CAMERA_HEIGHT):
                    print(f"WARN: Camera index={idx} resolution {aw}x{ah} "
                          f"(requested {SystemConfig.CAMERA_WIDTH}x{SystemConfig.CAMERA_HEIGHT})")
            except Exception:
                pass
            return cap
        except Exception:
            if cap is not None:
                cap.release()
            raise

    def _release_camera(self, cam_id, cap):
        if cap is not None:
            try:
                cap.release()
            except Exception:
                MAIN_LOG.error(f"Failed to release CAM{cam_id}", exc_info=True)
        with self.frame_condition:
            self.latest_frames[cam_id] = None
            self.latest_frame_read_started[cam_id] = 0.0
            self.frame_condition.notify_all()

    def _camera_wait(self, seconds):
        self._camera_stop_event.wait(seconds)

    def camera_reader(self, cam_id):
        """Mở camera một lần và đọc ảnh; gặp lỗi thì dừng, không tự phục hồi."""
        cap = None
        with self.camera_state_lock:
            cam_idx = self.camera_indices[cam_id]
        try:
            if not self.camera_running:
                return
            if cam_idx < 0:
                raise RuntimeError("Không tìm thấy thiết bị (kiểm tra cáp / cổng USB)")
            cap = self.init_camera(cam_idx)
            if cap is None:
                raise RuntimeError("Không mở được camera (đang bị chiếm hoặc lỗi USB)")
            print(f"CAM{cam_id} opened (index={cam_idx})")
            while self.camera_running:
                rotate_180 = f"cam{cam_id}" in SystemConfig.CAMERAS_ROTATE_180.get(
                    self.recipe.current_plc_program, [])
                frame_read_started = time.monotonic()
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    raise RuntimeError(
                        f"Không nhận được hình từ camera: ret={ret}, "
                        f"frame_shape={None if frame is None else frame.shape}")
                if rotate_180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                with self.frame_condition:
                    if not self.camera_running:
                        break
                    self.latest_frames[cam_id] = frame
                    self.latest_frame_read_started[cam_id] = frame_read_started
                    self.camera_last_error[cam_id] = ""
                    self.frame_condition.notify_all()
                active_until = self.capture_activity.get(cam_id, 0.0)
                interval = (SystemConfig.CAMERA_ACTIVE_INTERVAL if time.time() < active_until
                            else SystemConfig.CAMERA_IDLE_INTERVAL)
                self._camera_wait(interval)
        except Exception as exc:
            self.camera_last_error[cam_id] = str(exc)
            MAIN_LOG.error("CAM%s reader stopped (index=%s): %s", cam_id, cam_idx, exc,
                           exc_info=True)
        finally:
            self._release_camera(cam_id, cap)

    def simulated_camera_reader(self, cam_id):
        """Camera giả: đưa ảnh của step hiện tại từ CameraSimulator vào latest_frames như camera thật."""
        try:
            print(f"CAM{cam_id} simulated from {self.camera_simulator.root}")
            while self.camera_running:
                frame_read_started = time.monotonic()
                try:
                    frame = self.camera_simulator.read(cam_id)
                except (OSError, ValueError) as exc:
                    # Không có ảnh mới: step chờ hết thời gian chụp rồi báo lỗi kèm camera_error này
                    if self.camera_last_error.get(cam_id) != str(exc):
                        MAIN_LOG.error("CAM%s simulator: %s", cam_id, exc)
                    self.camera_last_error[cam_id] = str(exc)
                    frame = None
                if frame is not None:
                    with self.frame_condition:
                        if not self.camera_running:
                            break
                        self.latest_frames[cam_id] = frame
                        self.latest_frame_read_started[cam_id] = frame_read_started
                        self.camera_last_error[cam_id] = ""
                        self.frame_condition.notify_all()
                active_until = self.capture_activity.get(cam_id, 0.0)
                interval = (SystemConfig.CAMERA_ACTIVE_INTERVAL if time.time() < active_until
                            else SystemConfig.CAMERA_IDLE_INTERVAL)
                self._camera_wait(interval)
        except Exception as exc:
            self.camera_last_error[cam_id] = str(exc)
            MAIN_LOG.error("CAM%s simulator reader stopped: %s", cam_id, exc, exc_info=True)
        finally:
            self._release_camera(cam_id, None)

    # ================= BARCODE =================
    def _load_barcode_counter(self):
        path = SystemConfig.BARCODE_COUNTER_FILE
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if (not isinstance(data, dict) or not isinstance(data.get("date"), str)
                    or type(data.get("counter")) is not int or data["counter"] < 0):
                raise ValueError(f"Invalid date/counter structure: {data!r}")
            today = datetime.now().date()
            self._barcode_counter = data["counter"] if data["date"] == today.isoformat() else 0
            self._barcode_date = today
            print(f"Barcode counter: {self._barcode_counter}")
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Unable to load barcode counter: path={path}, error={exc}") from exc

    def _save_barcode_counter(self):
        try:
            data = {"date": self._barcode_date.isoformat(),
                    "counter": self._barcode_counter,
                    "saved_at": datetime.now().isoformat()}
            tmp = SystemConfig.BARCODE_COUNTER_FILE + ".tmp"
            os.makedirs(os.path.dirname(SystemConfig.BARCODE_COUNTER_FILE), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, SystemConfig.BARCODE_COUNTER_FILE)
        except OSError as exc:
            raise RuntimeError(
                f"Unable to save barcode counter: path={SystemConfig.BARCODE_COUNTER_FILE}, "
                f"date={self._barcode_date}, counter={self._barcode_counter}, error={exc}") from exc

    # ================= RECIPE SELECTOR =================
    def show_model_selector(self):
        busy, reason = self._is_system_busy()
        if busy:
            messagebox.showwarning("Không thể đổi cấu hình Unit",
                                   f"{reason}.\nĐợi chu trình xong.")
            return
        columns = SystemConfig.UNIT_SELECTOR_COLUMNS
        if type(columns) is not int or columns not in (2, 4):
            raise ValueError(f"UNIT_SELECTOR_COLUMNS phải là 2 hoặc 4, giá trị hiện tại: {columns!r}")
        w = tk.Toplevel(self)
        w.withdraw()
        w.title("Chọn Unit")
        w.resizable(False, False)
        w.configure(bg="#f0f0f0")
        w.transient(self)

        tk.Label(w, text="CHỌN CỤM UNIT", font=("Arial", 14, "bold"),
                 bg="#f0f0f0").pack(pady=(18, 8))
        # Quét lại recipes\\ mỗi lần mở: recipe mới tạo bằng getD hiện ra mà không cần khởi động lại main
        keys = list(self.recipe._scan_models().keys())
        frame = tk.Frame(w, bg="#f0f0f0", padx=16, pady=12)
        frame.pack(fill="both", expand=True)
        market_buttons = []
        lbl_status = tk.Label(w, text="", font=("Arial", 10, "bold"),
                              bg="#f0f0f0", fg="#e67e22")
        lbl_status.pack(pady=(2, 12))

        def confirm(sel):
            busy2, r2 = self._is_system_busy()
            if busy2:
                messagebox.showwarning("Không thể đổi cấu hình Unit", f"{r2}.",
                                       parent=w)
                return
            # Recipe đang chạy (nếu có) giữ nguyên tới khi recipe mới nạp xong; D1 bị bỏ qua trong lúc nạp
            self.is_loading_recipe = True
            for button in market_buttons:
                button.config(state=tk.DISABLED)
            lbl_status.config(text="Đang thiết lập...")
            w.protocol("WM_DELETE_WINDOW", lambda: None)

            def _prog(pct, msg):
                try:
                    self.after(0, lambda: (lbl_status.config(text=msg)
                                           if w.winfo_exists() else None))
                except Exception:
                    pass

            def _bg():
                candidate = RecipeManager()
                try:
                    folder = candidate.available_models.get(sel)
                    if not folder:
                        raise FileNotFoundError(f"Recipe directory not found: {sel}")
                    # Khóa CONFIG: getD / train không lưu xen giữa lúc đọc; dấu vết tính ngay sau khi nạp
                    with RecipeLock(os.path.join(candidate.recipes_dir, folder), RecipeLock.CONFIG):
                        candidate.load_recipe(sel, progress_callback=_prog)
                        fingerprint = candidate.config_fingerprint()
                    counts = self.read_production_counts(sel)
                except Exception as exc:
                    MAIN_LOG.error(f"Load recipe '{sel}' failed", exc_info=True)
                    error_text = str(exc)
                else:
                    self.after(0, lambda: _done(candidate, fingerprint, counts))
                    return
                # Ra khỏi except mới giải phóng: traceback còn giữ tham chiếu tới recipe nạp dở (model trên GPU)
                del candidate
                gc.collect()
                self.after(0, lambda: _failed(error_text))

            def _failed(error_text):
                self.is_loading_recipe = False
                if self.recipe_loaded:
                    current = self.recipe.current_model_display
                    error_text = f"Nạp {sel} thất bại, đang dùng {current}:\n{error_text}"
                else:
                    self.title(self.window_title)
                    self.widget_station_infor.label_4.config(text="Chưa nạp cấu hình")
                if not w.winfo_exists():
                    messagebox.showerror("Lỗi nạp cấu hình", error_text, parent=self)
                    return
                for button, enabled in zip(market_buttons, market_enabled):
                    button.config(state=tk.NORMAL if enabled else tk.DISABLED)
                w.protocol("WM_DELETE_WINDOW", w.destroy)
                lbl_status.config(text="")
                if w.winfo_viewable():
                    messagebox.showerror("Lỗi nạp cấu hình", error_text, parent=w)
                else:
                    w.destroy()
                    messagebox.showerror("Lỗi nạp cấu hình", error_text, parent=self)

            def _done(candidate, fingerprint, counts):
                # Áp dụng một lần trên luồng giao diện: không có lúc nào main nửa recipe cũ nửa recipe mới
                try:
                    old_recipe = self.recipe
                    self.recipe = candidate
                    with self.stats_lock:
                        self.qty_ok, self.qty_ng, self.qty_all = counts["ok"], counts["ng"], counts["all"]
                    self.recipe_load_id += 1
                    self.recipe_fingerprint = fingerprint
                    self.set_recipe_change_notice(None)
                    self.reset_plc_program_sending()
                    self.recipe_loaded = True
                finally:
                    self.is_loading_recipe = False
                del old_recipe
                gc.collect()
                try:
                    if w.winfo_exists():
                        w.destroy()
                except Exception:
                    pass
                self.clear_unit_display()
                d5 = self.recipe.current_plc_program
                self.update_total_points_from_config()
                self.widget_station_infor.label_4.config(
                    text=f"{sel} ({SystemConfig.PLC_PROG_REG}={d5})")
                self.widget_station_infor.label_7.config(text=f"0/{self.total_points}")
                self._h_counter({"ok": self.qty_ok, "ng": self.qty_ng,
                                 "all": self.qty_all})
                self.load_body_history()
                self.rebuild_button_grid()
                mode = "PM MODE" if self.PM else "RUN MODE"
                self.title(f"{self.window_title} - {sel} [{SystemConfig.PLC_PROG_REG}={d5}] - {mode}")
                self.focus_force()
                self.open_recipe_cameras()

            threading.Thread(target=_bg, name="RecipeLoadBg", daemon=True).start()

        market_enabled = []
        for index, name in enumerate(keys):
            row, column = divmod(index, columns)
            cell = tk.Frame(frame, bg="#f0f0f0", padx=8, pady=8)
            cell.grid(row=row, column=column, sticky="nsew")
            frame.grid_columnconfigure(column, weight=1)
            try:
                d5, d5_color = SystemConfig.get_plc_program_for_model(name), "#2c3e50"
                d5_text, enabled = f"({SystemConfig.PLC_PROG_REG}): {d5}", True
            except ValueError as exc:
                # PLC_PROGRAM_GROUPS chỉ đọc lúc khởi động: recipe mới chưa có nhóm thì không nạp được
                MAIN_LOG.warning("%s", exc)
                d5_text, d5_color, enabled = "chưa có chương trình PLC –\nsửa jig và khởi động lại", "red", False
            button = tk.Button(
                cell, text=name, font=("Arial", 14, "bold"),
                bg="#3498db", fg="white", padx=24, pady=20, cursor="hand2",
                state=tk.NORMAL if enabled else tk.DISABLED,
                command=lambda model=name: confirm(model))
            button.pack(fill="both", expand=True)
            market_buttons.append(button)
            market_enabled.append(enabled)
            tk.Label(cell, text=d5_text,
                     font=("Arial", 11, "italic"), bg="#f0f0f0", fg=d5_color).pack(pady=(6, 0))

        w.update_idletasks()
        width = max(400, w.winfo_reqwidth())
        height = w.winfo_reqheight()
        x = max(0, self.winfo_x() + (self.winfo_width() - width) // 2)
        y = max(0, self.winfo_y() + (self.winfo_height() - height) // 2)
        w.geometry(f"{width}x{height}+{x}+{y}")
        w.deiconify()
        w.grab_set()

    def rebuild_button_grid(self):
        active = set()
        for pairs in self.recipe.plc_steps.values():
            for cn, vt in self._sanitize_pairs(pairs):
                active.add(CameraKey.point_group_key(cn, vt))
        all_cams = sorted(set(self.recipe.points_cfg.keys()) | active)
        if not active:
            active = set(all_cams)
        if self.selected_body_history is not None:
            all_cams = sorted(set(all_cams) | set(self.body_history_frames))
            active = set(self.body_history_frames)
        self.widget_button.rebuild_buttons(all_cams, active)
        if self.selected_body_history is not None:
            for key in active:
                self.widget_button.set_cam_button_color(key, "violet", "red")

    def update_total_points_from_config(self):
        self.total_points = self.recipe.total_points

    # ================= RECIPE CHANGE WATCH / GETD =================
    RECIPE_WATCH_MS = 5000
    GETD_SCRIPT = "getD_CAM_AUTO.py"
    GETD_EXE = "AI_JIG_GETD.exe"

    def set_recipe_change_notice(self, text):
        label = self.widget_station_infor.label_recipe_notice
        if text:
            label.config(text=text)
            label.grid()
        else:
            label.config(text="")
            label.grid_remove()

    def _schedule_recipe_watch(self):
        """Mỗi 5 s quét file recipe đang chạy ở luồng nền; không đổi gì của chu trình, chỉ báo trên giao diện."""
        if not self.camera_running:
            return
        self.after(self.RECIPE_WATCH_MS, self._schedule_recipe_watch)
        if (self.recipe_watch_busy or not self.recipe_loaded or self.is_loading_recipe
                or self.recipe_fingerprint is None):
            return
        self.recipe_watch_busy = True
        threading.Thread(target=self._scan_recipe_changes,
                         args=(self.recipe_load_id, self.recipe, self.recipe_fingerprint),
                         name="RecipeWatch", daemon=True).start()

    def _scan_recipe_changes(self, load_id, recipe, expected):
        changed, error = None, None
        try:
            changed = recipe.config_fingerprint() != expected
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self.ui_queue.put({"type": "recipe_watch", "load_id": load_id, "changed": changed, "error": error})

    def _h_recipe_watch(self, d):
        self.recipe_watch_busy = False
        if d["load_id"] != self.recipe_load_id or not self.recipe_loaded:
            return
        if d["error"] is not None:
            MAIN_LOG.warning("Recipe change check failed: %s", d["error"])
            self.set_recipe_change_notice(f"Không kiểm tra được recipe: {d['error']}")
        elif d["changed"]:
            self.set_recipe_change_notice("Recipe đã thay đổi – chọn lại Unit để áp dụng")
        else:
            self.set_recipe_change_notice(None)

    def open_recipe_editor(self):
        """Mở getD ở chế độ không camera; main vẫn giữ camera và chạy chu trình bình thường."""
        process = self.getd_process
        if process is not None and process.poll() is None:
            if not ProcessWindow.bring_to_front(process.pid):
                messagebox.showinfo("getD", "getD đang mở (chưa thấy cửa sổ, đợi vài giây).", parent=self)
            return
        if AppRuntime.FROZEN:
            app_dir = os.path.dirname(os.path.abspath(sys.executable))
            command = [os.path.join(app_dir, self.GETD_EXE), "--no-camera"]
        else:
            app_dir = os.path.dirname(os.path.abspath(__file__))
            command = [sys.executable, os.path.join(app_dir, self.GETD_SCRIPT), "--no-camera"]
        try:
            self.getd_process = subprocess.Popen(command, cwd=app_dir,
                                                 creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        except OSError as exc:
            MAIN_LOG.error("Cannot start getD: %s", command, exc_info=True)
            messagebox.showerror("Không mở được getD", f"{command}\n{exc}", parent=self)
            return
        MAIN_LOG.info("Started getD pid=%s: %s", self.getd_process.pid, command)

    # ================= MENU =================
    def create_menu_bar(self):
        mb = tk.Menu(self)
        home = tk.Menu(mb, tearoff=0)
        home.add_command(label="Thống kê(Ctrl + O)",
                         command=self.open_statistics_window)
        home.add_separator()
        home.add_command(label="Kiểm tra kết nối camera",
                         command=self._menu_show_resolve)
        home.add_command(label="Dừng chu trình (Esc)",
                         command=self.emergency_stop_cycle)
        mb.add_cascade(label="Trang chủ", menu=home)

        self.mode_menu = tk.Menu(mb, tearoff=0)
        self.mode_menu.add_command(label="RUN mode", command=self.toggle_pm_mode)
        self.mode_menu.add_command(label="PM mode", command=self.toggle_pm_mode)
        self.update_mode_menu()
        mb.add_cascade(label="MODE", menu=self.mode_menu)

        mb.add_command(label="Đổi Unit", command=self.show_model_selector)
        mb.add_command(label="Chỉnh sửa recipe (getD)", command=self.open_recipe_editor)

        if SystemConfig.PLC_SIMULATOR_ENABLED:
            self.plc_simulator_menu = tk.Menu(
                mb, tearoff=0, postcommand=self.refresh_plc_simulator_menu)
            self.plc_simulator_menu.add_command(label="Đang khởi tạo simulator...", state=tk.DISABLED)
            self.plc_simulator_menu.add_separator()
            cmd, ready, prog = SystemConfig.PLC_CMD_REG, SystemConfig.PLC_READY_REG, SystemConfig.PLC_PROG_REG
            self._add_plc_simulator_shortcut(
                "F1", f"{cmd}: Phát xung chụp step", self.pulse_simulator_d1)
            for reg, value, label, shortcut in (
                    (cmd, 1, f"{cmd} = 1 (giữ ON)", "F2"),
                    (cmd, 0, f"{cmd} = 0 (OFF)", "F3"),
                    (ready, 0, f"{ready} = 0 (yêu cầu gửi {prog})", "F4"),
                    (ready, 1, f"{ready} = 1 (dừng yêu cầu {prog})", "F5")):
                self._add_plc_simulator_shortcut(
                    shortcut, label, lambda r=reg, v=value: self.set_simulator_signal(r, v))
            self.plc_simulator_menu.add_separator()
            self._add_plc_simulator_shortcut(
                "F6", f"Xóa {SystemConfig.PLC_DONE_REG} / {SystemConfig.PLC_RESULT_REG} về 0",
                self.clear_simulator_outputs)
            if SystemConfig.PLC_D6_HANDSHAKE_ENABLED:
                self._add_plc_simulator_shortcut(
                    "F7", f"{SystemConfig.PLC_PROG_SENT_REG} = 0 (PLC đã nhận {prog})",
                    lambda: self.set_simulator_signal(SystemConfig.PLC_PROG_SENT_REG, 0))
            mb.add_cascade(label="PLC Simulator", menu=self.plc_simulator_menu)

        self.config(menu=mb)

    # ================= PLC SIMULATOR MENU =================
    def _add_plc_simulator_shortcut(self, shortcut, label, command):
        self.plc_simulator_menu.add_command(label=label, accelerator=shortcut, command=command)
        index = self.plc_simulator_menu.index(tk.END)
        self.bind(f"<{shortcut}>",
                  lambda event, entry=index: self._invoke_plc_simulator_shortcut(entry))

    def _invoke_plc_simulator_shortcut(self, index):
        self.refresh_plc_simulator_menu()
        self.plc_simulator_menu.invoke(index)
        return "break"

    def _get_plc_simulator(self):
        if not SystemConfig.PLC_SIMULATOR_ENABLED or not isinstance(self.plc, PlcSimulator):
            raise RuntimeError("PLC simulator is not ready; enable PLC_SIMULATOR_ENABLED and wait for startup")
        return self.plc

    def refresh_plc_simulator_menu(self):
        with self.plc_io_lock:
            registers = self._get_plc_simulator().snapshot() if self.plc is not None else None
        ready = registers is not None and self.plc_control_running.is_set()
        self.plc_simulator_menu.entryconfigure(
            0, label=(" | ".join(f"{reg}={value}" for reg, value in registers.items())
                      if ready else "Đang khởi tạo simulator..."))
        for index in range(1, self.plc_simulator_menu.index(tk.END) + 1):
            if self.plc_simulator_menu.type(index) == "command":
                self.plc_simulator_menu.entryconfigure(index, state=tk.NORMAL if ready else tk.DISABLED)

    def set_simulator_signal(self, reg, value):
        with self.plc_io_lock:
            self._get_plc_simulator().write_int16(reg, value)

    def pulse_simulator_d1(self):
        with self.plc_io_lock:
            self._get_plc_simulator().pulse_d1()

    def clear_simulator_outputs(self):
        with self.plc_io_lock:
            simulator = self._get_plc_simulator()
            simulator.write_int16(SystemConfig.PLC_DONE_REG, 0)
            simulator.write_int16(SystemConfig.PLC_RESULT_REG, 0)

    # ================= MODE SWITCH =================
    def bind_result_check_events(self):
        self.widget_result_check.history_listbox.bind(
            "<space>", self.handle_space_switch_cam)
        self.widget_result_check.history_listbox.bind(
            "<<ListboxSelect>>", self.show_selected_body_history)

    def _build_widgets(self, pm_mode):
        self.widget_station_infor = StationInfor(self, pm_mode=pm_mode)
        self.widget_station_infor.grid(row=0, column=0, sticky=tk.NSEW)
        if hasattr(self, 'qty_ok'):
            self.widget_station_infor.label_11.config(text=self.qty_ok)
            self.widget_station_infor.label_12.config(text=self.qty_ng)
            self.widget_station_infor.label_13.config(text=self.qty_all)
        self.widget_result_check = ResultCheck(self, pm_mode=pm_mode)
        self.widget_result_check.grid(row=1, column=0, sticky=tk.NSEW)
        self.bind_result_check_events()
        self.refresh_body_history_display()
        self.widget_button = DynamicButtonFrame(self, pm_mode=pm_mode)
        self.widget_button.grid(row=2, column=0, sticky=tk.NSEW)
        if self.recipe is not None and self.recipe.current_model_display:
            self.rebuild_button_grid()

    def update_mode_menu(self):
        self.mode_menu.entryconfigure("RUN mode", state=tk.NORMAL if self.PM else tk.DISABLED)
        self.mode_menu.entryconfigure("PM mode", state=tk.DISABLED if self.PM else tk.NORMAL)

    def toggle_pm_mode(self, event=None):
        busy, reason = self._is_system_busy()
        if busy:
            messagebox.showwarning("Không thể đổi chế độ", f"{reason}.")
            return "break"
        with self.logical_frames_lock:
            self.logical_frames.clear()
            self.logical_roi_views.clear()
        with self.ng_frames_lock:
            self.history_ng_frames.clear()
        with self.cycle_state_lock:
            self.ng_cams.clear()
        self.current_cam_name = None
        self.clear_unit_display()
        self.clear_body_history_selection()
        self.PM = not self.PM
        self.update_mode_menu()
        mode = "PM MODE" if self.PM else "RUN MODE"
        recipe_name = self.recipe.current_model_display
        recipe_text = (f" - {recipe_name} [{SystemConfig.PLC_PROG_REG}={self.recipe.current_plc_program}]"
                       if recipe_name else "")
        self.title(f"{self.window_title}{recipe_text} - {mode}")
        self.rebuild_button_grid()
        self._restore_normal_display()
        print(f"PM mode: {self.PM}")
        return "break"

    # ================= PLC COMMUNICATION =================
    def _create_plc_client(self):
        if SystemConfig.PLC_SIMULATOR_ENABLED:
            return PlcSimulator()
        from pc_plc_package.pc_plc import PlcModbusClient
        return PlcModbusClient(connection=SystemConfig.PLC_CONNECTION,
                               host=SystemConfig.PLC_HOST,
                               port=SystemConfig.PLC_PORT,
                               com_port=SystemConfig.PLC_COM_PORT,
                               baudrate=SystemConfig.PLC_BAUDRATE,
                               slave_id=SystemConfig.PLC_SLAVE_ID)

    def _read_plc_reg(self, reg):
        with self.plc_io_lock:
            if self.plc is None:
                return None
            return self.plc.read_reg(reg)

    def _write_plc_reg_once(self, reg, value):
        """Ghi một lần khi đang giữ plc_io_lock."""
        if self.plc is None:
            raise ConnectionError(f"PLC is disconnected: register={reg}, value={value}")
        response = self.plc.write_int16(reg, int(value))
        if not isinstance(self.plc, PlcSimulator) and (response is None or response.isError()):
            raise RuntimeError(
                f"Modbus write rejected: register={reg}, value={value}, response={response}")

    def _write_plc_reg(self, reg, value):
        for attempt in range(3):
            with self.plc_io_lock:
                if self.plc is None:
                    return False
                try:
                    self._write_plc_reg_once(reg, value)
                    return True
                except Exception as e:
                    last_err = e
            if attempt == 2:
                print(f"ERROR: Failed to write PLC {reg}={value}: {last_err}")
                return False
            time.sleep(0.05)
        return False

    def write_plc_result(self, value):
        ok = self._write_plc_reg(SystemConfig.PLC_RESULT_REG, value)
        if ok:
            MAIN_LOG.info("PLC result written: %s=%s", SystemConfig.PLC_RESULT_REG, value)
            with self.timer_lock:
                if self.stop:
                    self.dem = time.monotonic() - self.timer_started_at
                    self.stop = False
        else:
            self.ui_queue.put({"type": "plc_write_failed",
                               "reg": SystemConfig.PLC_RESULT_REG, "value": value})

    # ================= PLC PROGRAM OUTPUTS =================
    def reset_plc_program_sending(self):
        """Reset lịch gửi D5 khi nạp recipe, kết nối hoặc kết nối lại PLC."""
        with self.plc_lock:
            self.plc_last_d4 = None
            self.plc_d5_next_send_ts = None
        if not self.recipe.current_model_display:
            return
        pv = self.recipe.current_plc_program
        ready = f"{SystemConfig.PLC_READY_REG}=0"
        if SystemConfig.PLC_D6_HANDSHAKE_ENABLED:
            ready += f", {SystemConfig.PLC_PROG_SENT_REG}=0"
        print(f"Model loaded; waiting for PLC {ready} để ghi {SystemConfig.PLC_PROG_REG}={pv}")

    def send_program_to_plc(self):
        with self.plc_d5_send_lock:
            if (not self.recipe_loaded or self.is_loading_recipe
                    or not self.recipe.current_model_display):
                return False
            prog = self.recipe.current_plc_program
            prog_reg = SystemConfig.PLC_PROG_REG
            if SystemConfig.PLC_D6_HANDSHAKE_ENABLED:
                sent_reg = SystemConfig.PLC_PROG_SENT_REG
                with self.plc_io_lock:
                    sent = self._read_plc_reg(sent_reg)
                    if sent is None:
                        raise RuntimeError(f"Failed to read PLC {sent_reg} before sending {prog_reg}={prog}")
                    if sent != 0:
                        return False
                    self._write_plc_reg_once(prog_reg, prog)
                    self._write_plc_reg_once(sent_reg, 1)
            elif not self._write_plc_reg(prog_reg, prog):
                raise RuntimeError(f"Failed to write PLC {prog_reg}={prog}")
            self.ui_queue.put({"type": "plc_program_sent", "prog": prog})
            return True

    def handle_plc_d4(self, d4):
        """Gửi D5 theo lịch khi D4=0, có kiểm tra D6 nếu được bật."""
        if (d4 is None or not self.recipe_loaded or self.is_loading_recipe
                or not self.recipe.current_model_display or self.plc is None):
            return
        with self.plc_lock:
            now = time.monotonic()
            if d4 == 0:
                if self.plc_last_d4 != 0:
                    self.plc_d5_next_send_ts = now + SystemConfig.PLC_D5_SEND_DELAY_SECONDS
                self.plc_last_d4 = d4
                if (self.plc_d5_next_send_ts is not None
                        and now >= self.plc_d5_next_send_ts):
                    if self.send_program_to_plc():
                        self.plc_d5_next_send_ts = now + SystemConfig.PLC_D5_RESEND_INTERVAL_SECONDS
            else:
                self.plc_last_d4 = d4
                self.plc_d5_next_send_ts = None

    def start_check(self):
        with self.plc_init_lock:
            if self.plc_control_running.is_set():
                return
            with self.plc_io_lock:
                if self.plc is None:
                    self.plc = self._create_plc_client()
                    if not self.plc.connect():
                        raise ConnectionError(
                            f"Cannot connect PLC: {SystemConfig.plc_connection_text()}")
                for reg in SystemConfig.plc_input_registers():
                    value = self.plc.read_reg(reg)
                    if value is None:
                        raise ConnectionError(
                            f"PLC returned no register value: {SystemConfig.plc_connection_text()}, "
                            f"register={reg!r}, response={value!r}")
            self.reset_plc_program_sending()
            self.plc_control_running.set()
            threading.Thread(target=self.poll_plc, name="Pc1PlcPoll",
                             daemon=True).start()

    def stop_plc_control(self):
        self.plc_control_running.clear()
        with self.plc_io_lock:
            if self.plc is not None:
                try:
                    self.plc.close()
                except Exception:
                    pass
                self.plc = None

    def _try_reconnect_plc(self):
        print("Reconnecting PLC...")
        connected = False
        with self.plc_io_lock:
            try:
                if self.plc is not None:
                    try:
                        self.plc.close()
                    except Exception:
                        pass
                np = self._create_plc_client()
                if np.connect():
                    self.plc = np
                    connected = True
                else:
                    self.plc = None
            except Exception as e:
                print(f"ERROR: PLC reconnect failed: {e}")
                self.plc = None
        if connected:
            print("PLC reconnected")
            self.reset_plc_program_sending()
            try:
                d1 = self._read_plc_reg(SystemConfig.PLC_CMD_REG)
                with self.plc_lock:
                    self.plc_last_d1 = int(d1) if d1 is not None else 0
            except Exception:
                with self.plc_lock:
                    self.plc_last_d1 = 0

    # ================= PLC INPUTS AND CONDITIONS =================
    def read_plc_inputs(self):
        """Đọc D1, D4, D9 (nếu PLC_RESET_ENABLED) và giữ riêng lỗi từng thanh ghi."""
        values = {}
        errors = {}
        d1_received_at = None
        for reg in SystemConfig.plc_input_registers():
            try:
                value = self._read_plc_reg(reg)
                if value is None:
                    raise RuntimeError("PLC returned no register value")
                values[reg] = value
                if reg == SystemConfig.PLC_CMD_REG and value == 1:
                    d1_received_at = time.monotonic()
            except Exception as exc:
                values[reg] = None
                errors[reg] = str(exc)
        return values, errors, d1_received_at

    def handle_plc_inputs(self, values, d1_received_at):
        """Ưu tiên dừng theo D9, sau đó mới xét cạnh lên D1."""
        d1 = values.get(SystemConfig.PLC_CMD_REG)
        with self.plc_lock:
            prev_d1 = self.plc_last_d1
            if d1 is not None:
                self.plc_last_d1 = d1

            cycle_id = self.cycle_id
        if SystemConfig.PLC_RESET_ENABLED and values.get(SystemConfig.PLC_RESET_REG) == 1:
            if cycle_id is not None:
                self.fail_plc_cycle("PLC_RESET", display_result="PLC_RESET", cycle_id=cycle_id)
            return
        if d1 == 1 and prev_d1 == 0:
            threading.Thread(target=self.handle_plc_d1_trigger,
                             args=(d1_received_at,),
                             name="Pc1HandleD1", daemon=True).start()

    def poll_plc(self):
        """Một vòng lặp đọc PLC, xử lý D1 và D9, cập nhật D5."""
        err_cnt = 0
        last_rc = 0.0
        while self.plc_control_running.is_set():
            values = {}
            errors = {}
            d1_received_at = None
            if self.plc is None:
                if time.monotonic() - last_rc > SystemConfig.PLC_RECONNECT_INTERVAL:
                    last_rc = time.monotonic()
                    self._try_reconnect_plc()
            if self.plc is not None:
                values, errors, d1_received_at = self.read_plc_inputs()

            # D9: dừng chu trình. D1: bắt cạnh 0 → 1 để chạy step.
            try:
                self.handle_plc_inputs(values, d1_received_at)
            except Exception:
                MAIN_LOG.exception("PLC input handling failed: values=%s, cycle=%s",
                                   values, self.cycle_id)

            # D4=0: gửi chương trình theo recipe.
            try:
                self.handle_plc_d4(values.get(SystemConfig.PLC_READY_REG))
            except Exception:
                MAIN_LOG.exception("PLC D4 handling failed: D4=%s",
                                   values.get(SystemConfig.PLC_READY_REG))

            if errors:
                err_cnt += 1
                if err_cnt % 100 == 1:
                    print(f"WARN: PLC reads failed ({SystemConfig.plc_connection_text()}): {errors}")
                if (err_cnt >= SystemConfig.PLC_ERR_THRESHOLD
                        and time.monotonic() - last_rc > SystemConfig.PLC_RECONNECT_INTERVAL):
                    last_rc = time.monotonic()
                    self._try_reconnect_plc()
                    err_cnt = 0
            else:
                err_cnt = 0
            time.sleep(SystemConfig.PLC_POLL_SECONDS)

    # ================= CYCLE =================
    def generate_cycle_barcode(self):
        model = getattr(self.recipe, 'current_model_display', None) or "MODEL"
        now = datetime.now()
        with self.counter_lock:
            today = now.date()
            if getattr(self, "_barcode_date", None) != today:
                self._barcode_counter = 0
                self._barcode_date = today
            self._barcode_counter = getattr(self, "_barcode_counter", 0) + 1
            seq = self._barcode_counter
            self._save_barcode_counter()
        return f"{model}_{now:%y%m%d_%H%M}_{seq:04d}"

    def read_cycle_barcode(self, config, received_at, cycle_id):
        """Đọc frame mới sau delay của step barcode trong thời gian cấu hình."""
        camera = config["camera"]
        roi = config["roi"]
        if camera not in SystemConfig.CAMERA_LOCATION_REFS:
            raise ValueError(f"Barcode camera {camera!r} is not configured in CAMERA_LOCATION_REFS")
        cam = int(CameraKey.cam_token(camera))
        deadline = received_at + SystemConfig.BARCODE_TIMEOUT_SECONDS
        last_read_started = received_at

        while True:
            with self.frame_condition:
                while (self.camera_running and not self.plc_cycle_aborted
                       and self.cycle_id == cycle_id):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    frame = self.latest_frames[cam]
                    read_started = self.latest_frame_read_started[cam]
                    if frame is not None and read_started > last_read_started:
                        last_read_started = read_started
                        break
                    self.frame_condition.wait(timeout=remaining)
                else:
                    return None

            height, width = frame.shape[:2]
            if roi[2] > width or roi[3] > height:
                raise ValueError(f"Barcode ROI={roi!r} exceeds {camera} frame dimensions {width}x{height}")
            barcode = self.barcode_reader.read(frame, roi=roi)
            if barcode is not None and time.monotonic() <= deadline:
                return barcode

    def resolve_unit_barcode(self, state, received_at):
        config = state.barcode_camera
        cycle_id = state.cycle_id
        barcode = None
        error = None
        try:
            with self.plc_lock:
                if self.cycle_id != cycle_id or self.plc_cycle_aborted:
                    return
                state.barcode_status = "READING"
                self.queue_unit_status(state)
            cam = int(CameraKey.cam_token(config["camera"]))
            # Queued units get their own read window after a worker is available.
            barcode = self.read_cycle_barcode(config, max(received_at, time.monotonic()), cycle_id)
            if barcode is None and self.camera_last_error[cam]:
                raise RuntimeError(f"Barcode camera {config['camera']}: {self.camera_last_error[cam]}")
        except Exception as exc:
            error = (f"Barcode failed: cycle={cycle_id}, UNIT_ID={state.unit_id!r}, "
                     f"config={config!r}: {exc}")
            MAIN_LOG.exception(error)
        with self.plc_lock:
            if self.cycle_id != cycle_id or self.plc_cycle_aborted or not self.camera_running:
                return
            state.barcode_value = barcode
            state.barcode_status = "ERROR" if error else ("READ" if barcode else "MISSING")
            if error:
                state.errors.append(error)
            elif barcode is None:
                MAIN_LOG.warning("Missing barcode: cycle=%s, UNIT_ID=%r, config=%r, timeout=%ss",
                                 cycle_id, state.unit_id, config, SystemConfig.BARCODE_TIMEOUT_SECONDS)
            self.queue_unit_status(state)

    def handle_plc_d1_trigger(self, received_at=None):
        received_at = time.monotonic() if received_at is None else received_at
        if not self.camera_running:
            return
        if self.is_loading_recipe:
            print("WARN: Ignoring D1 trigger while loading recipe")
            return
        if not self.recipe_loaded:
            print("WARN: Ignoring D1 trigger; no valid recipe is loaded")
            return

        pm_mode = self.PM
        steps_snapshot = None
        step = None
        start_new = False

        with self.plc_lock:
            if self.plc_cycle_active and self.plc_cycle_aborted:
                return
            if self.plc_step_in_progress:
                print("WARN: Ignoring D1 trigger; the previous step is still in progress")
                return

            if self.plc_cycle_active:
                pm_mode = self.cycle_pm_mode
                steps_snapshot = dict(self.cycle_steps_snapshot or {})
            else:
                with self.futures_lock:
                    self.process_futures = [future for future in self.process_futures if not future.done()]
                    self.runtime_futures = [future for future in self.runtime_futures if not future.done()]
                    if self.process_futures or self.runtime_futures:
                        MAIN_LOG.warning("Ignoring D1: previous cycle workers are still stopping")
                        return
                with self.timer_lock:
                    self.dem = 0
                    self.timer_started_at = received_at
                    self.stop = True
                self.ui_queue.put({"type": "start_timer"})
                steps_snapshot = dict(self.recipe.plc_steps)

            steps = sorted(steps_snapshot.keys())
            if not steps:
                print(f"WARN: No plc_steps configured (PM={pm_mode})")
                self.plc_steps_captured.clear()
                self.plc_step_in_progress.clear()
                self.plc_next_step_index = 0
                self.plc_cycle_active = False
                self.plc_cycle_aborted = True
            elif not self.plc_cycle_active:
                start_new = True
                self.plc_cycle_active = True
                self.cycle_idle_event.clear()
                self.plc_cycle_aborted = False
                self.cycle_id = uuid4().hex
                self.plc_next_step_index = 1
                step = steps[0]
                if step in self.plc_steps_captured or step in self.plc_step_in_progress:
                    return
                self.plc_step_in_progress.add(step)
            else:
                if self.plc_next_step_index >= len(steps):
                    print("WARN: Ignoring D1 trigger; the current cycle is finishing")
                    return
                step = steps[self.plc_next_step_index]
                self.plc_next_step_index += 1
                if step in self.plc_steps_captured or step in self.plc_step_in_progress:
                    return
                self.plc_step_in_progress.add(step)
            cycle_id = self.cycle_id

        if not steps:
            self.write_plc_result(SystemConfig.PLC_RESULT_NG)
            self.ui_queue.put({"type": "inspection_error",
                               "text": "Thiếu bước trong plc_steps.json"})
            self.ui_queue.put({"type": "final_result", "result": "CYCLE ERROR"})
            return

        try:
            with self.plc_lock:
                if self.cycle_id != cycle_id or self.plc_cycle_aborted or not self.camera_running:
                    return
                if start_new:
                    if not self.prepare_network_cycle(pm_mode=pm_mode,
                                                      steps_snapshot=steps_snapshot):
                        self.write_plc_result(SystemConfig.PLC_RESULT_NG)
                        return
                self.start_plc_step(step, cycle_id)
        except Exception as exc:
            MAIN_LOG.exception("Cycle preparation failed: recipe=%s, cycle=%s",
                               self.recipe.current_model_display, cycle_id)
            self.fail_plc_cycle(f"Không thể tạo chu trình: {exc}", cycle_id=cycle_id)

    def start_plc_step(self, step, cycle_id):
        self.ui_queue.put({"type": "result_step", "step": step})
        threading.Thread(target=self.run_plc_step, args=(step, cycle_id),
                         name=f"Pc1CaptureStep{step}", daemon=True).start()

    def run_plc_step(self, step, cycle_id):
        try:
            if self.plc_cycle_aborted or self.cycle_id != cycle_id:
                print(f"WARN: Skipping step {step} (cycle aborted)")
                return
            steps_snapshot = self.cycle_steps_snapshot or self.recipe.plc_steps
            pairs = self._sanitize_pairs(steps_snapshot.get(step, []))
            barcode_states = [state for state in self.cycle_units.values()
                              if state.barcode_camera and state.barcode_camera["step"] == step]

            if len(pairs) > 0 or barcode_states:
                cameras = {int(CameraKey.cam_token(cn)) for cn, _ in pairs}
                cameras.update(int(CameraKey.cam_token(state.barcode_camera["camera"])) for state in barcode_states)
                available_pairs = list(pairs)
                readable_states = list(barcode_states)
                for cam in cameras:
                    try:
                        self._ensure_cameras_ready({cam})
                    except Exception as exc:
                        with self.plc_lock:
                            if self.plc_cycle_aborted or self.cycle_id != cycle_id:
                                return
                            for state in barcode_states:
                                if int(CameraKey.cam_token(state.barcode_camera["camera"])) == cam:
                                    state.barcode_status = "ERROR"
                                    state.errors.append(f"Barcode camera unavailable: {state.barcode_camera!r}: {exc}")
                                    self.queue_unit_status(state)
                            readable_states = [state for state in readable_states
                                               if int(CameraKey.cam_token(state.barcode_camera["camera"])) != cam]
                        failed_pairs = [(cn, vt) for cn, vt in pairs if int(CameraKey.cam_token(cn)) == cam]
                        for cn, vt in failed_pairs:
                            self.register_capture_error(CameraKey.point_group_key(cn, vt), str(exc), cycle_id)
                        available_pairs = [(cn, vt) for cn, vt in available_pairs
                                           if int(CameraKey.cam_token(cn)) != cam]
                if self.camera_simulator is not None:
                    self.camera_simulator.set_step(
                        [(int(CameraKey.cam_token(cn)), vt) for cn, vt in available_pairs],
                        {int(CameraKey.cam_token(state.barcode_camera["camera"])) for state in readable_states})
                delay = self.cycle_step_delays[step]
                MAIN_LOG.info("Delay before capture: recipe=%s, step=%s, delay=%ss, cycle=%s",
                              self.cycle_recipe_name, step, delay, cycle_id)
                if delay > 0:
                    time.sleep(delay)
                if self.plc_cycle_aborted or self.cycle_id != cycle_id:
                    return
                received_at = time.monotonic()
                barcode_futures = [self.track_runtime_future(
                    self.executor_barcode.submit(self.resolve_unit_barcode, state, received_at))
                    for state in readable_states]
                if available_pairs:
                    self.run_plc_capture(step, available_pairs, cycle_id)
                    self.xl_queue()
                waves = (len(readable_states) + SystemConfig.BARCODE_WORKERS - 1) // SystemConfig.BARCODE_WORKERS
                deadline = received_at + waves * (SystemConfig.BARCODE_TIMEOUT_SECONDS + 1)
                for future in barcode_futures:
                    future.result(timeout=max(0.001, deadline - time.monotonic()))
            else:
                print(f"Step {step} is empty; writing D0=1")

            with self.plc_lock:
                if self.plc_cycle_aborted or self.cycle_id != cycle_id or not self.camera_running:
                    return
                if not self._write_plc_reg(SystemConfig.PLC_DONE_REG, 1):
                    raise RuntimeError(f"Failed to write D0=1 at step {step}")
                if len(pairs) > 0:
                    self.xl_queue()
                self.plc_steps_captured.add(step)
                all_cap = len(self.plc_steps_captured) >= len(steps_snapshot)
            if all_cap:
                self.finish_one_cycle(cycle_id)
        except Exception as exc:
            self.fail_plc_cycle(f"PC1 step {step} lỗi: {exc}", cycle_id=cycle_id)
        finally:
            with self.plc_lock:
                if self.cycle_id == cycle_id:
                    self.plc_step_in_progress.discard(step)

    def run_plc_capture(self, step, pairs, cycle_id):
        with self.queue_put_lock:
            self.queue_put_count_step = 0
            self.queue_put_count_failed = 0
        futures = self.capture_plc_step(pairs, cycle_id)
        for future in futures:
            future.result()
        with self.queue_put_lock:
            failed = self.queue_put_count_failed
        if failed > 0:
            MAIN_LOG.error("Capture missing: cycle=%s, step=%s, failed=%s/%s; affected units will report ERROR",
                           cycle_id, step, failed, len(pairs))

    def register_capture_error(self, sk, reason, cycle_id):
        with self.plc_lock, self.cycle_state_lock:
            if self.cycle_id != cycle_id or self.plc_cycle_aborted:
                return
            for point in self.cycle_unit_configuration.points_cfg[sk]:
                self.cycle_point_errors[self._point_key(sk, point["POINT"])] = reason
            if sk in self.cycle_seg_checks:
                self.cycle_seg_results[sk] = {"units": {}, "error": f"SEG {sk}: {reason}"}
        MAIN_LOG.error("Capture/processing failed: cycle=%s, group=%s, reason=%s", cycle_id, sk, reason)

    def capture_plc_step(self, pairs, cycle_id):
        # This boundary is after the settling delay. Accept only reads begun later.
        fresh_after = time.monotonic()
        now = time.time()
        futures = []
        for cn, vt in pairs:
            try:
                cam = int(CameraKey.cam_token(cn))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid camera name: cycle={cycle_id}, camera={cn!r}, VT={vt}") from exc
            if cam in self.capture_activity:
                self.capture_activity[cam] = now + SystemConfig.CAMERA_ACTIVE_WINDOW
            sk = f"CAM{cam}_VT{vt}"
            futures.append(self.track_runtime_future(self.executor_capture.submit(
                self.capture_and_process, cam, vt, sk, fresh_after, cycle_id)))
        return futures

    def capture_and_process(self, cam, vitri, sk, fresh_after, cycle_id):
        try:
            cached = None
            timeout = SystemConfig.CAPTURE_FRAME_RETRIES * SystemConfig.CAPTURE_FRAME_RETRY_SLEEP
            deadline = time.monotonic() + timeout
            with self.frame_condition:
                while True:
                    if self.plc_cycle_aborted or self.cycle_id != cycle_id or not self.camera_running:
                        return
                    candidate = self.latest_frames.get(cam)
                    read_started = self.latest_frame_read_started.get(cam, 0.0)
                    if candidate is not None and read_started > fresh_after:
                        cached = candidate
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self.frame_condition.wait(timeout=remaining)

            with self.plc_lock:
                if self.plc_cycle_aborted or self.cycle_id != cycle_id or not self.camera_running:
                    return
                if cached is None:
                    reason = (f"No fresh frame from CAM{cam} ({sk}) after {timeout}s; "
                              f"camera_error={self.camera_last_error.get(cam)}")
                    print(f"ERROR: {reason}")
                    self.register_capture_error(sk, reason, cycle_id)
                    with self.queue_put_lock:
                        self.queue_put_count_step += 1
                        self.queue_put_count_failed += 1
                    return
                frame = cached  # chỉ đọc từ đây: không ai ghi lên frame gốc
                with self.allow_put_lock:
                    allow = self.allow_put
                with self.queue_put_lock:
                    self.queue_put_count_step += 1
                    if not allow:
                        self.queue_put_count_failed += 1
                        return
                self.enqueue_cycle_frame(frame, cam, vitri, sk, cycle_id)
        except Exception:
            self.register_capture_error(sk, traceback.format_exc(), cycle_id)
            with self.plc_lock, self.queue_put_lock:
                if self.cycle_id == cycle_id and not self.plc_cycle_aborted:
                    self.queue_put_count_step += 1
                    self.queue_put_count_failed += 1
            MAIN_LOG.error("capture_and_process exception", exc_info=True)

    def enqueue_cycle_frame(self, frame, cam, vitri, sk, cycle_id):
        self.cycle_source_frames[sk] = frame
        self.queue_xl_anh.put((frame, cam, vitri, sk, cycle_id))

    def assess_cycle_units(self):
        assessment = self._evaluate_cycle_points()
        for unit, state in self.cycle_units.items():
            if state.save_status != "PENDING":
                continue
            state.presence = assessment["presence"][unit]
            state.result = assessment["units"][unit]
            state.errors.extend(assessment["errors"].get(unit, ()))
            state.ng_points = tuple(key for key in assessment["ng_points"]
                                    if self.cycle_unit_configuration.point_units[key] == unit)
            state.seg_ng_checks = tuple(assessment["seg_ng_checks"].get(unit, ()))
            if state.presence == "ABSENT":
                state.save_status = "SKIPPED"
                if state.barcode_value:
                    MAIN_LOG.warning("Barcode at absent unit: cycle=%s, UNIT_ID=%r, barcode=%r",
                                     state.cycle_id, unit, state.barcode_value)
            elif state.errors:
                state.result = "ERROR"
            elif state.barcode_status == "MISSING":
                auto_barcode = SystemConfig.AUTO_BARCODE_PM if self.cycle_pm_mode else SystemConfig.AUTO_BARCODE_RUN
                if not auto_barcode:
                    state.result = "NG"
                    reason = (
                        f"Không đọc được barcode và AUTO_BARCODE bị tắt: recipe={self.cycle_recipe_name!r}, "
                        f"GROUP={self.recipe.current_plc_program}, cycle={state.cycle_id}, "
                        f"UNIT_ID={unit!r}, PM={self.cycle_pm_mode}, config={state.barcode_camera!r}, "
                        f"timeout={SystemConfig.BARCODE_TIMEOUT_SECONDS:g}s")
                    MAIN_LOG.error(reason)
                    self.ui_queue.put({"type": "inspection_error", "text": reason})
            self.queue_unit_status(state)

    def unit_artifact_name(self, state):
        ordinal = list(self.cycle_units).index(state.unit_id) + 1
        return (f"{state.cycle_id}_U{ordinal}_C{state.check_no or 'PM'}_"
                f"{self._safe_filename_part(state.record_barcode, 50)}_"
                f"{self._safe_filename_part(UnitConfiguration.unit_label(state.unit_id), 20)}")

    def finalize_unit(self, state):
        if state.save_status != "PENDING":
            return
        if state.presence != "PRESENT":
            state.save_status = "ERROR" if state.presence == "ERROR" else "SKIPPED"
            self.queue_unit_status(state)
            return
        state.save_status = "SAVING"
        try:
            if state.record_barcode is None:
                if state.barcode_value is not None:
                    state.record_barcode = state.barcode_value
                else:
                    auto_barcode = SystemConfig.AUTO_BARCODE_PM if self.cycle_pm_mode else SystemConfig.AUTO_BARCODE_RUN
                    prefix = "AUTO" if (state.barcode_status == "DISABLED"
                                        or (state.barcode_status == "MISSING" and auto_barcode)) else "NO_BARCODE"
                    # NO_BARCODE only identifies the saved record; it does not allow a missing barcode to pass.
                    state.record_barcode = (f"{prefix}_{self.generate_cycle_barcode()}_"
                                            f"{UnitConfiguration.unit_label(state.unit_id)}")
            if not self.cycle_pm_mode and state.check_no is None:
                state.check_no = create_inspection_check(state.record_barcode, self.cycle_recipe_name)
            self.queue_unit_status(state)
            try:
                self.save_unit_artifacts(state)
            except ImageSaveError as exc:
                # Lỗi ghi ảnh chỉ cảnh báo; kết quả kiểm tra của cụm được giữ nguyên.
                MAIN_LOG.warning(
                    "Không lưu được ảnh, giữ nguyên kết quả cụm: cycle=%s, UNIT_ID=%r, "
                    "barcode=%r, check_no=%s, result=%s: %s",
                    state.cycle_id, state.unit_id, state.record_barcode,
                    state.check_no, state.result, exc)
            if self.plc_cycle_aborted and state.result != "ERROR":
                state.result = "ERROR"
                state.errors.append("Cycle aborted before the result was saved")
            if not self.cycle_pm_mode:
                update_final_status(state.record_barcode, state.result, state.check_no,
                                    state.ng_points, state.image_path, state.saved_frames)
            state.save_status = "PM" if self.cycle_pm_mode else "SAVED"
            if not self.cycle_pm_mode and not state.counted and state.result in ("OK", "NG"):
                counts = self.ghifile(self.cycle_recipe_name, int(state.result == "OK"), int(state.result == "NG"))
                state.counted = True
                self.qty_ok, self.qty_ng, self.qty_all = counts["ok"], counts["ng"], counts["all"]
            MAIN_LOG.info("Unit finalized: cycle=%s, UNIT_ID=%r, barcode=%r, check_no=%s, result=%s, saved=%s",
                          state.cycle_id, state.unit_id, state.record_barcode, state.check_no,
                          state.result, state.save_status)
        except Exception as exc:
            error = (f"Không lưu được cụm: cycle={state.cycle_id}, UNIT_ID={state.unit_id!r}, "
                     f"barcode={state.record_barcode!r}, check_no={state.check_no!r}: {exc}")
            MAIN_LOG.exception(error)
            # A committed quality result must not be overwritten if only the counter write failed.
            committed = state.save_status == "SAVED"
            state.save_status = "ERROR"
            state.errors.append(error)
            if not committed:
                state.result = "ERROR"
                if not self.cycle_pm_mode and state.check_no is not None:
                    try:
                        update_final_status(state.record_barcode, "ERROR", state.check_no, state.ng_points)
                    except Exception as db_error:
                        state.errors.append(f"Cannot mark failed check ERROR: {db_error}")
                        MAIN_LOG.exception("Unit error status write failed: cycle=%s, UNIT_ID=%r, check_no=%s",
                                           state.cycle_id, state.unit_id, state.check_no)
        self.queue_unit_status(state)

    def fail_plc_cycle(self, reason, *, display_result="CYCLE ERROR", cycle_id=None):
        with self.plc_lock:
            if (not self.plc_cycle_active or self.plc_cycle_aborted
                    or (cycle_id is not None and self.cycle_id != cycle_id)):
                return
            cycle_id = self.cycle_id
            self.plc_cycle_aborted = True
        MAIN_LOG.error("Cycle failed: cycle=%s, reason=%s", cycle_id, reason)
        self.stop_cycle_runtime()
        if reason != "PLC_RESET" or SystemConfig.PLC_SEND_NG_ON_D9:
            self.write_plc_result(SystemConfig.PLC_RESULT_NG)
        else:
            MAIN_LOG.info("PLC_RESET: cycle=%s, skip D3=2 because PLC_SEND_NG_ON_D9=False", cycle_id)
            with self.timer_lock:
                if self.stop:
                    self.dem = time.monotonic() - self.timer_started_at
                    self.stop = False
        # Finish and abort serialize persistence without holding plc_lock during image/DB I/O.
        with self.cycle_finish_lock:
            try:
                if self.cycle_id != cycle_id:
                    return
                if self.cycle_unit_configuration is not None:
                    self.assess_cycle_units()
                    for state in self.cycle_units.values():
                        if state.save_status != "PENDING":
                            continue
                        state.errors.append(str(reason))
                        state.result = "ERROR"
                        if state.barcode_status in ("PENDING", "READING"):
                            state.barcode_status = "MISSING"
                        self.finalize_unit(state)
            except Exception:
                MAIN_LOG.exception("Failed to finalize aborted cycle=%s, reason=%s", cycle_id, reason)
                self.ui_queue.put({"type": "inspection_error", "text": traceback.format_exc()})
            finally:
                self.ui_queue.put({"type": "inspection_error", "text": str(reason)})
                self.ui_queue.put({"type": "final_result", "result": display_result,
                                   "cycle_id": cycle_id,
                                   "units": {unit: state.result for unit, state in self.cycle_units.items()}})
                self.ui_queue.put({"type": "counter", "ok": self.qty_ok, "ng": self.qty_ng, "all": self.qty_all})
                self.ui_queue.put({"type": "statistics_refresh_summary"})
                with self.plc_lock:
                    if self.cycle_id == cycle_id:
                        self.reset_plc_cycle_locked()

    def reset_plc_cycle_locked(self):
        self.plc_cycle_active = False
        self.plc_steps_captured.clear()
        self.plc_step_in_progress.clear()
        self.plc_next_step_index = 0
        self.cycle_recipe_name = None
        self.cycle_pm_mode = False
        self.cycle_steps_snapshot = {}
        self.cycle_step_delays = {}
        self.cycle_units = {}
        self.cycle_source_frames = {}
        with self.cycle_state_lock:
            self.cycle_expected_points = set()
            self.cycle_completed_points = set()
            self.cycle_point_errors = {}
            self.cycle_point_results = {}
            self.cycle_segmentation = None
            self.cycle_seg_checks = {}
            self.cycle_seg_results = {}
            self.cycle_unit_configuration = None
            self.cycle_assessment = None
            self.cycle_render_frames = {}
        self.cycle_id = None
        with self.futures_lock:
            self.process_futures = [future for future in self.process_futures if not future.done()]
            self.runtime_futures = [future for future in self.runtime_futures if not future.done()]
        self.cycle_idle_event.set()
        self.ui_queue.put({"type": "result_step", "step": 0})

    def stop_cycle_runtime(self):
        with self.allow_put_lock:
            self.allow_put = False
        with self.frame_condition:
            self.frame_condition.notify_all()
        # Keep running futures visible until they finish, so a recipe cannot change beneath them.
        while True:
            try:
                self.queue_xl_anh.get_nowait()
            except Empty:
                break
        self.ui_queue.put({"type": "stop_cycle"})

    # ================= FINISH CYCLE =================
    def finish_one_cycle(self, cycle_id):
        with self.cycle_finish_lock:
            return self._finish_one_cycle(cycle_id)

    def _finish_one_cycle(self, cycle_id):
        try:
            with self.plc_lock:
                if (not self.plc_cycle_active or self.plc_cycle_aborted
                        or self.cycle_id != cycle_id):
                    return "CYCLE ERROR"
                self.xl_queue()
                with self.futures_lock:
                    futures = list(self.process_futures)
            deadline = time.monotonic() + SystemConfig.AI_BATCH_TOTAL_TIMEOUT * max(1, len(futures) // 4)
            if self.cycle_segmentation is not None:
                deadline += sum(self.cycle_segmentation.model_configs[check["MODEL_KEY"]]["TIMEOUT_SECONDS"]
                                for check in self.cycle_seg_checks.values()
                                if any(region["ENABLE"] for region in check["REGIONS"]))
            for future in futures:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Cycle {cycle_id}: processing timed out")
                future.result(timeout=remaining)
            with self.plc_lock:
                if self.plc_cycle_aborted or self.cycle_id != cycle_id:
                    return "CYCLE ERROR"
                self.assess_cycle_units()
            for state in self.cycle_units.values():
                with self.plc_lock:
                    if self.plc_cycle_aborted or self.cycle_id != cycle_id:
                        return "CYCLE ERROR"
                self.finalize_unit(state)
            with self.plc_lock:
                if self.plc_cycle_aborted or self.cycle_id != cycle_id:
                    return "CYCLE ERROR"
                self.render_cycle_results(cycle_id)
                states = list(self.cycle_units.values())
                empty = all(state.presence == "ABSENT" for state in states)
                has_errors = any(state.errors or state.result == "ERROR" or state.save_status == "ERROR"
                                 for state in states if state.presence != "ABSENT")
                result = "NG" if empty or has_errors or any(state.result == "NG" for state in states) else "OK"
                if empty:
                    MAIN_LOG.info("EMPTY_TRAY: cycle=%s; no counters updated", cycle_id)
                errors = [f"{UnitConfiguration.unit_label(state.unit_id)}: {error}"
                          for state in states if state.presence != "ABSENT" for error in state.errors]
                if errors:
                    self.ui_queue.put({"type": "inspection_error", "text": "\n".join(errors)})
                if self.history_ng_frames:
                    grid, roi_views = self.build_ng_grid(self.get_run_ng_frames())
                    self.ui_queue.put({"type": "ng_grid", "frame": grid, "roi_views": roi_views})
                self.ui_queue.put({"type": "final_result", "result": result,
                                   "pm_mode": self.cycle_pm_mode,
                                   "cycle_id": cycle_id,
                                   "units": {state.unit_id: state.result for state in states}})
                self.ui_queue.put({"type": "counter", "ok": self.qty_ok, "ng": self.qty_ng, "all": self.qty_all})
                self.ui_queue.put({"type": "statistics_refresh_summary"})
                with self.allow_put_lock:
                    self.allow_put = False
                with self.futures_lock:
                    self.process_futures.clear()
                self.reset_plc_cycle_locked()
                self.write_plc_result(SystemConfig.PLC_RESULT_OK if result == "OK" else SystemConfig.PLC_RESULT_NG)
            return result
        except Exception as exc:
            MAIN_LOG.exception("Finish cycle failed: cycle=%s", cycle_id)
            self.fail_plc_cycle(f"Finish cycle lỗi: {exc}", cycle_id=cycle_id)
            return "CYCLE ERROR"

    def xl_queue(self):
        while True:
            try:
                args = self.queue_xl_anh.get_nowait()
            except Empty:
                break
            try:
                fut = self.executor.submit(self.process_image, *args)
                with self.futures_lock:
                    self.process_futures.append(fut)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Cannot schedule inspection: cycle={self.cycle_id}, args={args[1:]}: {exc}") from exc

    # ================= IMAGE PROCESSING =================
    def draw_orb_zones(self, img, zones, cam):
        for z in zones:
            x, y, w, h = z["xywh"]
            dx, dy = z.get("dxdy", (0.0, 0.0))
            color = (0, 255, 255) if abs(dx) < 1 and abs(dy) < 1 else (255, 255, 0)
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
            cv2.putText(img, f"CAM{cam} dx={dx:.1f}, dy={dy:.1f}",
                        (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        color, 1, cv2.LINE_AA)

    def _prepare_point_crop(self, frame, cam, vitri, point, zones, sk):
        pid = point.get("POINT", "?")
        nbd = SystemConfig.point_box(point)
        _, _, roi_width, roi_height = nbd
        cx = point["X"] + roi_width / 2
        cy = point["Y"] + roi_height / 2
        dx, dy = 0.0, 0.0
        for z in zones:
            zx, zy, zw, zh = z["xywh"]
            if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                dx, dy = z.get("dxdy", (0.0, 0.0))
                break
        else:
            if len(zones) == 1:
                dx, dy = zones[0].get("dxdy", (0.0, 0.0))
        h, w = frame.shape[:2]
        if roi_width > w or roi_height > h:
            raise ValueError(
                f"ROI {sk}:D{pid} ({roi_width}x{roi_height}) exceeds frame dimensions ({w}x{h}); point={point!r}"
            )
        nx = int(point["X"] + dx)
        ny = int(point["Y"] + dy)
        nx = max(0, min(nx, w - roi_width))
        ny = max(0, min(ny, h - roi_height))
        nbox = (nx, ny, roi_width, roi_height)
        ci = frame[ny:ny + roi_height, nx:nx + roi_width]  # view; cv2.resize bên dưới tạo mảng mới
        if ci.size == 0:
            raise RuntimeError("EMPTY_CROP")
        ci224 = cv2.resize(ci, (224, 224))
        model = self.recipe.select_model_for_point(cam, vitri, pid)
        if model is None:
            raise RuntimeError(f"MODEL_NOT_FOUND:{sk}:D{pid}")
        return ci224, nbox, model, nbd

    @staticmethod
    def _predict(model, images):
        """Chạy model ONNX (OnnxBackend) trên danh sách ảnh BGR, qua _infer_lock. Trả về probs [N, số lớp].

        Log thời gian: chờ lock (model đang bận với luồng khác) và infer (tiền xử lý + chạy model).
        """
        wait_started = time.perf_counter()
        with model._infer_lock:
            infer_started = time.perf_counter()
            probs = model.predict_batch(images)
            infer_ms = (time.perf_counter() - infer_started) * 1000
        wait_ms = (infer_started - wait_started) * 1000
        MAIN_LOG.info("AI infer %s: %d ảnh, %.1f ms (%.1f ms/ảnh), chờ lock %.1f ms, %s",
                      model.model_name, len(images), infer_ms, infer_ms / len(images), wait_ms,
                      model.sess.get_providers()[0])
        if probs.shape != (len(images), len(model.names)):
            raise RuntimeError(f"AI_PROBS_SHAPE:{probs.shape} for {len(images)} images, {len(model.names)} classes")
        if not np.isfinite(probs).all():
            raise RuntimeError(f"AI_PROBS_NONFINITE:{model.model_name}")
        return probs

    @staticmethod
    def _top_class(model, probs):
        """Kết quả phân loại của một ảnh từ một hàng probs."""
        cls = int(np.argmax(probs))
        return model.names[cls], round(float(probs[cls]), 4)

    def process_single_point(self, frame, cam, vitri, point, zones, sk, mcid):
        pid = point.get("POINT", "?")
        nbd = SystemConfig.point_box(point)
        if mcid is None or mcid != self.cycle_id or self.plc_cycle_aborted:
            return (point, None, "ERROR:NO_ACTIVE_CYCLE", 0.0,
                    vitri, nbd, "error", "no active cycle")
        try:
            with self.counter_lock:
                self.pointcheck += 1
                cp = self.pointcheck
            te = max(1, len(self.cycle_expected_points) or self.total_points)
            self.ui_queue.put({"type": "progress", "current": cp, "total": te, "cycle_id": mcid})
            ci224, nbox, model, _ = self._prepare_point_crop(frame, cam, vitri, point, zones, sk)
            probs = self._predict(model, [ci224])
            _name, _prob = self._top_class(model, probs[0])
            if self.cycle_id != mcid:
                return (point, None, "ERROR:CYCLE_CHANGED", 0.0,
                        vitri, nbox, "error", "cycle changed")
            return (point, ci224, _name, _prob, vitri, nbox, "cls", None)
        except Exception as exc:
            et = type(exc).__name__
            em = str(exc)
            return (point, None, f"ERROR:{et}:{em}", 0.0, vitri, nbd, "error", em)

    def _run_batch_group_inference(self, model, items, cam, vitri, mcid):
        MB = SystemConfig.AI_MAX_BATCH_SIZE
        out = {}
        if len(items) > MB:
            for i in range(0, len(items), MB):
                si = items[i:i + MB]
                sr = self._run_batch_group_inference(model, si, cam, vitri, mcid)
                out.update(sr)
            return out
        crops = [it["crop_224"] for it in items]
        try:
            probs = self._predict(model, crops)
            for it, row in zip(items, probs):
                pt = it["point"]
                pid = pt.get("POINT", "?")
                c224 = it["crop_224"]
                nb = it["newbox"]
                _name, _prob = self._top_class(model, row)
                if self.cycle_id != mcid:
                    out[it["idx"]] = (pt, None, "ERROR:CYCLE_CHANGED", 0.0,
                                      vitri, nb, "error", "cycle changed")
                else:
                    out[it["idx"]] = (pt, c224, _name, _prob, vitri, nb, "cls", None)
            return out
        except Exception as bexc:
            print(f"WARN: Batch inference failed; using single-item inference: {bexc}")
            for it in items:
                pt = it["point"]
                pid = pt.get("POINT", "?")
                c224 = it["crop_224"]
                nb = it["newbox"]
                try:
                    r = self._predict(model, [c224])
                    _name, _prob = self._top_class(model, r[0])
                    out[it["idx"]] = (pt, c224, _name, _prob, vitri, nb, "cls", None)
                except Exception as se:
                    et = type(se).__name__
                    em = str(se)
                    out[it["idx"]] = (pt, None, f"ERROR:{et}:{em}", 0.0,
                                      vitri, nb, "error", em)
            return out

    def draw_result_on_frame(self, frame, point, _name, _prop, newbox, mt):
        xn, yn, width, height = newbox
        is_ok = self._is_point_ok(point, _name, _prop, mt)
        if is_ok:
            color = (0, 255, 0)
            cv2.rectangle(frame, (xn, yn), (xn + width, yn + height), color, 5)
            cv2.putText(frame, f"D_{point['POINT']}", (xn, yn - 10),
                        cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
            return False
        else:
            color = (0, 0, 255)
            cv2.rectangle(frame, (xn, yn), (xn + width, yn + height), color, 5)
            cv2.putText(frame, f"D_{point['POINT']}", (xn, yn - 10),
                        cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
            return True

    def process_image(self, frame, cam, vitri, sk, mcid):
        try:
            self.process_camera_points(frame, cam, vitri, sk, mcid)
        except Exception:
            self.register_capture_error(sk, traceback.format_exc(), mcid)
        self.process_frame_segmentation(frame, sk, mcid)

    def process_frame_segmentation(self, frame, sk, cycle_id):
        with self.cycle_state_lock:
            if self.cycle_id != cycle_id or self.plc_cycle_aborted or sk not in self.cycle_seg_checks:
                return
            inspector = self.cycle_segmentation
            check = self.cycle_seg_checks[sk]
            steps = [step for step, pairs in self.cycle_steps_snapshot.items()
                     if any(CameraKey.point_group_key(cam, vt) == sk for cam, vt in pairs)]
        settings = inspector.model_configs[check["MODEL_KEY"]]
        context = (f"recipe={inspector.context!r}, cycle={cycle_id}, step={steps!r}, CAM/VT={sk}, "
                   f"frame={frame.shape!r}, check={check!r}, model_config={settings!r}")
        future = None
        try:
            if any(region["ENABLE"] for region in check["REGIONS"]):
                future = self.track_runtime_future(self.executor_ai.submit(inspector.inspect, frame, sk))
                result = future.result(timeout=settings["TIMEOUT_SECONDS"])
            else:
                result = inspector.inspect(frame, sk)
        except Exception as exc:
            if future is not None:
                future.cancel()
            result = {"units": {}, "error": f"SEG failed: {context}: {type(exc).__name__}: {exc}"}
            MAIN_LOG.exception(result["error"])
        with self.cycle_state_lock:
            if self.cycle_id != cycle_id or self.plc_cycle_aborted:
                return
            # Capture/CLS errors already registered for this group must remain visible.
            existing = self.cycle_seg_results.get(sk)
            if existing and existing["error"]:
                result["error"] = existing["error"] + (f"; {result['error']}" if result["error"] else "")
            self.cycle_seg_results[sk] = result
        for unit, detail in result["units"].items():
            MAIN_LOG.info("SEG result: %s, UNIT_ID=%r, ng_count=%s, errors=%r, objects=%r",
                          context, unit, detail["ng_count"], detail["errors"],
                          [{key: obj[key] for key in ("instance_id", "class", "confidence", "scores")}
                           for obj in detail["objects"]])

    def process_camera_points(self, frame, cam, vitri, sk, mcid):
        with self.plc_lock:
            if mcid != self.cycle_id or self.plc_cycle_aborted:
                return
            points_cfg = self.cycle_unit_configuration.points_cfg
        pf = frame.copy()
        zones = []
        if self.recipe.orb_rois.get(sk):
            gn = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            zones = self.recipe.compute_orb_dxdy(sk, gn)
        self.draw_orb_zones(pf, zones, cam)
        toado = points_cfg.get(sk, [])
        lres = [None] * len(toado)

        if SystemConfig.ENABLE_BATCH_INFERENCE and toado:
            mb = {}
            for idx, pt in enumerate(toado):
                nbd = SystemConfig.point_box(pt)
                try:
                    with self.counter_lock:
                        self.pointcheck += 1
                        cp = self.pointcheck
                    te = max(1, len(self.cycle_expected_points) or self.total_points)
                    self.ui_queue.put({"type": "progress", "current": cp, "total": te, "cycle_id": mcid})
                    c224, nb, model, _ = self._prepare_point_crop(frame, cam, vitri, pt, zones, sk)
                    mid = id(model)
                    if mid not in mb:
                        mb[mid] = (model, [])
                    mb[mid][1].append({"idx": idx, "point": pt,
                                       "crop_224": c224, "newbox": nb})
                except Exception as exc:
                    et = type(exc).__name__
                    em = str(exc)
                    lres[idx] = (pt, None, f"ERROR:{et}:{em}", 0.0,
                                 vitri, nbd, "error", em)
            bfuts = []
            for _, (model, items) in mb.items():
                fut = self.track_runtime_future(self.executor_ai.submit(self._run_batch_group_inference,
                                                                        model, items, cam, vitri, mcid))
                nsb = (len(items) + SystemConfig.AI_MAX_BATCH_SIZE - 1) // SystemConfig.AI_MAX_BATCH_SIZE
                bto = SystemConfig.AI_POINT_TIMEOUT_SECONDS * max(1, nsb)
                bfuts.append((fut, items, bto))
            for fut, items, bto in bfuts:
                try:
                    gr = fut.result(timeout=bto)
                    for ii, rt in gr.items():
                        lres[ii] = rt
                except FuturesTimeoutError:
                    for it in items:
                        pt = it["point"]
                        lres[it["idx"]] = (pt, None, "ERROR:AI_BATCH_TIMEOUT", 0.0,
                                           vitri, it["newbox"], "error",
                                           f"batch timeout {bto:.1f}s")
                except Exception as exc:
                    for it in items:
                        pt = it["point"]
                        lres[it["idx"]] = (pt, None, f"ERROR:AI_BATCH_EXC:{exc}", 0.0,
                                           vitri, it["newbox"], "error", str(exc))
            for idx, pt in enumerate(toado):
                pid = pt.get("POINT", "?")
                pk = self._point_key(sk, pid)
                self._register_point_result(pk, lres[idx], cycle_id=mcid)
        else:
            futs = []
            for pt in toado:
                fut = self.track_runtime_future(self.executor_ai.submit(self.process_single_point,
                                                                        frame, cam, vitri, pt, zones, sk, mcid))
                futs.append((fut, pt))
            for idx, (fut, pt) in enumerate(futs):
                pid = pt.get("POINT", "?")
                pk = self._point_key(sk, pid)
                try:
                    r = fut.result(timeout=SystemConfig.AI_POINT_TIMEOUT_SECONDS)
                except FuturesTimeoutError:
                    r = (pt, None, "ERROR:AI_TIMEOUT", 0.0, vitri,
                         SystemConfig.point_box(pt), "error", "timeout")
                except Exception as exc:
                    r = (pt, None, f"ERROR:AI_EXECUTOR:{exc}", 0.0, vitri,
                         SystemConfig.point_box(pt), "error", str(exc))
                lres[idx] = r
                self._register_point_result(pk, r, cycle_id=mcid)

        with self.plc_lock, self.cycle_state_lock:
            if self.cycle_id != mcid or self.plc_cycle_aborted:
                return
            self.cycle_render_frames[sk] = (pf.copy(), lres, cam, vitri)
            cv2.putText(pf, f"CAM {cam} VT{vitri}.", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            with self.logical_frames_lock:
                self.logical_frames[sk] = pf.copy()
                self.logical_roi_views[sk] = {"frame": pf, "rois": [], "bounds": (0, 0, pf.shape[1], pf.shape[0])}
            self.ui_queue.put({"type": "image", "frame": pf, "roi_views": [], "cycle_id": mcid})

    def render_segmentation(self, frame, sk, unit_filter):
        check = self.cycle_seg_checks.get(sk)
        if check is None:
            return []
        result = self.cycle_seg_results.get(sk)
        rois = []
        rendered_objects = set()
        region_units = sorted({region["UNIT_ID"] for region in check["REGIONS"]},
                              key=UnitConfiguration.unit_sort_key)
        for unit in region_units:
            if unit_filter is not None and unit != unit_filter:
                continue
            presence = self.cycle_assessment["presence"][unit]
            if presence == "ABSENT":
                continue
            detail = result["units"].get(unit) if result else None
            error = (presence == "ERROR" or result is None or bool(result["error"])
                     or detail is None or bool(detail["errors"]))
            count = detail["ng_count"] if detail else None
            status = "ERROR" if error else ("NG" if count else "OK")
            color = (0, 165, 255) if error else ((0, 0, 255) if count else (0, 200, 0))
            for region in check["REGIONS"]:
                if region["UNIT_ID"] != unit:
                    continue
                region_status = status if region["ENABLE"] else "OK (DISABLED)"
                region_count = count if region["ENABLE"] else 0
                region_color = color if region["ENABLE"] else (0, 200, 0)
                x, y, w, h = (region[field] for field in ("X", "Y", "W", "H"))
                cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), region_color, 2)
                cv2.putText(frame,
                            f"SEG {unit} {region['REGION_ID']} {region_status} n={region_count if region_count is not None else '?'}",
                            (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, region_color, 2)
                if error and region["ENABLE"]:
                    rois.append({"box": (x, y, w, h), "manual_ok": False, "read_only": True})
            if detail is None:
                continue
            for obj in detail["objects"]:
                token = obj["instance_id"]
                if token in rendered_objects:
                    continue
                rendered_objects.add(token)
                x, y, w, h = obj["box"]
                mask = obj["mask"]
                patch = frame[y:y + h, x:x + w]
                tint = np.empty_like(patch)
                tint[:] = color
                blended = cv2.addWeighted(patch, 0.55, tint, 0.45, 0)
                patch[mask] = blended[mask]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = unit if obj["assigned"] else "AMBIGUOUS"
                cv2.putText(frame, f"{label} {obj['class']} {obj['confidence']:.2f}",
                            (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                rois.append({"box": obj["box"], "manual_ok": False, "read_only": True})
        return rois

    def render_points(self, frame, results, cam, vitri, sk, unit_filter=None):
        ng_rois = []
        for result in results:
            if result is None:
                continue
            point, crop, name, probability, _, box, model_type, error = result
            key = self._point_key(sk, point["POINT"])
            status = self.cycle_assessment["points"][key]
            if status in ("SKIPPED", "ABSENT", "PRESENT"):
                x, y, width, height = box
                color = (0, 255, 0) if status == "PRESENT" else (160, 160, 160)
                label = "EMPTY" if status == "ABSENT" else status
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 3)
                cv2.putText(frame, f"D{point['POINT']} {label}", (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                continue
            self.draw_result_on_frame(frame, point, name, probability, box,
                                      "error" if status == "ERROR" else model_type)
            if status in ("NG", "ERROR"):
                ng_rois.append({"box": box, "point": point["POINT"], "manual_ok": False})
        ng_rois.extend(self.render_segmentation(frame, sk, unit_filter))
        cv2.putText(frame, f"CAM {cam} VT{vitri}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        height, width = frame.shape[:2]
        return {"frame": frame, "rois": ng_rois, "bounds": (0, 0, width, height)}

    def save_unit_artifacts(self, state):
        artifact_name = self.unit_artifact_name(state)
        configuration = self.cycle_unit_configuration
        shift, production_date, _ = self._get_shift_and_date()
        history_dir = self._body_history_directory(self.cycle_recipe_name, production_date, shift)
        for sk, raw_frame in sorted(self.cycle_source_frames.items()):
            points = [point for point in configuration.points_cfg[sk]
                      if configuration.point_units[self._point_key(sk, point["POINT"])] == state.unit_id]
            seg_check = self.cycle_seg_checks.get(sk)
            has_seg = seg_check is not None and any(region["UNIT_ID"] == state.unit_id
                                                    for region in seg_check["REGIONS"])
            if not points and not has_seg:
                continue
            camera, position = sk.split("_VT")
            cam, vitri = int(camera[3:]), int(position)
            rendered = self.cycle_render_frames.get(sk)
            results = ([result for result in rendered[1] if result is not None
                        and configuration.point_units[self._point_key(sk, result[0]["POINT"])] == state.unit_id]
                       if rendered else [])
            frame = (rendered[0] if rendered else raw_frame).copy()
            view = self.render_points(frame, results, cam, vitri, sk, unit_filter=state.unit_id)
            label = f"{UnitConfiguration.unit_label(state.unit_id)} {sk}"
            if view["rois"]:
                state.frames.append((label, frame, view))
                with self.ng_frames_lock:
                    self.history_ng_frames.append((label, frame, view))
            futures = []
            history_future = None
            errors = []
            try:
                futures.append(self._submit_save(self.save_picture, cam, raw_frame, vitri, artifact_name))
                for result in results:
                    point, crop, name, probability, _, _, _, _ = result
                    if crop is None:
                        continue
                    futures.append(self._submit_save(self.save_crop_all, cam, crop, vitri,
                                                     point["POINT"], name, probability, artifact_name))
                    key = self._point_key(sk, point["POINT"])
                    if self.cycle_assessment["points"][key] in ("NG", "ERROR"):
                        futures.append(self._submit_save(self.save_crop_ng, cam, crop, vitri,
                                                         point["POINT"], name, probability, artifact_name))
                if view["rois"]:
                    if self.cycle_pm_mode:
                        futures.append(self._submit_save(self.save_picture_ng, cam, frame, vitri, artifact_name))
                    else:
                        history_future = self._submit_save(self.save_history_camera_image, frame, cam, vitri,
                                                           artifact_name, history_dir, len(state.frames))
                        futures.append(history_future)
            except Exception as exc:
                errors.append(f"Schedule image saves for {label}: {exc}")
            # Always drain submitted saves, including when scheduling another save failed.
            for future in futures:
                try:
                    saved = future.result()
                    if future is history_future:
                        state.saved_frames.append(saved)
                except Exception as exc:
                    errors.append(f"Save images for {label}: {exc}")
            if errors:
                raise ImageSaveError("; ".join(errors))
        if state.frames and not self.cycle_pm_mode:
            frames = {label: (frame, view) for label, frame, view in state.frames}
            grid, _ = self.build_ng_grid(frames)
            try:
                state.image_path = self.save_body_history_image(artifact_name, self.cycle_recipe_name, grid)
            except Exception as exc:
                raise ImageSaveError(f"Save NG history image: {exc}") from exc

    def render_cycle_results(self, cycle_id):
        for sk, raw_frame in sorted(self.cycle_source_frames.items()):
            if self.cycle_id != cycle_id or self.plc_cycle_aborted:
                return
            rendered = self.cycle_render_frames.get(sk)
            camera, position = sk.split("_VT")
            cam, vitri = int(camera[3:]), int(position)
            frame, results = (rendered[0].copy(), rendered[1]) if rendered else (raw_frame.copy(), [])
            view = self.render_points(frame, results, cam, vitri, sk)
            with self.logical_frames_lock:
                self.logical_frames[sk] = frame
                self.logical_roi_views[sk] = view
            if view["rois"]:
                with self.cycle_state_lock:
                    self.ng_cams.append(sk)
                self.ui_queue.put({"type": "button_ng", "attr": sk, "cycle_id": cycle_id})
            self.ui_queue.put({"type": "image", "frame": frame, "roi_views": [view], "cycle_id": cycle_id})

    def _label_cell(self, img, text):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(img, (4, 4), (tw + 16, th + 16), (0, 0, 0), -1)
        cv2.putText(img, text, (8, th + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 255), 2, cv2.LINE_AA)

    def build_ng_grid(self, d):
        if not d:
            return None, []
        W, H = 1000, 528
        cols = 2
        items = sorted(d.items())
        n = len(items)
        if n == 1:
            label, (frame, roi_view) = items[0]
            full = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
            cv2.rectangle(full, (0, 0), (W - 1, H - 1), (0, 0, 255), 4)
            self._label_cell(full, label)
            return full, [dict(roi_view, bounds=(0, 0, W, H))]
        rows = (n + cols - 1) // cols
        cw = W // cols
        grid = np.zeros((H, W, 3), dtype=np.uint8)
        roi_views = []
        for i, (label, (frame, roi_view)) in enumerate(items):
            r, c = divmod(i, cols)
            top, bottom = r * H // rows, (r + 1) * H // rows
            ch = bottom - top
            cell = cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_AREA)
            cv2.rectangle(cell, (0, 0), (cw - 1, ch - 1), (0, 0, 255), 3)
            self._label_cell(cell, label)
            grid[top:bottom, c * cw:(c + 1) * cw] = cell
            roi_views.append(dict(roi_view, bounds=(c * cw, top, cw, ch)))
        return grid, roi_views

    def get_run_ng_frames(self):
        return {f"{label} #{index}": (frame, roi_view)
                for index, (label, frame, roi_view) in enumerate(self.history_ng_frames, 1)}

    def queue_unit_status(self, state):
        barcode = state.record_barcode or state.barcode_value
        self.ui_queue.put({
            "type": "unit_status", "cycle_id": state.cycle_id,
            "unit": state.unit_id, "result": state.result, "barcode": barcode,
        })

    def _h_unit_status(self, data):
        self.widget_result_check.set_unit_status(data["unit"], data["result"], data["barcode"])
        count = len(self.widget_result_check.unit_result_labels)
        self.widget_station_infor.label_5.config(text=f"{count} cụm", fg="blue", font=("Arial", 12))

    def clear_unit_display(self):
        self.display_cycle_id = None
        configuration = self.recipe.unit_configuration
        self.widget_result_check.set_units(configuration.units if configuration is not None else ())

    # ================= UI LOOP + DISPATCH =================
    def _init_ui_handlers(self):
        self._ui_handlers = {
            "progress": lambda d: self.widget_station_infor.label_7.config(
                text=f'{d["current"]}/{d["total"]}', fg="blue"),
            "image": lambda d: self.update_image(d["frame"], d["roi_views"]),
            "counter": self._h_counter,
            "button_ng": self._h_button_ng,
            "final_result": self._h_final_result,
            "result_step": self._h_result_step,
            "ng_grid": self._h_ng_grid,
            "START CHECK": self._h_start_check,
            "unit_status": self._h_unit_status,
            "start_timer": lambda d: self._start_timer_ui(),
            "stop_cycle": self._h_stop_cycle,
            "statistics_refresh_summary": self._h_stats_refresh,
            "inspection_error": self._h_inspection_error,
            "plc_write_failed": self._h_plc_failed,
            "camera_startup_error": self._h_cam_error,
            "camera_rescan": self._h_camera_rescan,
            "plc_program_sent": self._h_plc_program_sent,
            "startup_progress": self._h_startup_progress,
            "recipe_watch": self._h_recipe_watch,
            "startup_ip": self._h_startup_ip,
            "startup_ready": self._h_startup_ready,
            "startup_error": self._h_startup_error,
        }

    def ui_loop(self):
        try:
            while not self.ui_queue.empty():
                try:
                    data = self.ui_queue.get_nowait()
                except Empty:
                    break
                mtype = data.get("type")
                if (mtype != "START CHECK" and "cycle_id" in data
                        and data["cycle_id"] != self.display_cycle_id):
                    continue
                h = self._ui_handlers.get(mtype)
                if not h:
                    continue
                try:
                    h(data)
                except (tk.TclError, AttributeError):
                    pass
                except Exception:
                    print(f"UI error [{mtype}]:")
                    print(traceback.format_exc())
        except Exception as e:
            print("UI loop error:", e)
        if self.camera_running:
            self.after(20, self.ui_loop)

    def _h_counter(self, d):
        if "ok" in d: self.widget_station_infor.label_11.config(text=d["ok"])
        if "ng" in d: self.widget_station_infor.label_12.config(text=d["ng"])
        if "all" in d: self.widget_station_infor.label_13.config(text=d["all"])

    def _h_final_result(self, d):
        if d.get("pm_mode"):
            self.widget_result_check.set_status("FINISH", ResultCheck.RESULT_COLORS["OK"])
        elif "units" in d:
            self.widget_result_check.set_results(d["units"])
        else:
            self.widget_result_check.set_status(d["result"], "red")

    def _h_result_step(self, d):
        s = d["step"]
        t = (len(self.cycle_steps_snapshot) if self.cycle_steps_snapshot
             else len(self.recipe.plc_steps))
        self.widget_result_check.label1.configure(
            text=f"KẾT QUẢ ({s}/{t})" if s else f"KẾT QUẢ (0/{t})")

    def _h_ng_grid(self, d):
        if self.selected_body_history is not None:
            return
        self.widget_result_check.label_image_1.show_frame(d["frame"], roi_views=d["roi_views"])
        self.last_display_mode = "ng_grid"

    def _h_start_check(self, d):
        self.display_cycle_id = d["cycle_id"]
        self.clear_body_history_selection()
        self.widget_result_check.label_image_1.show_text(text="BẮT ĐẦU KIỂM TRA")
        self.widget_result_check.set_units(d["units"])
        self.widget_result_check.set_status("---", "blue")
        self.widget_station_infor.label_5.config(text="ĐANG ĐỌC", fg="blue", font=("Arial", 12))
        self.doimau()

    def _h_button_ng(self, d):
        if self.selected_body_history is None:
            self.widget_button.set_cam_button_color(d["attr"], "violet", "red")

    def _h_stop_cycle(self, d):
        self.widget_result_check.set_status("ĐÃ DỪNG", "orange")

    def _h_stats_refresh(self, d):
        self.load_body_history()
        if (self.statistics_window is not None
                and self.statistics_window.winfo_exists()):
            self.search_statistics()

    def _show_error_message(self, title, text):
        print(title)
        print(text)
        # self.after(0, lambda: messagebox.showerror(title, text, parent=self))

    def _h_inspection_error(self, d):
        self._show_error_message("Lỗi kiểm tra", d.get("text", "Đã xảy ra lỗi khi kiểm tra"))

    def _h_plc_failed(self, d):
        self._show_error_message(
            "Lỗi ghi PLC",
            f"Không thể ghi {d['reg']}={d.get('value')} tới PLC "
            f"{SystemConfig.plc_connection_text()}.\nKiểm tra kết nối PLC.")

    def _h_cam_error(self, d):
        if self.camera_popup_showing:
            return
        self.camera_popup_showing = True
        reasons = d.get("reasons") or {}
        lines = []
        for c in d["cam_ids"]:
            r = reasons.get(c) or self.camera_last_error.get(c) or ""
            lines.append(f" • CAM {c}" + (f": {r}" if r else ""))
        msg = "LỖI CAMERA!"

        def _show(m=msg):
            try:
                messagebox.showerror("Lỗi camera", m, parent=self)
            finally:
                self.camera_popup_showing = False

        self.after(0, _show)

    def _h_plc_program_sent(self, d):
        prog = d.get("prog")
        try:
            self.widget_station_infor.label_4.config(
                text=f"{self.recipe.current_model_display}")

            print(f"D5={prog}")
        except Exception:
            pass

    def update_image(self, frame, roi_views):
        if self.selected_body_history is not None:
            return
        now = time.monotonic()
        if now - self._last_image_update_ts < SystemConfig.UI_IMAGE_UPDATE_INTERVAL:
            return
        self._last_image_update_ts = now
        self.widget_result_check.label_image_1.show_frame(frame, reset_view=False, roi_views=roi_views)
        if self.last_display_mode != "ng_grid":
            self.last_display_mode = "cam"

    def doimau(self):
        self.widget_button._clear_cam_button_highlight()
        for bn in self.widget_button.buttons:
            self.widget_button.set_cam_button_color(bn, "green", "yellow")

    # ================= SAVE IMAGES (unified) =================
    @staticmethod
    def _imwrite(path, frame):
        try:
            if cv2.imwrite(str(path), frame):
                return None
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"
        return "cv2.imwrite returned False"

    def _write_image(self, path, frame, context):
        """Ghi ảnh; nếu không ghi được (đĩa đầy) thì xoá 2 ngày cũ nhất rồi thử lại."""
        path = Path(path)
        error = self._imwrite(path, frame)
        if error is None:
            return
        MAIN_LOG.warning("%s: không ghi được ảnh (%s), xoá 2 ngày cũ nhất rồi thử lại: path=%s",
                         context, error, path)
        with self.save_space_lock:
            if self.xoa_ngay_cu_nhat(2, path.parent):
                path.parent.mkdir(parents=True, exist_ok=True)
                error = self._imwrite(path, frame)
                if error is None:
                    return
        raise IOError(f"Cannot save image: path={path}, context={context}, error={error}")

    def _save_image(self, cat, cam, frame, vitri, point=None,
                    suffix="", ext="jpg", barcode=None):
        if frame is None or frame.size == 0:
            raise ValueError(f"Empty image: category={cat}, CAM={cam}, VT={vitri}, point={point}, barcode={barcode!r}")
        if not isinstance(barcode, str) or not barcode.strip():
            raise ValueError(f"Missing image identity: category={cat}, CAM={cam}, VT={vitri}, point={point}")
        sp, now = self._get_dynamic_save_path(cat, cam, vitri, point)
        ts = now.strftime("%H%M%S_%f")
        sbc = self._safe_filename_part(barcode, 120)
        path = Path(sp) / f"{sbc}_{ts}{suffix}.{ext}"
        self._write_image(path, frame,
                          f"category={cat}, CAM={cam}, VT={vitri}, point={point}, barcode={barcode!r}")
        return str(path.resolve())

    def save_picture(self, c, f, v, b):
        return self._save_image("save_all_file", c, f, v, barcode=b)

    def save_picture_ng(self, c, f, v, b):
        return self._save_image("save_file_ng", c, f, v, barcode=b)

    def save_history_camera_image(self, frame, cam, vitri, barcode, history_dir, frame_no):
        image_dir = Path(history_dir) / f"cam{cam}" / f"vitri{vitri}"
        image_dir.mkdir(parents=True, exist_ok=True)
        image_name = f"{self._safe_filename_part(barcode, 120)}_{datetime.now():%H%M%S_%f}.jpg"
        image_path = image_dir / image_name
        self._write_image(image_path, frame,
                          f"ảnh NG, CAM={cam}, VT={vitri}, barcode={barcode!r}")
        return {"frame_no": frame_no, "camera": cam, "vitri": vitri,
                "image_path": str(image_path.resolve())}

    def save_crop_all(self, c, f, v, p, n, pr, b):
        return self._save_image("save_crop_all", c, f, v, point=p,
                                suffix=f"_{self._safe_filename_part(n)}_{pr:.4f}",
                                ext="png", barcode=b)

    def save_crop_ng(self, c, f, v, p, n, pr, b):
        return self._save_image("save_crop_ng", c, f, v, point=p,
                                suffix=f"_{self._safe_filename_part(n)}_{pr:.4f}",
                                ext="png", barcode=b)

    # ================= CYCLE INIT =================
    def prepare_network_cycle(self, pm_mode=False, steps_snapshot=None):
        steps_snapshot = dict(steps_snapshot or self.recipe.plc_steps)
        expected = self._build_expected_points(steps_snapshot)
        active_groups = {CameraKey.point_group_key(cam, vt)
                         for pairs in steps_snapshot.values() for cam, vt in self._sanitize_pairs(pairs)}
        seg_checks = (copy.deepcopy({sk: check for sk, check in self.recipe.segmentation.checks.items()
                                     if sk in active_groups})
                      if self.recipe.segmentation is not None else {})
        if not expected and not any(region["ENABLE"] for check in seg_checks.values()
                                    for region in check["REGIONS"]):
            raise ValueError(
                f"Recipe {self.recipe.current_model_display!r} has no inspection points or enabled segmentation regions")
        configuration = UnitConfiguration(
            copy.deepcopy({key: self.recipe.points_cfg[key] for key in active_groups}),
            list(self.recipe.presence_points), self.recipe.current_model_display, seg_checks)
        barcode_cameras = configuration.barcode_cameras(
            self.recipe.current_model_display, steps_snapshot)
        self.cycle_recipe_name = self.recipe.current_model_display
        self.cycle_pm_mode = pm_mode
        self.cycle_steps_snapshot = steps_snapshot
        self.cycle_step_delays = dict(self.recipe.plc_step_delays)
        if self.camera_simulator is not None:
            print(f"Camera simulator cycle folder: {self.camera_simulator.start_cycle()}")
        with self.cycle_state_lock:
            self.cycle_unit_configuration = configuration
            self.cycle_segmentation = self.recipe.segmentation
            self.cycle_seg_checks = seg_checks
            self.cycle_seg_results = {}
            self.cycle_units = {unit: CycleUnitState(self.cycle_id, unit, barcode_cameras.get(unit))
                                for unit in sorted(configuration.units, key=UnitConfiguration.unit_sort_key)}
            self.cycle_source_frames = {}
            self.cycle_expected_points = expected
            self.cycle_completed_points.clear()
            self.cycle_point_errors.clear()
            self.cycle_point_results.clear()
            self.cycle_assessment = None
            self.cycle_render_frames.clear()
            self.ng_cams.clear()
        with self.logical_frames_lock:
            self.logical_frames.clear()
            self.logical_roi_views.clear()
        with self.ng_frames_lock:
            self.history_ng_frames = []
        self.pointcheck = 0
        self.current_cam_name = None
        with self.allow_put_lock:
            self.allow_put = True
        with self.queue_put_lock:
            self.queue_put_count_step = 0
            self.queue_put_count_failed = 0
        while True:
            try:
                self.queue_xl_anh.get_nowait()
            except Empty:
                break
        self.ui_queue.put({"type": "START CHECK", "cycle_id": self.cycle_id,
                           "units": tuple(self.cycle_units)})
        for state in self.cycle_units.values():
            self.queue_unit_status(state)
        MAIN_LOG.info("CYCLE: recipe=%s, PM=%s, steps=%s, points=%s, units=%s, cycle=%s",
                      self.cycle_recipe_name, pm_mode, len(steps_snapshot), len(expected),
                      len(self.cycle_units), self.cycle_id)
        return True

    def _start_timer_ui(self):
        self.update_label()
        self.demtime()

    def demtime(self):
        if self.timer_active:
            return
        self.timer_active = True

        def _upd():
            if not self.timer_active:
                return
            with self.timer_lock:
                running = self.stop
                if running:
                    self.dem = time.monotonic() - self.timer_started_at
            self.update_label()
            if running:
                self.after(10, _upd)
            else:
                self.timer_active = False

        _upd()

    def update_label(self):
        try:
            self.widget_station_infor.label_6.configure(text=f"{self.dem:.2f} s".replace(".", ","))
        except Exception:
            pass

    # ================= STATISTICS =================
    @staticmethod
    def _get_shift_display_name(shift):
        return {"ca_ngay": "Ca ngày", "ca_dem": "Ca đêm"}.get(shift, shift or "")

    @staticmethod
    def _get_shift_internal_code(display_name):
        return {"Tất cả": "Tất cả", "Ca ngày": "ca_ngay", "Ca đêm": "ca_dem"}.get(
            display_name, display_name)

    def update_statistics_summary(self, rows):
        self.statistics_total_var.set(f"Tổng theo bộ lọc: {len(rows)}")
        self.statistics_ok_var.set(
            f"OK: {sum(row['final_status'] == 'OK' for row in rows)}")
        self.statistics_ng_var.set(
            f"NG: {sum(row['final_status'] == 'NG' for row in rows)}")

    def set_current_shift_statistics_filter(self):
        self.statistics_recipe_var.set("Tất cả")
        try:
            si = ShiftSchedule.get_shift_info()
            self.statistics_date_from_var.set(si["date"])
            self.statistics_date_to_var.set(si["date"])
            self.statistics_shift_var.set(self._get_shift_display_name(si["shift"]))
            self.statistics_filter_status_var.set("Tất cả")
            self.statistics_status_var.set("Đang hiển thị dữ liệu của ca hiện tại")
        except Exception:
            pass

    def open_statistics_window(self, event=None):
        if self._startup_pending:
            return
        if (self.statistics_window is not None
                and self.statistics_window.winfo_exists()):
            self.statistics_window.lift()
            self.statistics_window.focus_force()
            return "break"
        try:
            recipes = sorted(set(get_statistics_recipes()).union(self.recipe.available_models),
                             key=str.casefold)
        except RuntimeError as exc:
            messagebox.showerror("Lỗi đọc danh sách recipe", str(exc), parent=self)
            raise
        w = tk.Toplevel(self)
        w.title("Thống kê")
        w.geometry("1500x650")
        w.minsize(1100, 500)
        w.state("zoomed")
        w.protocol("WM_DELETE_WINDOW", self.close_statistics_window)
        self.statistics_window = w
        self.set_current_shift_statistics_filter()
        w.rowconfigure(1, weight=1)
        w.columnconfigure(0, weight=1)

        sf = tk.Frame(w, padx=10, pady=10)
        sf.grid(row=0, column=0, sticky=tk.EW)
        for c in (1, 3, 5):
            sf.columnconfigure(c, weight=1)
        tk.Label(sf, text="Body No:", font=("Arial", 12)).grid(
            row=0, column=0, sticky=tk.W, padx=(0, 6))
        be = tk.Entry(sf, textvariable=self.statistics_barcode_var, font=("Arial", 12))
        be.grid(row=0, column=1, sticky=tk.EW, padx=(0, 12))
        be.bind("<Return>", self.search_statistics)
        try:
            recent = get_recent_production_dates()
        except Exception:
            recent = []
        tk.Label(sf, text="Từ ngày:", font=("Arial", 12)).grid(
            row=0, column=2, sticky=tk.W, padx=(0, 6))
        cbf = ttk.Combobox(sf, textvariable=self.statistics_date_from_var,
                           values=recent, state="readonly", width=14)
        cbf.grid(row=0, column=3, sticky=tk.W, padx=(0, 12))
        cbf.bind("<<ComboboxSelected>>", self.select_statistics_date_from)
        tk.Label(sf, text="Đến ngày:", font=("Arial", 12)).grid(
            row=0, column=4, sticky=tk.W, padx=(0, 6))
        cbt = ttk.Combobox(sf, textvariable=self.statistics_date_to_var,
                           values=recent, state="readonly", width=14)
        cbt.grid(row=0, column=5, sticky=tk.W, padx=(0, 12))
        cbt.bind("<<ComboboxSelected>>", self.select_statistics_date_to)
        tk.Label(sf, text="Ca:", font=("Arial", 12)).grid(
            row=1, column=0, sticky=tk.W, pady=(8, 0), padx=(0, 6))
        cbs = ttk.Combobox(sf, textvariable=self.statistics_shift_var,
                           values=("Tất cả", "Ca ngày", "Ca đêm"),
                           state="readonly", width=14)
        cbs.grid(row=1, column=1, sticky=tk.W, pady=(8, 0), padx=(0, 12))
        cbs.bind("<<ComboboxSelected>>", self.search_statistics)
        tk.Label(sf, text="Kết quả:", font=("Arial", 12)).grid(
            row=1, column=2, sticky=tk.W, pady=(8, 0), padx=(0, 6))
        cbst = ttk.Combobox(sf, textvariable=self.statistics_filter_status_var,
                            values=("Tất cả", "ĐANG CHỜ", "OK", "NG", "LỖI"),
                            state="readonly", width=14)
        cbst.grid(row=1, column=3, sticky=tk.W, pady=(8, 0), padx=(0, 12))
        cbst.bind("<<ComboboxSelected>>", self.search_statistics)
        tk.Label(sf, text="Recipe:", font=("Arial", 12)).grid(
            row=1, column=4, sticky=tk.W, pady=(8, 0), padx=(0, 6))
        cbr = ttk.Combobox(sf, textvariable=self.statistics_recipe_var,
                           values=("Tất cả", *recipes), state="readonly", width=20)
        cbr.grid(row=1, column=5, sticky=tk.EW, pady=(8, 0), padx=(0, 12))
        cbr.bind("<<ComboboxSelected>>", self.search_statistics)

        actions = tk.Frame(sf)
        actions.grid(row=1, column=6, sticky=tk.W, pady=(8, 0))
        tk.Button(actions, text="Lọc", width=10, command=self.search_statistics).pack(
            side=tk.LEFT, padx=(0, 8))
        tk.Button(actions, text="Xóa bộ lọc", width=10, command=self.clear_statistics_search).pack(
            side=tk.LEFT, padx=(0, 8))
        tk.Button(actions, text="Xuất .txt", width=10, command=self.export_statistics_txt).pack(
            side=tk.LEFT)

        content = tk.Frame(w)
        content.grid(row=1, column=0, sticky=tk.NSEW)
        content.grid_propagate(False)
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=4, uniform="statistics")
        content.columnconfigure(1, weight=2, uniform="statistics")

        tf = tk.Frame(content, padx=10)
        tf.grid(row=0, column=0, sticky=tk.NSEW)
        tf.rowconfigure(0, weight=1)
        tf.columnconfigure(0, weight=1)
        cols = ("stt", "barcode", "check_no", "shift", "final_status",
                "ng_points", "created_at", "updated_at")
        tree = ttk.Treeview(tf, columns=cols,
                            displaycolumns=("stt", "barcode", "check_no", "final_status", "updated_at"),
                            show="headings", selectmode="browse", height=18)
        ys = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=tree.yview)
        xs = ttk.Scrollbar(tf, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        heads = {"stt": "STT", "barcode": "Body No",
                 "check_no": "Lần kiểm tra", "shift": "Ca",
                 "final_status": "Kết quả", "ng_points": "Danh sách điểm NG",
                 "created_at": "Bắt đầu kiểm tra",
                 "updated_at": "Thời gian check"}
        wds = {"stt": 50, "barcode": 80, "check_no": 110, "shift": 85,
               "final_status": 125, "ng_points": 300, "created_at": 190, "updated_at": 80}
        for c in cols:
            tree.heading(c, text=heads[c])
            tree.column(c, width=wds[c], minwidth=50,
                        anchor=tk.CENTER if c == "stt" else tk.W,
                        stretch=c in ("barcode", "updated_at"))
        tree.grid(row=0, column=0, sticky=tk.NSEW)
        ys.grid(row=0, column=1, sticky=tk.NS)
        xs.grid(row=1, column=0, sticky=tk.EW)
        self.statistics_tree = tree
        if SystemConfig.ALLOW_DELETE_STATISTICS_RECORDS:
            self.statistics_menu = tk.Menu(tree, tearoff=0)
            self.statistics_menu.add_command(label="Xóa bản ghi")
            tree.bind("<Button-3>", self.show_statistics_menu)
        self.statistics_detail = StatisticsDetail(content)
        self.statistics_detail.grid(row=0, column=1, sticky=tk.NSEW)
        tree.bind("<<TreeviewSelect>>", self.show_statistics_detail)

        smf = tk.Frame(w, padx=10, pady=6)
        smf.grid(row=2, column=0, sticky=tk.EW)
        smf.columnconfigure(3, weight=1)
        tk.Label(smf, textvariable=self.statistics_total_var,
                 font=("Arial", 12, "bold")).grid(row=0, column=0, sticky=tk.W, padx=(0, 20))
        tk.Label(smf, textvariable=self.statistics_ok_var,
                 font=("Arial", 12, "bold"), fg="green").grid(
            row=0, column=1, sticky=tk.W, padx=(0, 20))
        tk.Label(smf, textvariable=self.statistics_ng_var,
                 font=("Arial", 12, "bold"), fg="red").grid(
            row=0, column=2, sticky=tk.W)
        tk.Label(w, textvariable=self.statistics_status_var, anchor=tk.W,
                 padx=10, pady=6).grid(row=3, column=0, sticky=tk.EW)
        self.search_statistics()
        return "break"

    def select_statistics_date_from(self, event=None):
        date_from = self.statistics_date_from_var.get()
        date_to = self.statistics_date_to_var.get()
        if date_to and date_from > date_to:
            self.statistics_date_to_var.set(date_from)
        return self.search_statistics()

    def select_statistics_date_to(self, event=None):
        date_to = self.statistics_date_to_var.get()
        date_from = self.statistics_date_from_var.get()
        if date_from and date_to < date_from:
            self.statistics_date_from_var.set(date_to)
        return self.search_statistics()

    def show_statistics_detail(self, event=None):
        selected = self.statistics_tree.selection()
        record = self.statistics_rows.get(selected[0]) if selected else None
        shift_name = self._get_shift_display_name(record["shift"]) if record else ""
        self.statistics_detail.show_record(record, shift_name)

    def show_statistics_menu(self, event):
        tree = self.statistics_tree
        row = tree.identify_row(event.y)
        if not row or tree.identify_region(event.x, event.y) != "cell":
            return "break"
        tree.selection_set(row)
        tree.focus(row)
        values = tree.item(row, "values")
        self.statistics_menu.entryconfigure(
            0, command=lambda: self.delete_statistics_record(
                int(row), values[1], int(values[2])))
        try:
            self.statistics_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.statistics_menu.grab_release()
        return "break"

    def delete_statistics_record(self, check_id, barcode, check_no):
        if not SystemConfig.ALLOW_DELETE_STATISTICS_RECORDS:
            raise PermissionError("Chức năng xóa bản ghi thống kê đang tắt (ALLOW_DELETE_STATISTICS_RECORDS=False)")
        if not messagebox.askyesno(
                "Xóa bản ghi",
                f"Xóa bản ghi Body No: {barcode}\nLần kiểm tra: {check_no}\n"
                "và dữ liệu NG của lần kiểm tra này?",
                parent=self.statistics_window):
            return
        try:
            delete_inspection_check(check_id, barcode, check_no)
        except Exception as exc:
            messagebox.showerror("Lỗi xóa bản ghi", str(exc),
                                 parent=self.statistics_window)
            raise
        self.search_statistics()
        self.load_body_history()

    def close_statistics_window(self):
        if (self.statistics_window is not None
                and self.statistics_window.winfo_exists()):
            self.statistics_window.destroy()
        self.statistics_window = None
        self.statistics_tree = None
        self.statistics_detail = None
        self.statistics_rows.clear()

    def clear_statistics_search(self):
        self.statistics_barcode_var.set("")
        self.set_current_shift_statistics_filter()
        self.search_statistics()

    def search_statistics(self, event=None):
        bc = self.statistics_barcode_var.get().strip()
        recipe = self.statistics_recipe_var.get()
        df = self.statistics_date_from_var.get().strip()
        dt = self.statistics_date_to_var.get().strip()
        sd = self.statistics_shift_var.get().strip()
        fsd = self.statistics_filter_status_var.get().strip()
        sh = self._get_shift_internal_code(sd)
        fst = {"Tất cả": "Tất cả", "ĐANG CHỜ": "PENDING", "LỖI": "ERROR"}.get(fsd, fsd)
        try:
            rows = query_statistics_checks(barcode=bc, date_from=df,
                                           date_to=dt, shift=sh,
                                           final_status=fst,
                                           recipe="" if recipe == "Tất cả" else recipe)
        except Exception as exc:
            messagebox.showerror("Lỗi tìm kiếm thống kê",
                                 f"Không thể tìm kiếm dữ liệu.\nChi tiết: {exc}",
                                 parent=self.statistics_window)
            return False
        if self.statistics_tree is None:
            return False
        selection = self.statistics_tree.selection()
        self.statistics_rows = {str(row["id"]): row for row in rows}
        for it in self.statistics_tree.get_children():
            self.statistics_tree.delete(it)
        for i, row in enumerate(rows, start=1):
            status = {"PENDING": "ĐANG CHỜ", "OK": "OK",
                      "NG": "NG", "ERROR": "LỖI"}.get(
                row.get("final_status", ""), row.get("final_status", ""))
            self.statistics_tree.insert("", tk.END, iid=str(row["id"]), values=(
                i, row.get("barcode", ""), row.get("check_no", ""),
                self._get_shift_display_name(row.get("shift", "")),
                status,
                row["ng_points"],
                row.get("created_at", "") or "",
                row.get("updated_at", "") or ""))
        if selection and selection[0] in self.statistics_rows:
            self.statistics_tree.selection_set(selection[0])
            self.statistics_tree.focus(selection[0])
            self.statistics_tree.see(selection[0])
        else:
            self.statistics_detail.show_record(None, "")
        self.update_statistics_summary(rows)
        self.statistics_status_var.set(
            f"Số dòng: {len(rows)} | {bc or 'Tất cả'} | Recipe={recipe} | "
            f"{df or '...'}       {dt or '...'} | {sd} | Kết quả={fsd}")
        return "break"

    @staticmethod
    def _statistics_text_width(text):
        return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
                   for char in text if not unicodedata.combining(char))

    def export_statistics_txt(self):
        output_path = filedialog.asksaveasfilename(
            parent=self.statistics_window, title="Xuất thống kê theo bộ lọc",
            defaultextension=".txt", filetypes=[("Text files", "*.txt")],
            initialfile=f"thong_ke_{datetime.now():%Y%m%d_%H%M%S}.txt")
        if not output_path:
            return
        if self.search_statistics() != "break":
            return
        tree = self.statistics_tree
        headers = ["Cập nhật kết quả" if column == "updated_at" else tree.heading(column, "text")
                   for column in tree["columns"]]
        table = [headers] + [tree.item(item, "values") for item in tree.get_children()]
        table = [[unicodedata.normalize("NFC", str(value)).replace("\t", " ")
                      .replace("\r", " ").replace("\n", " ") for value in row]
                 for row in table]
        widths = [max(self._statistics_text_width(row[column]) for row in table)
                  for column in range(len(headers))]
        separator = "-+-".join("-" * width for width in widths)
        lines = [self.statistics_status_var.get(),
                 " | ".join((self.statistics_total_var.get(),
                             self.statistics_ok_var.get(),
                             self.statistics_ng_var.get())), ""]
        for index, row in enumerate(table):
            lines.append(" | ".join(
                value + " " * (width - self._statistics_text_width(value))
                for value, width in zip(row, widths)))
            if index == 0:
                lines.append(separator)
        output_file = Path(output_path)
        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        except OSError as exc:
            messagebox.showerror("Lỗi xuất thống kê",
                                 f"Không thể ghi file {output_file}\nChi tiết: {exc}",
                                 parent=self.statistics_window)
            raise RuntimeError(f"Unable to export statistics: path={output_file}, error={exc}") from exc
        messagebox.showinfo("Xuất thống kê", f"Đã xuất file:\n{output_file}",
                            parent=self.statistics_window)

    # ================= KEYBOARD SHORTCUTS =================
    def switch_cam(self, event=None):
        if self.selected_body_history is not None:
            keys = sorted(self.body_history_frames)
            if not keys:
                return
            current = self.body_history_cam_name
            index = (keys.index(current) + 1) % len(keys) if current in keys else 0
            self.widget_button._show_cam(keys[index])
            return
        with self.cycle_state_lock:
            ng_cams = tuple(self.ng_cams)
        with self.logical_frames_lock:
            frame_keys = set(self.logical_frames)
        ng = sorted(frame_keys.intersection(ng_cams) if ng_cams else frame_keys)
        if not ng:
            return
        try:
            pos = ng.index(self.current_cam_name)
            npos = (pos + 1) % len(ng)
        except ValueError:
            npos = 0
        self.widget_button._show_cam(ng[npos])

    def handle_space_switch_cam(self, event=None):
        if event is not None and isinstance(event.widget, (tk.Entry, ttk.Entry)):
            return None
        self.switch_cam(event)
        return "break"

    def emergency_stop_cycle(self, event=None):
        if self._startup_pending:
            return "break"
        with self.plc_lock:
            cycle_id = self.cycle_id
        if cycle_id is not None:
            threading.Thread(target=self.fail_plc_cycle,
                             args=("ESC pressed by operator",), kwargs={"cycle_id": cycle_id},
                             name="StopInspectionCycle", daemon=True).start()
        return "break"

    def show_ng_grid_shortcut(self, event=None):
        self.widget_button.btn_xem_ng.invoke()
        return "break"

    @staticmethod
    def get_local_ip():
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
                connection.connect(("8.8.8.8", 80))
                return connection.getsockname()[0]
        except OSError as exc:
            print(f"Cannot determine local IP address: error={exc}")
            return None

    # ================= SHUTDOWN =================
    def on_closing(self):
        with self.camera_state_lock:
            if not self.camera_running:
                return
            self.camera_running = False
        print("Closing application...")
        self.title(f"{self.title()} - Đang đóng camera...")
        with self.frame_condition:
            self.frame_condition.notify_all()
        self._camera_stop_event.set()
        self.plc_control_running.clear()
        self.shutdown_cycle_thread = threading.Thread(target=self._stop_cycle_for_shutdown,
                                                      name="ShutdownInspectionCycle", daemon=True)
        self.shutdown_cycle_thread.start()
        self.close_allcam()
        warn_at = time.monotonic() + SystemConfig.CAMERA_SHUTDOWN_WARN_SECONDS
        self._wait_for_camera_shutdown(warn_at)

    def _stop_cycle_for_shutdown(self):
        try:
            if self._startup_thread is not None:
                self._startup_thread.join()
            self.fail_plc_cycle("Application closing")
            self.cycle_idle_event.wait()
        finally:
            self.stop_plc_control()

    def _wait_for_camera_shutdown(self, warn_at):
        if self._startup_thread is not None and self._startup_thread.is_alive():
            self.after(100, self._wait_for_camera_shutdown, warn_at)
            return
        pending = [cam_id for cam_id, reader in self.camera_reader_threads.items()
                   if reader.is_alive()]
        cycle_stopping = self.shutdown_cycle_thread is not None and self.shutdown_cycle_thread.is_alive()
        if not pending and not cycle_stopping:
            self._finish_shutdown()
            return
        if warn_at is not None and time.monotonic() >= warn_at:
            MAIN_LOG.warning("Shutdown waiting: camera_readers=%s, cycle_stopping=%s", sorted(pending), cycle_stopping)
            warn_at = None
        self.after(100, self._wait_for_camera_shutdown, warn_at)

    def _finish_shutdown(self):
        try:
            pending = self.pending_save_tasks
            if pending > 0:
                print(f"Waiting for {pending} save tasks...")
            done = threading.Event()

            def _wait():
                try:
                    if self.executor_save is not None:
                        self.executor_save.shutdown(wait=True)
                finally:
                    done.set()

            threading.Thread(target=_wait, daemon=True).start()
            if not done.wait(timeout=SystemConfig.SAVE_EXECUTOR_SHUTDOWN_TIMEOUT):
                print(f"WARN: Save tasks did not finish within {SystemConfig.SAVE_EXECUTOR_SHUTDOWN_TIMEOUT}s")
        except Exception as e:
            print(f"WARN: Save shutdown failed: {e}")
        for ex in (self.executor_capture, self.executor, self.executor_ai, self.executor_barcode):
            if ex is None:
                continue
            try:
                ex.shutdown(wait=False)
            except Exception:
                pass
        print("Application closed")
        self.destroy()


# ================= ENTRY POINT =================
if __name__ == "__main__":
    multiprocessing.freeze_support()
    SystemConfig.load_jig_config()
    app_ui = MainApplication()

    app_ui.bind("<Control-Shift-p>", app_ui.toggle_pm_mode)
    app_ui.bind("<Control-Shift-P>", app_ui.toggle_pm_mode)
    app_ui.bind("<Control-o>", lambda e: app_ui.open_statistics_window())
    app_ui.bind("<Control-O>", lambda e: app_ui.open_statistics_window())
    app_ui.bind("<Control-n>", lambda e: app_ui.show_ng_grid_shortcut())
    app_ui.bind("<Control-N>", lambda e: app_ui.show_ng_grid_shortcut())
    app_ui.focus_force()
    app_ui.bind("<space>", app_ui.handle_space_switch_cam)
    app_ui.bind("<Escape>", lambda e: app_ui.emergency_stop_cycle())

    app_ui.protocol("WM_DELETE_WINDOW", app_ui.on_closing)
    app_ui.mainloop()
