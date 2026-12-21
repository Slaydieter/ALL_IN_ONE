"""
Chạy model EfficientNetV2 đã xuất ONNX (best.onnx do effnet.py export) mà KHÔNG cần torch.

Cài đặt (máy trạm): onnxruntime-gpu==1.26.0, numpy, pillow, opencv-python
Chỉ chạy GPU: session tạo qua core/gpu_device.py.

    backend = OnnxBackend("best.onnx", 0)     # 0 = AI_DEVICE (số GPU)
    probs = backend.predict_batch([img_bgr])  # [N, số lớp]; backend.names = tên lớp

classes, img_size, mean/std đọc từ metadata của file .onnx.
Tiền xử lý viết bằng PIL + numpy, giống val transform lúc train:
    resize (img_size, img_size) bilinear của PIL -> /255 -> (x - mean) / std -> [1,3,H,W]
Lúc export, effnet.py so tiền xử lý này với torchvision; lệch thì báo lỗi.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.gpu_device import GpuSession


# =====================================================================
# Đọc / ghi ảnh
# =====================================================================
class ImageIO:
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    @classmethod
    def list_images(cls, folder):
        """Mọi ảnh trong folder (kể cả thư mục con), đã sắp xếp."""
        folder = Path(folder)
        if not folder.is_dir():
            raise FileNotFoundError(f"Image folder does not exist: {folder}")
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in cls.IMAGE_EXTS)
        if not paths:
            raise FileNotFoundError(f"No images {sorted(cls.IMAGE_EXTS)} found in {folder}")
        return paths

    @staticmethod
    def read_image(path):
        """Đọc ảnh BGR; cv2.imread không đọc được đường dẫn có dấu tiếng Việt -> đọc bytes rồi decode."""
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot decode image: {path}")
        return img


# =====================================================================
# Kết quả dự đoán một ảnh
# =====================================================================
class Result:
    """probs (numpy, mọi lớp), names (tên lớp), top1, top1conf, orig_img (BGR), path (None nếu ảnh là numpy)."""

    def __init__(self, path, orig_img, names, probs):
        self.path = path
        self.orig_img = orig_img
        self.names = names
        self.probs = probs
        self.top1 = int(np.argmax(probs))
        self.top1conf = float(probs[self.top1])


# =====================================================================
# Backend ONNX: tiền xử lý numpy + onnxruntime
# =====================================================================
class OnnxBackend:
    """Chạy .onnx bằng onnxruntime; classes, img_size, mean/std đọc từ metadata do effnet.py ghi."""

    META_KEYS = ("classes", "img_size", "mean", "std", "output")

    def __init__(self, onnx_path, ai_device=0):
        """ai_device: số GPU (AI_DEVICE của máy trạm; train/export dùng GPU 0); GPU không chạy được thì CPU (core/gpu_device.py)."""
        self.sess = GpuSession.create(onnx_path, ai_device)
        meta = self.sess.get_modelmeta().custom_metadata_map
        missing = [k for k in self.META_KEYS if k not in meta]
        if missing:
            raise ValueError(f"ONNX {onnx_path} missing metadata {missing} (not exported by effnet.py?); "
                             f"found keys: {sorted(meta)}")
        if "softmax" not in meta["output"]:
            raise ValueError(f"ONNX {onnx_path} output is not softmax probs: output={meta['output']!r}")
        self.names = list(json.loads(meta["classes"]))
        self.img_size = int(json.loads(meta["img_size"]))
        self.mean = np.array(json.loads(meta["mean"]), dtype=np.float32)
        self.std = np.array(json.loads(meta["std"]), dtype=np.float32)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.dtype = np.float16 if "float16" in inp.type else np.float32
        print(f"Model: {meta.get('arch', '?')} (ONNX) | img_size {self.img_size} | classes {self.names} | "
              f"provider {self.sess.get_providers()[0]}")

    def preprocess(self, img_bgr):
        """Ảnh BGR -> float32 [1,3,H,W], giống val transform lúc train."""
        img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        img = img.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - self.mean) / self.std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def infer(self, x):
        """x float32 [N,3,H,W] -> xác suất float32 [N, số lớp]."""
        return self.sess.run(None, {self.input_name: x.astype(self.dtype)})[0].astype(np.float32)

    def predict_batch(self, imgs_bgr):
        """Danh sách ảnh BGR -> xác suất float32 [N, số lớp], chạy một lần cho cả batch."""
        return self.infer(np.concatenate([self.preprocess(img) for img in imgs_bgr]))

    def __call__(self, img_bgr):
        """Trả về xác suất mọi lớp (numpy) của một ảnh."""
        return self.infer(self.preprocess(img_bgr))[0]


# =====================================================================
# Predictor: chạy một backend trên ảnh numpy / file ảnh / thư mục
# =====================================================================
class Predictor:
    """backend: đối tượng có .names và __call__(img_bgr) -> probs (OnnxBackend, hoặc TorchBackend trong effnet.py)."""

    def __init__(self, backend):
        self.backend = backend
        self.names = backend.names

    def __call__(self, source):
        """source: ảnh BGR (numpy), file ảnh, hoặc thư mục (đọc mọi ảnh, kể cả thư mục con). Trả về generator Result."""
        if isinstance(source, np.ndarray):
            yield Result(None, source, self.names, self.backend(source))
            return
        source = Path(source)
        if source.is_dir():
            paths = ImageIO.list_images(source)
        elif source.is_file():
            paths = [source]
        else:
            raise FileNotFoundError(f"Predict source does not exist: {source}")
        for path in paths:
            img = ImageIO.read_image(path)
            yield Result(path, img, self.names, self.backend(img))
