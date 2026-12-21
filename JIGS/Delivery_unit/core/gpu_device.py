"""
Tạo session onnxruntime cho model .onnx của máy trạm: ưu tiên GPU (CUDAExecutionProvider), không đạt thì CPU.

AI_DEVICE phải là số GPU. Session CUDA chỉ được dùng khi onnxruntime có CUDAExecutionProvider, session
thật sự chạy CUDA và chạy thử một batch thành công (thiếu cuDNN chỉ lộ ra lúc chạy). Không đạt điều nào thì
ghi WARNING vào log (logger MAIN) kèm lý do rồi tạo session CPU; model hỏng thì session CPU cũng báo lỗi.
Session CUDA đã chạy thử được thì không cho onnxruntime tự lùi provider khi chạy lỗi (disable_fallback).
Các phép tính kích thước (Shape, Gather, Cast, ...) onnxruntime tự đặt trên CPU là chấp nhận được.

Môi trường: onnxruntime-gpu 1.26.0 (CUDA 12.8 + cuDNN 9), dùng chung DLL với torch cu128.
"""
import logging
import threading

import numpy as np
import onnxruntime as ort

LOG = logging.getLogger("MAIN")


class GpuSession:
    PROVIDER = "CUDAExecutionProvider"
    CPU_PROVIDER = "CPUExecutionProvider"
    REQUIRED_DLLS = "cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll, cudnn64_9.dll"

    _preload_lock = threading.Lock()
    _dlls_preloaded = False

    @staticmethod
    def device_id(ai_device):
        """AI_DEVICE (jig_config.json) -> số GPU; "cpu" hay giá trị khác đều là lỗi cấu hình (CPU chỉ là dự phòng)."""
        if type(ai_device) is not int or ai_device < 0:
            raise ValueError(f"AI_DEVICE={ai_device!r} must be one GPU index (integer >= 0, e.g. 0); "
                             "CPU is used automatically only when the GPU is not usable")
        return ai_device

    @classmethod
    def check_environment(cls):
        """Nạp DLL CUDA/cuDNN một lần rồi kiểm tra onnxruntime có CUDAExecutionProvider.

        Trả về (cuda_ok, mô tả); cuda_ok=False thì mô tả là lý do và cách sửa."""
        with cls._preload_lock:
            if not cls._dlls_preloaded:
                # Tìm DLL trong thư mục lib của torch rồi các gói nvidia-* của pip; onnxruntime không tự tìm ở đó
                ort.preload_dlls()
                cls._dlls_preloaded = True
        available = ort.get_available_providers()
        if cls.PROVIDER not in available:
            return False, (
                f"onnxruntime {ort.__version__} has no {cls.PROVIDER} (available: {available}). "
                f"Install onnxruntime-gpu==1.26.0 (CUDA 12.8 + cuDNN 9: {cls.REQUIRED_DLLS}) and an NVIDIA driver "
                "that supports CUDA 12.8; run TOOLS/check_env.py")
        return True, f"onnxruntime {ort.__version__}, device {ort.get_device()}, providers {available}"

    @classmethod
    def create(cls, onnx_path, ai_device):
        """Session của onnx_path: CUDA trên GPU ai_device nếu chạy được, không thì CPU kèm WARNING trong log."""
        device_id = cls.device_id(ai_device)
        cuda_ok, reason = cls.check_environment()
        if cuda_ok:
            try:
                return cls._create_cuda(onnx_path, device_id)
            except Exception as exc:  # onnxruntime báo lỗi CUDA/cuDNN bằng nhiều kiểu exception khác nhau
                reason = (f"{type(exc).__name__}: {exc}. The [E:onnxruntime] line in the console/log names the "
                          f"DLL that failed to load ({cls.REQUIRED_DLLS}); run TOOLS/check_env.py")
        LOG.warning("ONNX %s: GPU %s is not usable, running on CPU (slower). Reason: %s",
                    onnx_path, device_id, reason)
        return ort.InferenceSession(str(onnx_path), providers=[cls.CPU_PROVIDER])

    @classmethod
    def _create_cuda(cls, onnx_path, device_id):
        # HEURISTIC: cuDNN chọn thuật toán conv theo heuristic thay vì chạy thử hết (EXHAUSTIVE, mặc định),
        # nên khởi động nhanh và batch size mới lúc chạy không bị chậm lần đầu.
        sess = ort.InferenceSession(
            str(onnx_path),
            providers=[(cls.PROVIDER, {"device_id": device_id, "cudnn_conv_algo_search": "HEURISTIC"})])
        if sess.get_providers()[0] != cls.PROVIDER:
            raise RuntimeError(f"requested {cls.PROVIDER} on GPU {device_id} but onnxruntime is using "
                               f"{sess.get_providers()}; onnxruntime {ort.__version__}")
        sess.disable_fallback()
        # Chạy thử 1 ảnh: thiếu cuDNN/cuBLAS chỉ báo lỗi ở lần chạy đầu, không báo lúc tạo session
        inp = sess.get_inputs()[0]
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in inp.shape]
        dtype = np.float16 if "float16" in inp.type else np.float32
        sess.run(None, {inp.name: np.zeros(shape, dtype=dtype)})
        return sess
