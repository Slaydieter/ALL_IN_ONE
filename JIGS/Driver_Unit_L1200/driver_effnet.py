"""Phân loại ảnh BGR bằng EffNet của Driver Unit, trên CPU."""
import json
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
META_KEYS = ("classes", "img_size", "mean", "std", "output")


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


class OnnxClassifier(EffNetClassifier):
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        inp, = self.session.get_inputs()
        self.input_name = inp.name
        self.output_name, = [out.name for out in self.session.get_outputs()]
        dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[inp.type]
        super().__init__(self.session.get_modelmeta().custom_metadata_map, dtype)

    def infer(self, tensor):
        return self.session.run([self.output_name], {self.input_name: tensor})[0]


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
        self.lock = Lock()

    def infer(self, tensor):
        with self.lock:
            return self.compiled(tensor)[self.output]
