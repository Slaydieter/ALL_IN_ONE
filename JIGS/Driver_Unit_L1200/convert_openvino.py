"""Chuyển một file hoặc cả thư mục EffNet ONNX sang OpenVINO IR cho Driver Unit."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import openvino as ov

from threading import Lock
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


def convert(source, output_dir, core):
    target = output_dir / source.stem
    if target.exists():
        raise FileExistsError(f"{target} đã tồn tại. Chọn thư mục đầu ra mới.")
    props = onnx.load(str(source), load_external_data=False).metadata_props
    meta = {prop.key: prop.value for prop in props}
    missing = set(META_KEYS).difference(meta)
    if missing:
        raise ValueError(f"{source}: thiếu metadata EffNet {sorted(missing)}")
    model = ov.convert_model(str(source))
    model.set_rt_info(json.dumps({k: meta[k] for k in META_KEYS}), ["driver_effnet", "metadata"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as tmp:
        staging = Path(tmp) / source.stem
        staging.mkdir()
        xml = staging / "model.xml"
        ov.save_model(model, str(xml), compress_to_fp16=False)
        classifier = OpenVinoClassifier(xml, core)
        classifier.classify(np.zeros((classifier.size, classifier.size, 3), dtype=np.uint8))
        staging.rename(target)
    print(f"{source.name} -> {target / 'model.xml'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=BASE_DIR / "onnx")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "openvino_effnet")
    args = parser.parse_args()
    sources = sorted(args.source.glob("*.onnx")) if args.source.is_dir() else [args.source]
    if not sources or any(not p.is_file() or p.suffix.lower() != ".onnx" for p in sources):
        parser.error("Cần file .onnx hoặc thư mục chứa các file .onnx")
    core = ov.Core()
    # Tránh giữ khóa model.bin khi đổi tên thư mục tạm trên Windows.
    core.set_property({'ENABLE_MMAP': False})
    for source in sources:
        convert(source, args.output, core)


if __name__ == "__main__":
    main()
