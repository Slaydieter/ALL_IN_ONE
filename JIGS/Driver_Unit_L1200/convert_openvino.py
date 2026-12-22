"""Chuyển một file hoặc cả thư mục EffNet ONNX sang OpenVINO IR cho Driver Unit."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import openvino as ov

from driver_effnet import BASE_DIR, META_KEYS, OpenVinoClassifier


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
    for source in sources:
        convert(source, args.output, core)


if __name__ == "__main__":
    main()
