"""Chuyển checkpoint EfficientNetV2 của dự án trực tiếp sang OpenVINO IR."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openvino as ov
from PIL import Image
import timm
import torch
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
DRIVER_METADATA_KEYS = ("classes", "img_size", "mean", "std", "output")


def samples(val, meta):
    size = meta["img_size"]
    if val is None:
        yield torch.rand((1, 3, size, size), generator=torch.Generator().manual_seed(42)) * 2 - 1
        return
    prepare = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                  transforms.Normalize(meta["mean"], meta["std"])])
    for label in meta["classes"]:
        folder = val / label
        paths = sorted(p for p in folder.iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
        if not paths:
            raise ValueError(f"Thiếu ảnh kiểm tra trong {folder}")
        with Image.open(paths[0]) as im:
            yield prepare(im.convert("RGB")).unsqueeze(0)


def verify(net, xml, meta, val):
    core = ov.Core()
    # Không giữ khóa model.bin khi đổi tên thư mục trên Windows.
    core.set_property({"ENABLE_MMAP": False})
    model = core.read_model(str(xml))
    metadata = json.loads(model.get_rt_info(["driver_effnet", "metadata"]).value)
    if {key: json.loads(metadata[key]) for key in DRIVER_METADATA_KEYS} != {
        key: meta[key] for key in DRIVER_METADATA_KEYS
    }:
        raise ValueError("Metadata trong XML không khớp checkpoint")
    runtime = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    worst = 0
    with torch.no_grad():
        for count, x in enumerate(samples(val, meta), 1):
            expected = net(x).numpy()
            actual = runtime([x.numpy()])[0]
            if actual.shape != expected.shape:
                raise ValueError("Sai kích thước đầu ra")
            diff = float(np.max(np.abs(expected - actual)))
            if not np.isfinite(diff) or diff > 1e-3 or expected.argmax() != actual.argmax():
                raise ValueError(f"Mẫu {count} không khớp, sai lệch {diff}, "
                                 f"PyTorch {expected.argmax()}, OpenVINO {actual.argmax()}")
            worst = max(worst, diff)
    print(f"Khớp nhãn trên {count} mẫu, sai lệch xác suất lớn nhất {worst:.3g}")


def convert(path, output, val, name):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    keys = ("arch", "classes", "img_size", "mean", "std")
    if not isinstance(ck, dict) or not all(k in ck for k in (*keys, "model")):
        raise ValueError("Cần checkpoint đầy đủ từ trainer EffNet của dự án.")
    meta = {k: ck[k] for k in keys}
    if meta["arch"] not in {f"tf_efficientnetv2_{v}.in21k_ft_in1k" for v in "sml"}:
        raise ValueError(f"Kiến trúc không hỗ trợ: {meta['arch']}")
    size = meta["img_size"]
    shape = [1, 3, size, size]
    meta.update(shape=shape, layout="NCHW", dtype="float32", color="RGB",
                resize="bilinear", normalization="(pixel / 255 - mean) / std", output="softmax")
    net = timm.create_model(meta["arch"], pretrained=False, num_classes=len(meta["classes"]))
    net.load_state_dict(ck["model"])
    del ck
    net = torch.nn.Sequential(net, torch.nn.Softmax(dim=1)).eval()
    target = output / name
    if target.exists():
        raise FileExistsError(f"Đã có {target}. Chọn --output khác.")

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp) / name
        staging.mkdir()
        xml = staging / "model.xml"
        exported = torch.export.export(net, (torch.zeros(shape),))
        ir = ov.convert_model(exported)
        driver_metadata = {key: json.dumps(meta[key]) for key in DRIVER_METADATA_KEYS}
        ir.set_rt_info(json.dumps(driver_metadata), ["driver_effnet", "metadata"])
        ov.save_model(ir, str(xml), compress_to_fp16=False)
        verify(net, xml, meta, val)
        xml.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        staging.rename(target)
    print(f"Đã lưu {target / 'model.xml'} cùng model.bin và model.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "openvino_effnet")
    parser.add_argument("--name", help="Tên model của Driver Unit, ví dụ cam0_0 khi checkpoint là best.pth")
    parser.add_argument("--val", type=Path, help="Kiểm tra một ảnh mỗi lớp từ val của một model")
    args = parser.parse_args()
    src = args.source or Path(input("File .pth hoặc thư mục model: ").strip().strip('"'))
    paths = sorted(src.glob("*.pth")) if src.is_dir() else [src]
    if not paths or any(not path.is_file() or path.suffix.lower() != ".pth" for path in paths):
        parser.error("Cần file .pth hoặc thư mục chứa các file .pth.")
    if (args.name or args.val) and len(paths) != 1:
        parser.error("Khi dùng --name hoặc --val chỉ chọn một model.")
    if args.name is not None and not all(c.isascii() and (c.isalnum() or c == "_") for c in args.name):
        parser.error("--name chỉ nhận chữ, số và dấu gạch dưới.")
    errors = 0
    for path in paths:
        print(f"Đang chuyển {path}", flush=True)
        try:
            convert(path, args.output, args.val, args.name or path.stem)
        except Exception as exc:
            errors += 1
            print(f"Lỗi {path}: {exc}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
