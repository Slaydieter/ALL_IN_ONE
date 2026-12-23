"""Giám sát và bảo trì dùng chung cho ba máy Cell 2."""
import json
import os
import queue
import shutil
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import tkinter as tk
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

REMINDER = 20
FRAME_TIMEOUT = 2.0
BATCH = 20


class EventStore:
    """PC con giữ bản tin chưa ACK. PC1 lưu ID đã nhận qua các lần khởi động."""
    def __init__(self, path):
        self.lock = threading.Lock()
        self.memory = OrderedDict()
        self.db = None
        try:
            db = sqlite3.connect(str(path), timeout=0.25, check_same_thread=False)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS pending (id TEXT UNIQUE, body TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS received (id TEXT PRIMARY KEY, at INTEGER)")
            db.execute("DELETE FROM received WHERE at < ?", (time.time() - 30 * 86400,))
            db.commit()
            self.db = db
        except sqlite3.Error as exc:
            print(f"[ERROR] Không mở được nhật ký {path}, tạm lưu trong RAM: {exc}")

    def put(self, payload):
        with self.lock:
            if self.db:
                try:
                    with self.db:
                        self.db.execute("INSERT INTO pending VALUES (?,?)",
                                        (payload["id"], json.dumps(payload, ensure_ascii=False)))
                    return
                except sqlite3.Error as exc:
                    print(f"[ERROR] Không ghi được log chờ gửi: {exc}")
            self.memory[payload["id"]] = payload

    def batch(self):
        with self.lock:
            rows = []
            if self.db:
                rows = [json.loads(row[0]) for row in self.db.execute(
                    "SELECT body FROM pending ORDER BY rowid LIMIT ?", (BATCH,))]
            return (rows + list(self.memory.values())[:BATCH])[:BATCH]

    def ack(self, ids):
        if not ids:
            return
        with self.lock:
            if self.db:
                with self.db:
                    self.db.executemany("DELETE FROM pending WHERE id=?", [(i,) for i in ids])
            for i in ids:
                self.memory.pop(i, None)

    def receive(self, key, write):
        with self.lock:
            if self.db:
                if self.db.execute("SELECT 1 FROM received WHERE id=?", (key,)).fetchone():
                    return
                write()
                with self.db:
                    self.db.execute("INSERT INTO received VALUES (?,?)", (key, time.time()))
            elif key not in self.memory:
                write()
                self.memory[key] = True


class WatchedPool(ThreadPoolExecutor):
    def __init__(self, owner, **kwargs):
        super().__init__(**kwargs)
        self.owner = owner

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)

        def finished(done):
            if not done.cancelled() and done.exception() is not None:
                self.owner.report_exception("Tác vụ nền " + getattr(fn, "__name__", "AI"), done.exception())
        future.add_done_callback(finished)
        return future


class CellRuntime:
    def init_cell(self):
        self.start_history = OrderedDict()
        self.events = EventStore(Path(self.log_dir) / (self.PC_ID + "_events.sqlite3"))
        self.health_lock = threading.RLock()
        self.faults = {}
        self.recent = OrderedDict()
        self.frame_times = {}
        self.camera_ids = ()
        self.usb_lock = threading.Lock()
        self.last_scan = -float("inf")
        self.usb_map = {}
        self.lifecycle = threading.Lock()
        self.inspecting = False
        self.reloading = False
        self.closing = False
        self.restart_requested = False
        self.model_result = queue.Queue()
        self.snapshot = None
        self.started = time.monotonic()
        sys.excepthook = self.fatal_error
        threading.excepthook = lambda args: self.report_exception(
            "Luồng " + args.thread.name, args.exc_value)
        self.after(250, self.check_models)
        threading.Thread(target=self.watch_health, daemon=True, name="CellHealth").start()

    def fatal_error(self, typ, exc, tb):
        if typ not in (KeyboardInterrupt, SystemExit):
            self.report_exception("Chương trình dừng bất thường", exc, "CRITICAL")
            # Give the heartbeat one last chance. Unacknowledged events stay in SQLite.
            if self.PC_ID != "PC1" and self.master_link_connected:
                until = time.monotonic() + 1.2
                while time.monotonic() < until and self.events.batch():
                    time.sleep(.05)
        sys.__excepthook__(typ, exc, tb)

    def report_callback_exception(self, typ, exc, tb):
        self.report_exception("Giao diện", exc)

    def report_exception(self, where, exc, level="ERROR"):
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            return
        trace = traceback.extract_tb(exc.__traceback__)
        place = f"{trace[-1].name}, dòng {trace[-1].lineno}" if trace else where
        reason = {FileNotFoundError: "Không tìm thấy tệp", PermissionError: "Không đủ quyền",
                  TimeoutError: "Quá thời gian chờ", KeyError: "Thiếu khóa cấu hình",
                  IndexError: "Chỉ số vượt danh sách", AttributeError: "Thiếu thuộc tính",
                  ValueError: "Dữ liệu không hợp lệ", ConnectionError: "Mất kết nối"}.get(
                      type(exc), "Không hoàn thành được thao tác")
        self.log_event(level, "EXCEPTION",
                       f"{where} | {place} | {reason} ({type(exc).__name__}: {exc})")

    def allow_log(self, level, code, message):
        if level not in ("ERROR", "WARNING", "CRITICAL"):
            return True
        key = (code, str(message)[:512])
        now = time.monotonic()
        with self.health_lock:
            if now - self.recent.get(key, -REMINDER) < REMINDER:
                return False
            self.recent[key] = now
            self.recent.move_to_end(key)
            if len(self.recent) > 2048:
                self.recent.popitem(last=False)
            return True

    def log_event(self, level, code, message, source=None, send_remote=True):
        if not self.allow_log(level, code, message):
            return
        message = str(message)[:3000]
        cycle = vars(self).get("current_cycle_id")
        if self.inspecting and cycle and level in ("ERROR", "CRITICAL", "WARNING"):
            message += f" | Chu kỳ {cycle}"
        if self.PC_ID == "PC1":
            return self._write_log_line(source or self.PC_ID, level, code, message)
        self._write_local_log(level, code, message)
        if send_remote:
            self.events.put(dict(type="LOG", pc=self.PC_ID, id=uuid.uuid4().hex, level=level,
                                 code=code, message=message, ts=datetime.now().isoformat(timespec="milliseconds")))

    def receive_log(self, conn, pc, packet):
        event_id = packet.get("id")
        def write():
            text = str(packet.get("message", ""))
            if packet.get("ts"):
                text = f"[{packet['ts']}] {text}"
            self._write_log_line(pc, packet.get("level", "INFO"), packet.get("code", "REMOTE"), text)
        if not event_id:  # máy con phiên bản cũ
            write()
            return
        self.events.receive(f"{pc}:{event_id}", write)
        self._socket_send_json_line(conn, {"type": "LOG_ACK", "id": event_id})

    def fault(self, key, code, message):
        with self.health_lock:
            if key in self.faults:
                return
            now = time.monotonic()
            self.faults[key] = [code, message, now, now]
            self.recent.pop((code, message[:512]), None)
            self.log_event("ERROR", code, message)

    def recover(self, key, message):
        with self.health_lock:
            old = self.faults.pop(key, None)
            if old:
                self.log_event("RECOVERED", old[0] + "_OK",
                               f"{message} | Gián đoạn {time.monotonic()-old[2]:.1f} giây")

    def remind(self, reconnect=False):
        now = time.monotonic()
        with self.health_lock:
            for entry in self.faults.values():
                code, message, since, last = entry
                if reconnect or now - last >= REMINDER:
                    self.log_event("ERROR", code, f"Vẫn lỗi sau {int(now-since)} giây | {message}")
                    entry[3] = now

    def watch_health(self):
        while not self.closing:
            time.sleep(0.5)
            try:
                now = time.monotonic()
                with self.health_lock:
                    for cam in self.camera_ids:
                        if now - self.frame_times.get(cam, self.camera_start) > FRAME_TIMEOUT:
                            self.camera_down(cam, "Không có ảnh mới trong 2 giây", "CAMERA_FRAME_STALE")
                self.remind()
            except Exception as exc:
                self.report_exception("Giám sát thiết bị", exc)

    def reconnect_index(self, cam):
        # Windows có thể đổi thứ tự thiết bị sau khi cắm lại USB.
        with self.usb_lock:
            if time.monotonic() - self.last_scan >= 1:
                self.usb_map = self.resolve(self.CAM_LOCATION_REF)
                self.last_scan = time.monotonic()
            index = self.usb_map.get(f"cam{cam}")
            setattr(self, f"cam{cam}", index)
            return index

    def camera_down(self, cam, reason, code="CAMERA_DISCONNECTED"):
        with self.health_lock:
            with self.frame_lock:
                self.latest_frames[cam] = None
                self.frame_times.pop(cam, None)
            self.fault(cam, code, f"CAM{cam} | {reason}. Kiểm tra nguồn và dây USB.")

    def publish_frame(self, cam, cap, frame):
        with self.health_lock:
            if getattr(self, f"cap{cam}", None) is not cap:
                return
            if cam in self.faults and (self.is_black_image(frame) or self.is_too_bright(frame)):
                return
            with self.frame_lock:
                self.latest_frames[cam] = frame.copy()
                self.frame_times[cam] = time.monotonic()
            if cam in self.faults:
                self.recover(cam, f"CAM{cam} đã đọc được ảnh mới hợp lệ")
            return True

    def fresh_frame(self, cam):
        # Caller holds frame_lock.
        age = time.monotonic() - self.frame_times.get(cam, -float("inf"))
        return self.latest_frames.get(cam) if age <= FRAME_TIMEOUT else None

    def save_checked(self, path, image):
        import cv2
        try:
            if not cv2.imwrite(path, image):
                raise OSError("Không ghi được ảnh")
        except Exception as exc:
            self.log_event("ERROR", "IMAGE_SAVE_FAILED",
                           f"Không lưu được ảnh tại {Path(path).parent}. Kiểm tra dung lượng và quyền ghi | {exc}")
            return False
        return True

    def add_reload(self, bar):
        menu = tk.Menu(bar, tearoff=False)
        def refresh():
            busy = self.reloading or self.closing
            menu.entryconfigure(0, state="disabled" if busy else "normal",
                                label="Đang nạp model…" if self.reloading else "Reload model")
            menu.entryconfigure(1, state="disabled" if busy or self.busy() else "normal")
        menu.configure(postcommand=refresh)
        menu.add_command(label="Reload model", command=self.reload_models)
        menu.add_command(label="Reload chương trình", command=self.reload_program)
        bar.add_cascade(label="Reload", menu=menu)
        self.reload_menu = menu

    def handle_command(self, conn, data, markets):
        payload = json.loads(data) if data.startswith("{") else None
        if payload is None:
            # Barcode thuần khi kiểm tra độc lập.
            if data != "PM_OK":
                self.queue_inspection(data, f"LEGACY-{self.PC_ID}-{datetime.now():%Y%m%d%H%M%S%f}")
            return
        if payload.get("type") == "SET_MARKET":
            self.apply_market_mode(self._normalize_market(payload.get("market")),
                                   persist=True, reload_reference=True)
            return
        if payload.get("type") != "START_CYCLE":
            raise ValueError("Lệnh không hợp lệ")
        reply = self.accept_start(payload, markets)
        conn.settimeout(0.5)
        conn.sendall((json.dumps(reply) + "\n").encode())

    def accept_start(self, payload, markets):
        """Chỉ luồng nhận lệnh gọi hàm này. Ghi nhớ trước khi gửi ACK."""
        cycle = payload.get("cycle_id")
        barcode = payload.get("barcode")
        market = payload.get("market")
        reply = dict(type="START_CYCLE_NACK", pc=self.PC_ID, cycle_id=cycle)
        if not all(isinstance(x, str) and x.strip() for x in (cycle, barcode)) or market not in markets:
            return dict(reply, reason="Sai mã chu kỳ, barcode hoặc thị trường")
        key = (barcode, market)
        if cycle in self.start_history:
            previous, result = self.start_history[cycle]
            if previous != key:
                return dict(reply, reason="Trùng mã chu kỳ nhưng khác dữ liệu")
            return result
        try:
            if not self.apply_market_mode(market, persist=True, reload_reference=True):
                raise ValueError(f"Không nạp được cấu hình thị trường {market}")
            self.queue_inspection(barcode.strip(), cycle)
            reply["type"] = "START_CYCLE_ACK"
        except Exception as exc:
            reply["reason"] = str(exc)
            self.log_event("ERROR", "START_BLOCKED", f"Từ chối chu kỳ {cycle}: {exc}")
        self.start_history[cycle] = (key, reply)
        if len(self.start_history) > 128:
            self.start_history.popitem(last=False)
        return reply

    def busy(self):
        return self.inspecting or any(vars(self).get(k, False) for k in
            ("stop", "gui_kq", "guithVT1", "guithVT2", "gui_kqdocbarcode",
             "ng_confirm_in_progress", "ng_confirm_pending", "reading_barcode"))

    def begin_inspection(self):
        with self.lifecycle:
            if self.closing:
                return False
            self.inspecting = True
            return True

    def prepare_models(self, initial=False):
        import numpy as np
        options = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
        snapshot = tempfile.TemporaryDirectory(prefix=self.PC_ID + "_cell2_", **options)
        models = {}
        try:
            for name, path in self.openvino_paths().items():
                try:
                    target = Path(snapshot.name) / name / Path(path).name
                    shutil.copytree(path, target)
                    models[name] = self.load_model(str(target))
                except Exception as exc:
                    if not initial and (getattr(self, name, None) is not None or "_PM" not in name):
                        raise RuntimeError(f"Không nạp được {name} từ {path}: {exc}") from exc
                    if "_PM" not in name:
                        self.fault(name, "MODEL_LOAD_ERROR", f"Không mở được {name} tại {path}: {exc}")
                    else:
                        self.log_event("WARNING", "PM_MODEL_MISSING", f"Thiếu model PM {name}. Máy đang chạy RUN.")
                    models[name] = None

            def warm(item):
                name, model = item
                if model is None:
                    return
                try:
                    result = model.predict(np.zeros((224, 224, 3), dtype=np.uint8),
                                           imgsz=224, verbose=False)
                    if not result or result[0].probs is None:
                        raise ValueError("Không có xác suất phân loại")
                except Exception as exc:
                    if not initial:
                        raise RuntimeError(f"Chạy thử {name} thất bại: {exc}") from exc
                    self.fault(name, "MODEL_WARMUP_ERROR", f"Chạy thử {name} thất bại: {exc}")

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(warm, models.items()))
            for name, path in self.patchcore_paths().items():
                model = self.load_model_patchcore(path)
                if model is None:
                    if not initial:
                        raise RuntimeError(f"Không nạp được {name} tại {path}")
                    self.fault(name, "PATCHCORE_LOAD_ERROR", f"Thiếu model {name} tại {path}")
                models[name] = model
            return snapshot, models
        except Exception:
            models.clear()
            snapshot.cleanup()
            raise

    def activate_models(self, bundle):
        snapshot, models = bundle
        previous = self.snapshot
        vars(self).update(models)
        self.snapshot = snapshot
        if previous:
            for key, model in models.items():
                if model is not None:
                    self.recover(key, f"Đã nạp lại {key}")
            threading.Thread(target=previous.cleanup, daemon=True).start()

    def reload_models(self):
        if self.reloading or self.closing:
            return
        self.reloading = True
        self.log_event("INFO", "RELOAD_START", "Đang nạp và chạy thử model mới.")
        def load():
            try:
                self.model_result.put(self.prepare_models())
            except Exception as exc:
                self.model_result.put(str(exc))
        threading.Thread(target=load, daemon=True, name="ReloadModels").start()

    def check_models(self):
        if self.closing:
            return
        try:
            if self.reloading:
                with self.lifecycle:
                    if self.busy():
                        return
                    result = self.model_result.get_nowait()
                    if not isinstance(result, str):
                        self.activate_models(result)
                    self.reloading = False
                if isinstance(result, str):
                    self.log_event("ERROR", "RELOAD_FAILED", f"Giữ model cũ. {result}")
                    messagebox.showerror("Giữ model cũ", result, parent=self)
                else:
                    self.log_event("INFO", "RELOAD_DONE", "Đã chuyển sang bộ model mới.")
                    messagebox.showinfo("Reload", "Đã nạp lại model.", parent=self)
        except queue.Empty:
            pass
        finally:
            self.after(250, self.check_models)

    def reload_program(self):
        if self.closing or self.reloading:
            return
        if not messagebox.askyesno("Reload chương trình",
                f"Khởi động lại {self.PC_ID}? Camera và cổng COM sẽ kết nối lại.",
                parent=self, default="no"):
            return
        try:
            for path in (Path(sys.argv[0]), Path(__file__)):
                compile(path.read_bytes(), str(path), "exec")
        except (OSError, SyntaxError, ValueError) as exc:
            self.log_event("ERROR", "RESTART_FAILED", f"Không khởi động lại được. Kiểm tra mã nguồn: {exc}")
            messagebox.showerror("Lỗi mã nguồn", str(exc), parent=self)
            return
        with self.lifecycle:
            if not self.busy() and not self.reloading:
                self.closing = self.restart_requested = True
        if not self.restart_requested:
            messagebox.showwarning("Reload", "Hãy đợi kết thúc chu kỳ kiểm tra.", parent=self)
            return
        self.log_event("INFO", "RESTART", f"Đang khởi động lại {self.PC_ID}.")
        self.on_closing()

    def restart_if_requested(self):
        if self.restart_requested:
            for key in (*self.openvino_paths(), *self.patchcore_paths()):
                vars(self).pop(key, None)
            if self.snapshot:
                try:
                    self.snapshot.cleanup()
                except OSError as exc:
                    self.report_exception("Dọn bản sao tạm của model", exc)
            os.execv(sys.executable, [sys.executable, *sys.argv])

# Địa chỉ LAN dùng chung cho lệnh, ảnh, kết quả và giám sát.
PC1_HOST = "192.168.50.10"
COMMAND_PORT = 23456
WORKERS = {"PC2": "192.168.50.11", "PC3": "192.168.50.12"}
START_ATTEMPTS = 3
START_WINDOW = 3.0


def read_command(conn, timeout=1.0):
    """Một lệnh mỗi kết nối. Hỗ trợ JSON cũ không kết thúc bằng xuống dòng."""
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while len(buf) < 4096:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Quá hạn nhận lệnh")
        conn.settimeout(remaining)
        part = conn.recv(4096 - len(buf))
        if not part:
            if not buf:
                return ""
            raise ValueError("Gói lệnh chưa đầy đủ")
        buf.extend(part)
        if not buf.lstrip().startswith(b"{"):
            return buf.decode().strip()
        if buf.rstrip().endswith(b"}") or b"\n" in buf:
            data = buf.decode().strip()
            json.loads(data)
            return data
    raise ValueError("Lệnh quá dài")


def start_worker(app, pc, host, payload, deadline):
    cycle = payload["cycle_id"]
    target = f"{pc} {host}:{COMMAND_PORT} | Chu kỳ {cycle}"
    reason = "Hết thời gian chờ"
    for attempt in range(1, START_ATTEMPTS + 1):
        if app.closing or app.current_cycle_id != cycle:
            return False
        left = deadline - time.monotonic()
        if left <= 0:
            break
        try:
            end = time.monotonic() + min(left, 0.9)
            with socket.create_connection((host, COMMAND_PORT), timeout=min(left, 0.9)) as conn:
                conn.settimeout(max(0.001, end - time.monotonic()))
                conn.sendall((json.dumps(payload) + "\n").encode())
                ack = json.loads(read_command(conn, end - time.monotonic()))
            if not isinstance(ack, dict) or ack.get("pc") != pc or ack.get("cycle_id") != cycle:
                raise ValueError("Sai tên máy hoặc mã chu kỳ")
            if ack.get("type") == "START_CYCLE_NACK":
                reason = ack.get("reason", "Máy từ chối")
                break
            if ack.get("type") != "START_CYCLE_ACK":
                raise ValueError("Phản hồi không hợp lệ")
            app.log_event("INFO", "START_ACK", f"{target} | Đã nhận việc kiểm tra, lần {attempt}")
            return True
        except (OSError, ValueError) as exc:
            reason = str(exc) or "Không có phản hồi"
            if attempt < START_ATTEMPTS:
                app.log_event("WARNING", "START_RETRY",
                              f"{target} | Chưa có xác nhận ({reason}). Thử lần {attempt+1}")
                time.sleep(0.1)
    app.log_event("ERROR", "START_FAILED",
                  f"{target} | Chưa đồng bộ: {reason}. Kiểm tra mạng và chương trình {pc}.")
    return False


def dispatch_start(app, payload):
    deadline = time.monotonic() + START_WINDOW
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pc: pool.submit(start_worker, app, pc, host, payload, deadline)
                for pc, host in WORKERS.items()}
        missing = [pc for pc, job in jobs.items() if not job.result()]
    if not missing:
        app.log_event("INFO", "START_SYNCED", f"Hai máy đã xác nhận chu kỳ {payload['cycle_id']}")
    return not missing
