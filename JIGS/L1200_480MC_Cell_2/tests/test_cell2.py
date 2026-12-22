"""Run from L1200_480MC_Cell_2 with python -m unittest discover -s tests."""
import importlib.util
import os
from pathlib import Path
import queue
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from cell2_runtime import CellRuntime, EventStore, WatchedPool

ROOT = Path(__file__).resolve().parents[1]


def station(n):
    path = ROOT / f"PC{n}/IS1200_Cell2_PC{n}.py"
    spec = importlib.util.spec_from_file_location(f"pc{n}", path)
    module = importlib.util.module_from_spec(spec)
    missing = "image_transfer cv2 numpy serial torch PIL ReadBarcode inspection_statistics comgrab3 patchcore.models.patchcore224 torchvision ultralytics"
    with patch.dict(sys.modules, {name: Mock() for name in missing.split()}), patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
        spec.loader.exec_module(module)
    return module.Main_Application


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, n):
        cls = station(n)
        app = cls.__new__(cls)
        app.PC_ID = f"PC{n}"
        with patch("os.makedirs"):
            app._init_runtime_monitoring()
        app.log_dir = str(self.root)
        app.after = Mock()
        app.ui_queue = queue.Queue()
        with patch.object(threading.Thread, "start"), patch.object(sys, "excepthook"), patch.object(threading, "excepthook"):
            app.init_cell()
        self.addCleanup(app.events.db.close)
        app.frame_lock = threading.Lock()
        app.latest_frames = {}
        return app

    def test_real_camera_ids_and_recovery(self):
        for n, cams in enumerate(([0,1,2,3,4,5,6,7,24],[12,13,14,15,16,17,18,19,26],[8,9,10,11,20,21,22,23,25]),1):
            a = self.make(n)
            for cam in cams:
                setattr(a, f"cam{cam}", cam)
            a.Init_camera = lambda index: None if index in (cams[0], cams[-1]) else Mock()
            a.camera_running = False
            a.init_all_cameras()
            self.assertEqual(a.ui_queue.get_nowait()["cam_ids"], [cams[0], cams[-1]])
            cap = Mock()
            setattr(a, f"cap{cam}", cap)
            a.is_black_image = lambda f: False
            a.is_too_bright = lambda f: False
            a.publish_frame(cam, cap, [1])
            self.assertNotIn(cam, a.faults)
            self.assertEqual(a.fresh_frame(cam), [1])
            a.frame_times[cam] -= 3
            self.assertIsNone(a.fresh_frame(cam))
            a.camera_down(cam, "Mất ảnh")
            self.assertIsNone(a.latest_frames[cam])
            a.publish_frame(cam, object(), [2])
            self.assertIsNone(a.fresh_frame(cam))

    def test_twenty_seconds(self):
        a = self.make(2)
        with patch("cell2_runtime.time.monotonic") as now:
            now.return_value = 5
            a.fault(26, "CAM", "CAM26 lỗi")
            a.fault(26, "CAM", "CAM26 lỗi")
            now.return_value = 24.9
            a.remind()
            self.assertEqual(len(a.events.batch()), 1)
            now.return_value = 25
            a.remind()
            a.recover(26, "Có ảnh")
            self.assertEqual([x["level"] for x in a.events.batch()], ["ERROR","ERROR","RECOVERED"])

    def test_both_workers_tcp(self):
        master = self.make(1)
        for n in [2,3]:
            w = self.make(n)
            w.PC1_IP = "127.0.0.1"
            w.log_event("ERROR", "CHECK", "Mất tín hiệu")
            with socket.socket() as listener:
                listener.bind((w.PC1_IP,0))
                listener.listen()
                listener.settimeout(3)
                w.master_log_port = listener.getsockname()[1]
                loop = threading.Thread(target=w.master_heartbeat_loop, daemon=True)
                loop.start()
                conn, addr = listener.accept()
                worker = threading.Thread(target=master._handle_log_heartbeat_client, args=(conn,addr), daemon=True)
                worker.start()
                try:
                    for _ in range(100):
                        if not w.events.batch():
                            break
                        time.sleep(.02)
                    self.assertFalse(w.events.batch())
                    self.assertTrue(master.remote_worker_connected[w.PC_ID])
                finally:
                    w.master_link_stop_event.set()
                    loop.join(2)
                    worker.join(3)
        text = next(self.root.glob("*PC1*.log")).read_text(encoding="utf8")
        self.assertEqual(text.count("Mất tín hiệu"),2)

    def test_replay_after_restart(self):
        w = self.make(3)
        w.log_event("ERROR","LOST","Mất camera")
        recovered = EventStore(self.root / "PC3_events.sqlite3")
        self.addCleanup(recovered.db.close)
        item, = recovered.batch()
        for _ in range(2):
            a = self.make(1)
            conn = Mock()
            a.receive_log(conn,"PC3",item)
            self.assertIn(item["id"].encode(),conn.sendall.call_args.args[0])
        self.assertEqual(next(self.root.glob("*PC1*.log")).read_text(encoding="utf8").count("Mất camera"),1)

    def test_reload_deferred_and_rollback(self):
        a = self.make(2)
        a.first = "old"
        a.reloading = True
        a.model_result.put((None, {"first":"new"}))
        a.begin_inspection()
        a.check_models()
        self.assertEqual(a.first,"old")
        a.inspecting = False
        with patch("cell2_runtime.messagebox"):
            a.check_models()
            self.assertEqual(a.first,"new")
            a.reloading = True
            a.model_result.put("Tệp XML lỗi")
            a.check_models()
            self.assertEqual(a.first,"new")

    def test_background_error(self):
        a = self.make(3)
        with WatchedPool(a,max_workers=1) as pool:
            pool.submit(int, "abc")
        self.assertIn("Dữ liệu không hợp lệ",a.events.batch()[0]["message"])

    def test_camera_unplug_and_usb_renumber(self):
        for n, cam in [(2, 26), (3, 25)]:
            app = self.make(n)
            app.camera_running = True
            app.MAX_RECONNECT = 3
            app.cam_reconnect_attempts = {cam: 0}
            app.CAM_LOCATION_REF = {f"cam{cam}": "USB"}
            app.resolve = Mock(return_value={f"cam{cam}": 17})
            old = Mock()
            old.read.return_value = (False, None)
            setattr(app, f"cap{cam}", old)
            app.latest_frames[cam] = "ảnh cũ"
            fresh = Mock()
            frame = Mock(size=9)
            frame.copy.return_value = "ảnh mới"
            fresh.read.return_value = (True, frame)
            app.is_black_image = app.is_too_bright = Mock(return_value=False)
            app.Init_camera = Mock(side_effect=[None, None, None, fresh])

            def pause(delay):
                if old.release.called and not fresh.read.called:
                    self.assertIsNone(app.fresh_frame(cam))
                if fresh.read.called or app.Init_camera.call_count > 4:
                    app.camera_running = False
            with patch("time.sleep", pause):
                app.camera_reader(cam)
            self.assertEqual(app.Init_camera.call_args.args, (17,))
            self.assertEqual(app.fresh_frame(cam), "ảnh mới")
            self.assertEqual([packet["level"] for packet in app.events.batch()],
                             ["ERROR", "ERROR", "RECOVERED"])

    def test_program_restart_guard(self):
        for n in range(1, 4):
            a = self.make(n)
            a.on_closing = Mock()
            with patch("cell2_runtime.messagebox") as boxes, patch.object(sys, "argv", [__file__]):
                boxes.askyesno.return_value = True
                a.inspecting = True
                a.reload_program()
                a.on_closing.assert_not_called()
                a.inspecting = False
                with patch.object(Path, "read_bytes", return_value=b"bad code!"):
                    a.reload_program()
                    a.on_closing.assert_not_called()
                a.reload_program()
                a.on_closing.assert_called_once()
                with patch("os.execv") as launch:
                    a.restart_if_requested()
                    launch.assert_called_once_with(sys.executable, [sys.executable, __file__])

    def test_image_write_failure(self):
        a = self.make(2)
        cv = Mock()
        cv.imwrite.return_value = False
        with patch.dict(sys.modules, {"cv2":cv}):
            self.assertFalse(a.save_checked("test/no.jpg", None))
        self.assertEqual(a.events.batch()[0]["code"], "IMAGE_SAVE_FAILED")
