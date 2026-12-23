import json
import socket
import threading
import unittest
from collections import OrderedDict
from unittest.mock import Mock, patch

import cell2_runtime as rt
from test_cell2 import station


class StartTests(unittest.TestCase):
    def setUp(self):
        self.msg = dict(type="START_CYCLE", cycle_id="A", market="1199", barcode="xyz")
        self.master = Mock(closing=False, current_cycle_id="A")

    def worker(self, n):
        cls = station(n)
        app = cls.__new__(cls)
        app.PC_ID = f"PC{n}"
        app.start_history = OrderedDict()
        app.apply_market_mode = Mock(return_value=True)
        app.queue_inspection = Mock()
        app.log_event = Mock()
        return app

    def test_hosts(self):
        self.assertEqual(rt.PC1_HOST, "192.168.50.10")
        self.assertEqual(rt.WORKERS, {"PC2": "192.168.50.11", "PC3": "192.168.50.12"})
        self.assertEqual(rt.COMMAND_PORT, 23456)

    def test_parallel_lost_ack(self):
        barrier = threading.Barrier(2, timeout=2)
        workers = {n: self.worker(n) for n in (2, 3)}
        sockets = {}
        for n in workers:
            server = socket.socket()
            self.addCleanup(server.close)
            server.bind(("127.0.0.1", 0))
            server.listen()
            server.settimeout(2)
            sockets[rt.WORKERS[f"PC{n}"]] = server

        def serve(n, server):
            for i in range(2 if n == 2 else 1):
                with server.accept()[0] as conn:
                    data = rt.read_command(conn)
                    if not i:
                        barrier.wait()
                    # PC2 đã nhận việc nhưng ACK đầu tiên bị mất.
                    workers[n].handle_command(Mock() if n == 2 and not i else conn, data, ["1199"])

        connect = socket.create_connection
        def local(addr, timeout):
            return connect(sockets[addr[0]].getsockname(), timeout)

        with rt.ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(serve, n, s) for n, s in zip(workers, sockets.values())]
            with patch("socket.create_connection", side_effect=local) as dial:
                self.assertTrue(rt.dispatch_start(self.master, self.msg))
                self.assertEqual(dial.call_count, 3)
            for job in jobs:
                job.result()
        for worker in workers.values():
            worker.queue_inspection.assert_called_once_with("xyz", "A")
            worker.apply_market_mode.assert_called_once()

    def test_rejected_and_duplicate(self):
        worker = self.worker(2)
        worker.apply_market_mode.return_value = False
        for msg in (self.msg, dict(self.msg, barcode="different"), dict(self.msg, market="unknown")):
            self.assertEqual(worker.accept_start(msg, ["1199"])["type"], "START_CYCLE_NACK")
        worker.queue_inspection.assert_not_called()

    def test_failed_and_wrong_ack(self):
        with patch("socket.create_connection", side_effect=ConnectionRefusedError("offline")) as dial:
            self.assertFalse(rt.dispatch_start(self.master, self.msg))
            self.assertEqual(dial.call_count, 6)
        with patch("socket.create_connection") as dial:
            conn = dial.return_value.__enter__.return_value
            conn.recv.return_value = json.dumps(dict(type="START_CYCLE_ACK", pc="PC2", cycle_id="old")).encode()
            self.assertFalse(rt.dispatch_start(self.master, self.msg))
            self.master.current_cycle_id = "new"
            dial.reset_mock()
            self.assertFalse(rt.dispatch_start(self.master, self.msg))
            dial.assert_not_called()

    def test_partial_and_idle(self):
        sock = Mock()
        sock.recv.side_effect = [b'{"a":', b'1}']
        self.assertEqual(json.loads(rt.read_command(sock)), {"a": 1})
        a, b = socket.socketpair()
        with a, b, self.assertRaises(socket.timeout):
            rt.read_command(a, 0.02)
