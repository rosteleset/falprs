"""Exercise GlitchTip reporting through the service binary and a loopback envelope receiver."""

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("FALPRS_BIN", ROOT / "target/release/falprs")).resolve()
pytestmark = pytest.mark.skipif(os.environ.get("FALPRS_IMPL") == "cpp", reason="Rust service integration")


def wait_for(check, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.025)
    raise AssertionError(f"timed out waiting for {check}")


class Receiver(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_port}"
        self.dsn = f"http://public@127.0.0.1:{self.server_port}/prefix/42"
        self.reports = []
        self.release = threading.Event()
        self.release.set()

    def report(self, operation, reason=None, stream=None):
        return next((r for r in self.reports if r["fingerprint"][0] == operation
                     and (reason is None or r["fingerprint"][1] == reason)
                     and (stream is None or r.get("tags", {}).get("stream_id") == stream)), None)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.startswith("/drop-callback"):
            return
        if self.path.startswith("/reject-callback"):
            self.send_error(503)
            return
        assert self.path == "/prefix/api/42/envelope/"
        assert self.headers["Content-Type"] == "application/x-sentry-envelope"
        assert "sentry_key=public" in self.headers["X-Sentry-Auth"]
        header, item, payload = body.splitlines()
        report = json.loads(payload)
        assert json.loads(header)["event_id"] == report["event_id"]
        assert json.loads(item) == {"type": "event", "length": len(payload)}
        self.server.reports.append(report)
        self.server.release.wait()
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/timeout"):
            time.sleep(0.6)
        images = {"/face": "einstein_001.jpg", "/plate": "test_001.jpg"}
        name = images.get(self.path.split("?")[0])
        if name is None:
            self.send_response(401)
            self.end_headers()
            return
        image = (ROOT / "tests/images" / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Length", str(len(image)))
        self.end_headers()
        self.wfile.write(image)


@pytest.fixture
def receiver():
    with Receiver() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.release.set()
            server.shutdown()
            thread.join()


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def config(directory, settings="", service_port=None, db=None):
    api, monitor = service_port or port(), port()
    if db:
        text = (ROOT / "tests/test_config.toml").read_text().replace("/tmp/test_falprs", str(directory))
        text = text.replace("9071", str(api)).replace("9072", str(monitor))
        text = re.sub(r'postgresql://test_falprs:123@localhost:5432/test_(frs|lprs)', rf'host={db} user=postgres dbname=\1', text)
        text = re.sub(r'^update-interval = ".*?"', 'update-interval = "200ms"', text, flags=re.M)
        text = re.sub(r'^level = ".*?"', 'level = "none"', text, flags=re.M)
        text += '\n[inference]\nshared-memory = false\n'
    else:
        text = f"[server]\nport = {api}\nmonitor-port = {monitor}\n"
        for logger in ("default", "lprs", "frs"):
            text += f'[logging.{logger}]\nfile = "@stderr"\nlevel = "trace"\n'
    path = directory / "config.toml"
    path.write_text(text + settings)
    return path, f"http://127.0.0.1:{api}"


@contextmanager
def running(path, url):
    with (path.parent / "stderr").open("w+") as output:
        process = subprocess.Popen([BINARY, "-c", path], cwd=path.parent, stderr=output)
        try:
            def ready():
                if process.poll() is not None:
                    output.seek(0)
                    pytest.fail(output.read())
                try:
                    return requests.get(url + "/ping", timeout=1).ok
                except requests.ConnectionError:
                    return False
            wait_for(ready)
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise


def setting(dsn):
    return f'\n[glitchtip]\ndsn = "{dsn}"\n'


def failed_start(path, env=None):
    start = time.monotonic()
    failed = subprocess.run([BINARY, "-c", path], cwd=path.parent, env=env, capture_output=True, timeout=8)
    elapsed = time.monotonic() - start
    assert failed.returncode != 0 and b"listen" in failed.stderr
    return elapsed, failed.stderr


def assert_delivery_budget(responsive, stalled):
    # Subtract normal service teardown and allow for process scheduling on the test host.
    assert 1.5 < stalled - responsive < 2.5, (responsive, stalled)


def test_startup_and_command_scope(tmp_path, receiver):
    for dsn in (None, "invalid", f"http://public@127.0.0.1:{port()}/1"):
        path, url = config(tmp_path, setting(dsn) if dsn else "")
        with running(path, url):
            pass
        assert (tmp_path / "stderr").read_text().count("invalid GlitchTip DSN") == int(dsn == "invalid")
    path, _ = config(tmp_path, setting(receiver.dsn))
    for args in (["--version"], ["check-configs"], ["check-configs", "--fix"]):
        subprocess.run([BINARY, "-c", path, *args], cwd=tmp_path, capture_output=True, timeout=5, check=True)
    path.write_text("[server\n")
    failed = subprocess.run([BINARY, "-c", path], capture_output=True, timeout=5)
    assert failed.returncode and b"invalid config" in failed.stderr
    assert not receiver.reports

    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        path, _ = config(tmp_path, setting(receiver.dsn), busy.getsockname()[1])
        responsive, _ = failed_start(path)
        assert len(receiver.reports) == 1
        assert receiver.reports[0]["level"] == "fatal"
        assert receiver.reports[0]["fingerprint"][1] == "address in use"
        receiver.release.clear()
        stalled, _ = failed_start(path)
        assert len(receiver.reports) == 2
        assert_delivery_budget(responsive, stalled)


@pytest.mark.parametrize("node_ip", [None, "192.0.2.12", "2001:db8::13"])
def test_node_ip_tag(tmp_path, receiver, node_ip):
    settings = setting(receiver.dsn)
    if node_ip is not None:
        settings += f'node-ip = "{node_ip}"\n'
    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        path, _ = config(tmp_path, settings, busy.getsockname()[1])
        failed_start(path)
    report, = receiver.reports
    assert report["fingerprint"] == ["Run service", "address in use"]
    assert report.get("tags", {}) == ({"node_ip": node_ip} if node_ip else {})


def test_fatal_startup_with_slow_dns(tmp_path, receiver):
    resolver = tmp_path / "slow_dns.so"
    subprocess.run(["cc", "-shared", "-fPIC", ROOT / "tests/slow_glitchtip_dns.c", "-o", resolver, "-ldl"], check=True)
    env = {key: value for key, value in os.environ.items() if key.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}
    env["LD_PRELOAD"] = str(resolver)
    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        path, _ = config(tmp_path, setting(receiver.dsn), busy.getsockname()[1])
        responsive, _ = failed_start(path, env)
        assert len(receiver.reports) == 1
        path.write_text(path.read_text().replace(receiver.dsn, receiver.dsn.replace("127.0.0.1", "slow-glitchtip.test")))
        stalled, stderr = failed_start(path, env)
    assert b"GlitchTip DNS lookup started" in stderr
    assert b"GlitchTip DNS lookup finished" not in stderr
    assert_delivery_budget(responsive, stalled)


@pytest.fixture(scope="module")
def database():
    """A private PostgreSQL cluster reached only through its Unix socket."""
    if os.geteuid() == 0 or not shutil.which("pg_config"):
        pytest.skip("requires local PostgreSQL binaries and a non-root user")
    binaries = Path(subprocess.check_output(["pg_config", "--bindir"], text=True).strip())
    if not (binaries / "initdb").exists():
        pytest.skip("PostgreSQL server tools unavailable")
    with tempfile.TemporaryDirectory(prefix="falprs-pg-") as directory:
        data = Path(directory) / "data"
        subprocess.run([binaries / "initdb", "-D", data, "-U", "postgres", "--no-locale", "-A", "trust"], check=True, capture_output=True)
        ctl = [binaries / "pg_ctl", "-D", data, "-w"]
        subprocess.run([*ctl, "-l", data / "server.log", "-o", f"-F -h '' -k {directory} -p 5432", "start"], check=True)
        try:
            for db in ("lprs", "frs"):
                sql(directory, "postgres", f"CREATE DATABASE {db}")
                for migration in sorted((ROOT / "sql" / db).glob("*.sql")):
                    sql(directory, db, migration.read_text())
            yield directory
        finally:
            subprocess.run([*ctl, "-m", "immediate", "stop"], check=True)


def sql(directory, db, command):
    return subprocess.run(["psql", "-XAt", "-v", "ON_ERROR_STOP=1", "-h", directory, "-p", "5432", "-U", "postgres", "-d", db],
                          input=command, text=True, capture_output=True, check=True).stdout.strip()


def post(url, method, body, status, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = requests.post(f"{url}/{method}", json=body, headers=headers, timeout=8)
    assert response.status_code == status, response.text
    return response


@pytest.mark.parametrize(("api", "table", "column"), [
    ("lprs", "vstreams", "ext_id"),
    ("frs", "video_streams", "vstream_ext"),
])
def test_add_stream_reports_normalized_id(tmp_path, receiver, database, api, table, column):
    path, url = config(tmp_path, setting(receiver.dsn), db=database)
    sql(database, api, f"alter table {table} add constraint test_stream_id check ({column} <> '42')")
    try:
        with running(path, url):
            for stream_id in (42, "42"):
                post(f"{url}/{api}/api", "addStream", {"streamId": stream_id}, 500)
    finally:
        sql(database, api, f"alter table {table} drop constraint test_stream_id")
    fingerprint = [f"{api.upper()} add stream", "SQLSTATE 23514"]
    tags = [r["tags"] for r in receiver.reports if r["fingerprint"] == fingerprint]
    assert tags == [{"stream_group": "1", "stream_id": "42"}] * 2


def test_frame_failures(tmp_path, receiver, database):
    secret = "private-frame-marker"
    sql(database, "lprs", """update default_vstream_config set config = config || '{"logs-level":"none"}'::jsonb""")
    token = sql(database, "lprs", "insert into vstream_groups(group_name, auth_token) values ('second', uuid_generate_v4()) returning auth_token").splitlines()[0]
    for group, source in [(1, "timeout"), (2, "timeout")]:
        stream_config = json.dumps({"logs-level": "none", "screenshot-url": f"{receiver.url}/{source}?{secret}",
                                    "capture-timeout": "100ms", "max-capture-error-count": 1, "delay-after-error": "0s"})
        sql(database, "lprs", f"insert into vstreams(id_group, ext_id, config) values ({group}, 'same_id', '{stream_config}')")
    frs_config = json.dumps({"logs-level": "none", "capture-timeout": "100ms", "max-capture-error-count": 1})
    sql(database, "frs", f"insert into video_streams(id_group, vstream_ext, config) values (1, 'same_id', '{frs_config}')")
    path, url = config(tmp_path, setting(receiver.dsn), db=database)
    with running(path, url):
        api = url + "/lprs/api"
        for auth in (None, token):
            post(api, "startWorkflow", {"streamId": "same_id"}, 204, auth)
        wait_for(lambda: len([r for r in receiver.reports if r["fingerprint"] == ["Acquire frame", "request timeout"]]) == 2)
        assert {r["tags"]["stream_group"] for r in receiver.reports if r["fingerprint"][0] == "Acquire frame"} == {"1", "2"}
        post(url + "/frs/api", "processFrame", {"streamId": "same_id", "url": receiver.url + "/timeout?" + secret}, 204)
        wait_for(lambda: len([r for r in receiver.reports if r["fingerprint"] == ["Acquire frame", "request timeout"]]) == 3)
        post(url + "/frs/api", "processFrame", {"streamId": "same_id", "url": receiver.url + "/401?" + secret}, 204)
        wait_for(lambda: receiver.report("Acquire frame", "HTTP 401", "same_id"))
        bad = {"screenshotUrl": "data:image/jpeg;base64,!" + secret, "extra": secret, "streamId": "same_id"}
        post(api, "detectVehicleFootprints", bad, 400)
        report = wait_for(lambda: receiver.report("Acquire frame", "invalid Base64 image"))
        assert report["tags"] == {"stream_group": "1"}
        assert secret not in json.dumps(receiver.reports)
        assert "Error decoding image" not in (tmp_path / "logs/lprs-log.txt").read_text()

        # A broken cache refresh still serves its previous snapshot. Restore the table for other tests.
        sql(database, "lprs", "alter table vstream_groups rename to temporarily_unavailable")
        try:
            wait_for(lambda: receiver.report("lprs.caches.groups", "SQLSTATE 42P01"))
            post(api, "listStreams", {}, 200, token)
        finally:
            sql(database, "lprs", "alter table temporarily_unavailable rename to vstream_groups")


def test_delivery_pressure_at_shutdown(tmp_path, receiver, database):
    path, url = config(tmp_path, setting(receiver.dsn), db=database)
    api = url + "/lprs/api"
    bad = {"screenshotUrl": "data:image/jpeg;base64,!"}

    def shutdown_time(stall):
        with running(path, url) as service:
            if stall:
                receiver.release.clear()
            baseline = len(receiver.reports)
            post(api, "detectVehicleFootprints", bad, 400)
            wait_for(lambda: len(receiver.reports) > baseline)
            # Send more than the 256 queue slots. Keep the responsive control drained between batches.
            for batch in range(5):
                for _ in range(64):
                    post(api, "detectVehicleFootprints", bad, 400)
                if not stall:
                    wait_for(lambda: len(receiver.reports) >= baseline + 1 + 64 * (batch + 1))
            start = time.monotonic()
            service.terminate()
            assert service.wait(timeout=6) == 0
            return time.monotonic() - start

    responsive = shutdown_time(stall=False)
    stalled = shutdown_time(stall=True)
    assert_delivery_budget(responsive, stalled)
    # Release an in-flight delivery during graceful exit and observe the next queued report, too.
    receiver.release.set()
    with running(path, url) as service:
        receiver.release.clear()
        baseline = len(receiver.reports)
        post(api, "detectVehicleFootprints", bad, 400)
        wait_for(lambda: len(receiver.reports) > baseline)
        post(api, "detectVehicleFootprints", bad, 400)
        service.terminate()
        receiver.release.set()
        assert service.wait(timeout=4) == 0
        assert len(receiver.reports) >= baseline + 2


def test_recognition_storage_and_callback_failures(tmp_path, receiver, database):
    try:
        available = requests.get("http://127.0.0.1:8000/v2/health/ready", timeout=1).ok
    except requests.ConnectionError:
        available = False
    if not available:
        pytest.skip("requires the local FALPRS inference models on Triton")
    path, url = config(tmp_path, setting(receiver.dsn), db=database)
    plate_config = json.dumps({"logs-level": "none", "screenshot-url": receiver.url + "/plate",
                               "callback-url": receiver.url + "/drop-callback?private-target", "delay-between-frames": "300ms"})
    sql(database, "lprs", f"insert into vstreams(id_group, ext_id, config) values (1, 'plate', '{plate_config}')")
    sql(database, "lprs", "alter table events_log add constraint test_reject_event check (false) not valid")
    face_config = json.dumps({"logs-level": "none", "delay-between-frames": "300ms"})
    sql(database, "frs", f"""insert into video_streams(id_group, vstream_ext, url, callback_url, config)
                             values (1, 'face', '{receiver.url}/face', '{receiver.url}/reject-callback?private-target', '{face_config}')""")
    try:
        with running(path, url):
            post(url + "/lprs/api", "startWorkflow", {"streamId": "plate"}, 204)
            wait_for(lambda: receiver.report("Store licence plate event", "SQLSTATE 23514", "plate"), 30)
            wait_for(lambda: receiver.report("Deliver licence plate callback", stream="plate"))
            face = post(url + "/frs/api", "registerFace", {"streamId": "face", "url": receiver.url + "/face"}, 200)
            assert face.json()["data"]["faceId"] > 0
            post(url + "/frs/api", "motionDetection", {"streamId": "face", "start": True}, 204)
            wait_for(lambda: receiver.report("Deliver face callback", "HTTP 503", "face"), 30)
            sql(database, "frs", "alter table log_faces add constraint test_reject_event check (false) not valid")
            wait_for(lambda: receiver.report("Store face recognition event", "SQLSTATE 23514", "face"), 30)
        assert "private-target" not in json.dumps(receiver.reports)
        assert receiver.url not in json.dumps(receiver.reports)
    finally:
        sql(database, "frs", "alter table log_faces drop constraint if exists test_reject_event")
        sql(database, "lprs", "alter table events_log drop constraint test_reject_event")
