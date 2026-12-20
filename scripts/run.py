"""Supervise one ROS domain. Unity, the ROS bridge and grading are external."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from assets import verify
from paths import PLAN, ROOT, SHARE

TOOLS = SHARE / 'scripts'
PYTHON = '/usr/bin/python3'
stopping = False


def stop(*_):
    global stopping
    stopping = True


class Patrol:
    def __init__(self, trial):
        self.trial = trial
        self.processes = {}
        self.files = {}
        self.warned = set()

    def start(self, label, command, vision=False):
        log = self.trial / ('console.txt' if label == 'driver' else label + '.log')
        self.files[label] = log
        env = os.environ.copy()
        if vision:
            env.pop('PYTHONPATH', None)
            env.pop('PYTHONHOME', None)
            env['YOLO_CONFIG_DIR'] = str(Path(env['PATROL_RAM']) / label)
        with log.open('xb') as out:
            self.processes[label] = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT,
                                                     stdin=subprocess.DEVNULL, env=env)

    def check(self):
        if stopping:
            raise InterruptedError
        for name, process in self.processes.items():
            if process.poll() is not None:
                if name in ('siren', 'camera', 'dashboard') and 'driver' in self.processes:
                    if name not in self.warned:
                        print(f'{name} closed. Check {self.files[name]}', file=sys.stderr)
                        self.warned.add(name)
                    continue
                tail = self.files[name].read_text(errors='replace')[-1800:]
                raise RuntimeError(f'{name} stopped. See {self.files[name]}\n{tail}')

    def wait_ready(self, condition, timeout, what):
        deadline = time.monotonic() + timeout
        while not condition():
            self.check()
            if time.monotonic() > deadline:
                raise TimeoutError(f'{what} failed to start. Logs: {self.trial}')
            time.sleep(.1)
        self.check()

    def shutdown(self):
        # Stop the only Ackermann publisher first. Do not touch an external bridge.
        driver = self.processes.get('driver')
        if driver and driver.poll() is None:
            driver.terminate()
            try:
                driver.wait(timeout=2)
            except subprocess.TimeoutExpired:
                driver.kill()
        for p in self.processes.values():
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic()+2
        for p in self.processes.values():
            try:
                p.wait(timeout=max(.05, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def serve(stack, port, browser, siren):
    from live_feed import prepare, ID
    from http.client import HTTPConnection

    # Never connect to someone else's dashboard.
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1', port))
        except OSError:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
            print(f'Dashboard port busy. Using {port}.')
    prepare(stack.trial, PLAN)
    stack.start('dashboard', [PYTHON, '-Bu', str(TOOLS/'patrol_console.py'),
                              '--no-browser', '--port', str(port)])

    def ready():
        client = HTTPConnection('127.0.0.1', port, timeout=.5)
        try:
            client.request('GET', '/live-info')
            response = client.getresponse()
            return response.status == 200 and json.loads(response.read(512)).get('workspace') == ID
        except (OSError, ValueError, AttributeError):
            return False
        finally:
            client.close()

    stack.wait_ready(ready, 15, 'Dashboard')
    stack.start('camera', [PYTHON, '-Bu', str(TOOLS/'live_camera.py')])
    url = f'http://127.0.0.1:{port}/live'
    print('Live dashboard:', url)
    if browser and shutil.which('xdg-open'):
        subprocess.Popen(['xdg-open', url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if siren and shutil.which('aplay'):
        stack.start('siren', [PYTHON, '-Bu', str(TOOLS/'patrol_siren.py'),
                              str(stack.trial/'alerts.jsonl'), str(os.getpid())])


def start(binary, gui, browser, siren, photos, port, device):
    if not 1024 <= int(port) <= 65535:
        raise ValueError('Use a port between 1024 and 65535')
    venv = Path(os.getenv('PATROL_VENV', Path.home()/'.local/share/campus_patrol/vision'))
    python = str(venv/'bin/python')
    if not os.access(python, os.X_OK):
        raise SystemExit('Run bash install.sh first. Missing vision Python: ' + python)
    if not os.access(binary, os.X_OK):
        raise SystemExit('ROS package build missing: ' + binary)
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    domain = int(os.getenv('ROS_DOMAIN_ID', '0'))
    # A single writer per user and ROS domain, even across different installs.
    lock = os.open(f'/dev/shm/campus_patrol_{os.getuid()}_{domain}.lock',
                   os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A patrol is already running in this ROS domain')
    files = list(verify(SHARE/'assets'))
    trial = ROOT / datetime.now().strftime('signal_stop_%Y%m%d_%H%M%S')
    trial.mkdir()
    print('Patrol log:', trial)
    (trial/'inputs.sha256').write_text(''.join(f'{sha}  {p}\n' for sha, p in files))
    with TemporaryDirectory(dir='/dev/shm', prefix='campus_patrol_') as temp:
        ram = Path(temp)
        os.environ.update(PATROL_TRIAL=str(trial), PATROL_RAM=temp, PATROL_DEVICE=device,
                          WS5_BATCH='1', WS5_MISSIONS='1', WS5_OBSTACLES='1', WS5_CONES='1',
                          WS5_PEOPLE='1', WS5_SIGNAL_WATCH='1', WS5_LIVE=str(int(gui)),
                          WS5_EVENT_PHOTOS=str(int(photos)), OMP_NUM_THREADS='1',
                          OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONNOUSERSITE='1',
                          YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', MPLBACKEND='Agg')
        # paths was imported before the per-run temporary directory was created.
        import paths
        paths.RAM, paths.TRIAL = ram, trial
        stack = Patrol(trial)
        try:
            stack.start('voxel', [binary])
            stack.wait_ready(lambda: 'Nav2 VoxelLayer ready' in stack.files['voxel'].read_text(),
                             20, 'Voxel layer')
            stack.start('signals', [python, '-Bu', str(TOOLS/'signal_watch.py')], vision=True)
            stack.start('cones', [python, '-Bu', str(TOOLS/'cone_watch.py')], vision=True)
            if gui:
                serve(stack, port, browser, siren)
            stack.wait_ready(lambda: (ram/'ws5_signal_ready').is_file() and
                             (trial/'cone_events.json').is_file(), 120, 'YOLO')
            print('Vision and Nav2 ready. Waiting for ROS sensor messages.')
            stack.start('driver', [PYTHON, '-Bu', str(TOOLS/'course_driver.py')])
            driver = stack.processes['driver']
            while not stopping and driver.poll() is None:
                try:
                    driver.wait(timeout=.3)
                except subprocess.TimeoutExpired:
                    if driver.poll() is None:
                        stack.check()
            if not stopping and driver.returncode:
                stack.check()
        except InterruptedError:
            pass
        finally:
            stack.shutdown()
            result = trial/'result.json'
            if result.exists():
                print('Driver result:', json.loads(result.read_text())['reason'])
            else:
                result.write_text(json.dumps({'reason': 'requested_stop' if stopping else 'startup_failure'}))
            print('Saved', trial)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    start(sys.argv[1], *(arg == 'true' for arg in sys.argv[2:6]), int(sys.argv[6]), sys.argv[7])
