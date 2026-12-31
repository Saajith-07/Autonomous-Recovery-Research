import os
import sys
import json
import signal
import fcntl
import subprocess

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Dashboard/live_runs"

OUT.mkdir(parents=True, exist_ok=True)

with (OUT / ".controller.lock").open("a") as lock:

    try:
        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        sys.exit("Another live dashboard run is active.")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    folder = OUT / run_id
    folder.mkdir()

    def status(state, **extra):
        payload = {
            "run_id": run_id,
            "state": state,
            "launcher_pid": os.getpid(),
            "updated_at": datetime.now().isoformat(),
            **extra
        }

        temp = folder / "status.tmp"
        temp.write_text(json.dumps(payload, indent=2))
        temp.replace(folder / "status.json")

    env = os.environ.copy()
    env["DASHBOARD_LIVE_RUN_ID"] = run_id

    status("starting")

    print("Live dashboard run:", run_id, flush=True)

    try:
        process = subprocess.Popen(
            [
                sys.executable, "-u",
                str(ROOT / "Dashboard/live_demo_controller.py")
            ],
            cwd=str(ROOT),
            env=env,
            start_new_session=True
        )

        status("running", controller_pid=process.pid)

        try:
            code = process.wait()
        except KeyboardInterrupt:
            status("stopping")
            process.send_signal(signal.SIGINT)
            code = process.wait()

        result_file = folder / "results.json"

        passed = False

        if code == 0 and result_file.is_file():
            result = json.loads(result_file.read_text())
            passed = bool(result.get("all_passed"))

        status(
            "completed" if passed else "failed_or_interrupted",
            exit_code=code,
            verified=passed
        )

        sys.exit(0 if passed else 1)

    except Exception as exc:
        status("failed", error=str(exc))
        raise
