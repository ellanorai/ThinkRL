"""Stream a benchmark subprocess into the notebook's Python output stream."""

import math
import os
from queue import Empty, Queue
import subprocess
from threading import Thread


def duration(seconds):
    hours, rest = divmod(int(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def stream_lines(stream, idle_timeout):
    if not idle_timeout:
        yield from stream
        return
    lines = Queue()

    def reader():
        try:
            for line in stream:
                lines.put(line)
        finally:
            lines.put(None)

    Thread(target=reader, daemon=True).start()
    while True:
        try:
            line = lines.get(timeout=idle_timeout)
        except Empty as exc:
            raise TimeoutError(f"No benchmark output for {idle_timeout} seconds") from exc
        if line is None:
            return
        yield line


def run_live(command, *, cwd, env, emit=None, idle_timeout=None):
    # Set these before the child imports tqdm. A terminating newline makes
    # each update readable immediately, including the last item in a batch.
    child_env = dict(
        env,
        TQDM_MININTERVAL="0",
        TQDM_MINITERS="1",
        TQDM_BAR_FORMAT="THINKRL|{n}|{total}|{elapsed_s}|{desc}\n",
        PYTHONUNBUFFERED="1",
    )
    last = None
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    ) as child:
        try:
            for raw in stream_lines(child.stdout, idle_timeout):
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("THINKRL|"):
                    _, count, total, elapsed, label = line.split("|", 4)
                    if label == "Running generate_until requests":
                        label = "Evaluation"
                    # tqdm also refreshes on metric changes and on close.
                    if (label, count, total) == last:
                        continue
                    last = (label, count, total)
                    if count.isdigit() and total.isdigit() and int(total):
                        done, size = int(count), int(total)
                        pct = f"{100 * done / size:.1f}".removesuffix(".0")
                        seconds = float(elapsed)
                        # Evaluation reports several answers together. Use the phase average
                        # so consecutive answers in one batch do not imply a near-zero ETA.
                        remaining = "--:--:--"
                        if done:
                            remaining = duration(math.ceil(seconds * max(0, size - done) / done))
                        line = (
                            f"{label}  {count}/{total}  {pct}% done  |  "
                            f"Elapsed {duration(seconds)}  |  Est. remaining {remaining}"
                        )
                    else:
                        line = f"{label}  {count}/{total}"
                if emit is None:
                    print(line, flush=True)
                else:
                    emit(line)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)
        except BaseException:
            if child.poll() is None:
                # A Windows venv launcher can own a separate GPU worker process.
                if os.name == "nt" and idle_timeout:
                    subprocess.run(["taskkill.exe", "/PID", str(child.pid), "/T", "/F"], capture_output=True)
                if child.poll() is None:
                    child.kill()
            raise
