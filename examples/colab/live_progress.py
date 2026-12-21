"""Stream a benchmark subprocess into the notebook's Python output stream."""

import subprocess


def run_live(command, *, cwd, env):
    # Set these before the child imports tqdm. A terminating newline makes
    # each update readable immediately, including the last item in a batch.
    child_env = dict(
        env,
        TQDM_MININTERVAL="0",
        TQDM_MINITERS="1",
        TQDM_BAR_FORMAT="THINKRL|{n}|{total}|{desc}\n",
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
            for raw in child.stdout:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("THINKRL|"):
                    _, count, total, label = line.split("|", 3)
                    if label == "Running generate_until requests":
                        label = "Evaluation"
                    # tqdm also refreshes on metric changes and on close.
                    if line == last:
                        continue
                    last = line
                    if count.isdigit() and total.isdigit() and int(total):
                        pct = f"{100 * int(count) / int(total):.1f}".removesuffix(".0")
                        line = f"{label}  {count}/{total}  {pct}% done"
                    else:
                        line = f"{label}  {count}/{total}"
                print(line, flush=True)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
