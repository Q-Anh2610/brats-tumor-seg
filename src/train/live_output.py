"""Hiện log tiến trình con trực tiếp trong notebook, không đợi train kết thúc."""

from __future__ import annotations

import re
import signal
import subprocess


def run_live(command: list[str]) -> None:
    """Truyền stdout/stderr vào output Colab; dừng cả tiến trình khi người dùng ngắt."""
    print("Bắt đầu tiến trình; log được hiển thị trực tiếp.", flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
        progress = {}
        try:
            for line in process.stdout:
                # Giữ tiến độ 0/10/20/.../100%, tránh hàng nghìn dòng tqdm trong notebook.
                match = re.match(r"^\s*(Train|Val):\s*(\d+)%", line)
                if match:
                    stage, percent = match.group(1), int(match.group(2))
                    previous = progress.get(stage, -10)
                    if percent < previous:
                        previous = -10
                    if percent < 100 and percent < previous + 10:
                        continue
                    progress[stage] = percent
                print(line, end="", flush=True)
            code = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                try:
                    process.send_signal(signal.SIGINT)
                    process.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            print("Đã ngắt. Tiếp tục bằng checkpoint của epoch đã lưu gần nhất.", flush=True)
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)
