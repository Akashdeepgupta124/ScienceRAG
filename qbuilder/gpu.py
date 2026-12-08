"""GPU readings from nvidia-smi. Without an NVIDIA GPU there are simply none."""
import subprocess
import threading
import time
from contextlib import contextmanager

from .trace import record

FIELDS = {"utilization": "utilization.gpu", "memory_mb": "memory.used", "memory_total_mb": "memory.total",
          "temperature": "temperature.gpu", "watts": "power.draw"}
INTERVAL = 2  # seconds between readings
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def number(text):
    """Some laptops report "[N/A]" for power."""
    try:
        return float(text)
    except ValueError:
        return None


def read():
    """The current reading, or None."""
    command = ["nvidia-smi", f"--query-gpu={','.join(FIELDS.values())}", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    values = output.stdout.splitlines()[0].split(",")
    return dict(zip(FIELDS, map(number, map(str.strip, values))))


@contextmanager
def watch():
    """Record a reading every few seconds while the enclosed work runs."""
    finished = threading.Event()

    def sample():
        while reading := read():
            record("INSERT OR IGNORE INTO gpu VALUES (?, ?, ?, ?, ?)",
                   (time.time(), reading["utilization"], reading["memory_mb"], reading["temperature"], reading["watts"]))
            if finished.wait(INTERVAL):
                return

    threading.Thread(target=sample, daemon=True).start()
    try:
        yield
    finally:
        finished.set()
