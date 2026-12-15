"""Flushed progress with stable phase IDs and request-localized display text."""
from contextlib import contextmanager
import threading
import time

from .lang import request_context, terminal_tr as tr


@contextmanager
def phase(name, detail="", *, interval=10):
    started = time.monotonic()
    finished = threading.Event()
    language = "en"
    label = tr(name)
    print(f"[phase] {label}{' · ' + detail if detail else ''}", flush=True)

    def heartbeat():
        with request_context(language):
            while not finished.wait(interval):
                print(f"[progress/{name}] " + tr("progress.elapsed", seconds=int(time.monotonic() - started)), flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    except BaseException:
        finished.set()
        thread.join()
        print("[phase] " + tr("progress.incomplete", name=label), flush=True)
        raise
    else:
        finished.set()
        thread.join()
        print("[phase] " + tr("progress.complete", name=label, seconds=time.monotonic() - started), flush=True)
