"""Bounded parallel range transport for the same checksum-verified Mistral loader."""

from concurrent.futures import ThreadPoolExecutor
import subprocess
from collections import deque
import stream_mistral as original
from confirm400 import generate

CHUNK = 4 * 1024 * 1024


def fetch(start):
    model, rev = original.MODELS["mistral"]
    end = min(start + CHUNK, original.SIZE) - 1
    url = (
        f"https://huggingface.co/{model}/resolve/{rev}/model.safetensors?download=true"
    )
    import time

    buf = bytearray()
    for trial in range(40):
        pos = start + len(buf)
        proc = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "20",
                "--max-filesize",
                str(end - pos + 1),
                "-r",
                f"{pos}-{end}",
                url,
            ],
            capture_output=True,
        )
        if proc.returncode in (0, 18, 28, 56) and proc.stdout:
            buf.extend(proc.stdout)
        else:
            time.sleep(min(trial + 1, 10))
        if len(buf) == end - start + 1:
            return buf
        if len(buf) > end - start + 1:
            break
    raise ValueError(f"Wrong range length at {start}")


class Ranges(original.Stream):
    def __init__(self):
        super().__init__()
        self.executor = ThreadPoolExecutor(max_workers=10)
        self.pending = deque()
        self.next_byte = 0
        self.chunk = memoryview(b"")
        self.fill()

    def fill(self):
        while len(self.pending) < 24 and self.next_byte < original.SIZE:
            self.pending.append(self.executor.submit(fetch, self.next_byte))
            self.next_byte += CHUNK

    def read(self, n):
        buf = bytearray(n)
        view = memoryview(buf)
        while view:
            if not self.chunk:
                self.chunk = memoryview(self.pending.popleft().result())
                self.fill()
            count = min(len(view), len(self.chunk))
            view[:count] = self.chunk[:count]
            self.chunk = self.chunk[count:]
            view = view[count:]
        self.at += n
        self.hash.update(buf)
        if self.at == original.SIZE:
            self.executor.shutdown()
        return buf


from pathlib import PosixPath
import confirm400
import errno

pending_writes = {}


class BatchPath(PosixPath):
    def write_text(self, text, *args, **kwargs):
        try:
            return super().write_text(text, *args, **kwargs)
        except OSError as e:
            if e.errno != errno.ENOSPC or self.suffix != ".tmp":
                raise
            pending_writes[str(self)] = text
            print("Queued in memory until GPU unload", self.name, flush=True)
            return len(text)

    def replace(self, target):
        if str(self) in pending_writes:
            return target
        try:
            return super().replace(target)
        except OSError as e:
            if e.errno != errno.ENOSPC:
                raise
            pending_writes[str(self)] = self.read_text()
            return target


if __name__ == "__main__":
    original.Stream = Ranges
    confirm400.ROOT = BatchPath(confirm400.ROOT)
    try:
        generate("mistral")
    finally:
        if pending_writes:
            import gc, time
            import mlx.core as mx

            gc.collect()
            mx.clear_cache()
            for name, text in pending_writes.items():
                path = PosixPath(name)
                while True:
                    try:
                        path.write_text(text)
                        path.replace(path.with_suffix(".json"))
                        break
                    except OSError as e:
                        if e.errno != errno.ENOSPC:
                            raise
                        time.sleep(10)
