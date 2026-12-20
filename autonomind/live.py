"""Private Xvfb display and bounded PNG snapshots for live observation."""
from __future__ import annotations

import os
import secrets
import select
import struct
import subprocess
import tempfile
import threading
import time
import zlib
from pathlib import Path


class LiveError(ValueError):
    pass


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def xwd_to_png(data: bytes) -> bytes:
    if len(data) < 100:
        raise LiveError('Display frame is incomplete')
    h = struct.unpack('>25I', data[:100])
    header, version, fmt, depth, width, height, _, order, _, _, _, bpp, stride = h[:13]
    if (version, fmt, depth, order, bpp, h[14], h[15], h[16]) != (7, 2, 24, 0, 32, 0xff0000, 0xff00, 0xff):
        raise LiveError('Unsupported display format')
    if not (1 <= width <= 1920 and 1 <= height <= 1080 and 100 <= header <= 65536 and width * 4 <= stride <= 7680 and h[19] <= 65536):
        raise LiveError('Invalid display dimensions')
    start = header + h[19] * 12
    if len(data) < start + stride * height:
        raise LiveError('Display frame is incomplete')
    rows = bytearray((width * 3 + 1) * height)
    for y in range(height):
        pixels = data[start + y * stride:start + y * stride + width * 4]
        row = bytearray(width * 3)
        row[0::3], row[1::3], row[2::3] = pixels[2::4], pixels[1::4], pixels[0::4]
        dest = y * (width * 3 + 1)
        rows[dest + 1:dest + 1 + width * 3] = row
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', ihdr) + _chunk(b'IDAT', zlib.compress(rows, 1)) + _chunk(b'IEND', b'')


class LiveDisplay:
    def __init__(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix='autonomind-display-')
        self.path = Path(self.tmp.name)
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.camera_lock = threading.Lock()
        self.cached: bytes | None = None
        self.cached_at = 0.0
        # FamilyWild matches the local X display without relying on xauth.
        fields = (b'', b'', b'MIT-MAGIC-COOKIE-1', secrets.token_bytes(16))
        auth = struct.pack('>H', 65535) + b''.join(struct.pack('>H', len(f)) + f for f in fields)
        self.authority = self.path / 'Xauthority'
        self.authority.write_bytes(auth)
        self.authority.chmod(0o600)
        read_fd, write_fd = os.pipe()
        try:
            self.process = subprocess.Popen(['Xvfb', '-displayfd', str(write_fd), '-screen', '0',
                                             '1024x768x24', '-nolisten', 'tcp', '-auth', str(self.authority),
                                             '-fbdir', str(self.path)], stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                            pass_fds=(write_fd,))
            os.close(write_fd)
            write_fd = -1
            if not select.select([read_fd], [], [], 15)[0]:
                raise LiveError('Xvfb did not start')
            number = os.read(read_fd, 32).strip().decode('ascii')
            if not number.isdigit():
                raise LiveError('Xvfb did not provide a display number')
            self.display = ':' + number
        except BaseException:
            self.close()
            raise
        finally:
            os.close(read_fd)
            if write_fd >= 0:
                os.close(write_fd)

    def environment(self) -> dict[str, str]:
        return {'AUTONOMIND_LIVE_DISPLAY': self.display, 'XAUTHORITY': str(self.authority)}

    def frame(self) -> bytes:
        with self.lock:
            if not self.process or self.process.poll() is not None:
                raise LiveError('Live display is not running')
            now = time.monotonic()
            if self.cached is None or now - self.cached_at >= 0.08:
                self.cached = xwd_to_png((self.path / 'Xvfb_screen0').read_bytes())
                self.cached_at = now
            return self.cached

    def close(self) -> None:
        with self.camera_lock, self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.tmp.cleanup()
