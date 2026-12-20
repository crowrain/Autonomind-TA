"""Send one constrained camera key to the private OA display."""
import ctypes
import sys
import time

KEYS = {'left': 0xff51, 'up': 0xff52, 'right': 0xff53, 'down': 0xff54}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in KEYS:
        return 2
    x = ctypes.CDLL('libX11.so.6')
    xtest = ctypes.CDLL('libXtst.so.6')
    x.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x.XKeysymToKeycode.restype = ctypes.c_ubyte
    x.XFlush.argtypes = [ctypes.c_void_p]
    x.XCloseDisplay.argtypes = [ctypes.c_void_p]
    xtest.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
    display = x.XOpenDisplay(None)
    if not display:
        return 1
    try:
        key = x.XKeysymToKeycode(display, KEYS[sys.argv[1]])
        if not key or not xtest.XTestFakeKeyEvent(display, key, 1, 0):
            return 1
        x.XFlush(display)
        time.sleep(0.15)
        if not xtest.XTestFakeKeyEvent(display, key, 0, 0):
            return 1
        x.XFlush(display)
    finally:
        x.XCloseDisplay(display)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
