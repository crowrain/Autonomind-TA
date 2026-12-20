"""Send constrained camera gestures to the private OA display."""
import ctypes
import sys
import time

KEYS = {'left': 0xff51, 'up': 0xff52, 'right': 0xff53, 'down': 0xff54}


def main() -> int:
    if len(sys.argv) not in (2, 4):
        return 2
    action = sys.argv[1]
    if len(sys.argv) == 2 and action not in (*KEYS, 'zoom-in', 'zoom-out'):
        return 2
    if len(sys.argv) == 4:
        if action != 'pan':
            return 2
        try:
            dx, dy = int(sys.argv[2]), int(sys.argv[3])
        except ValueError:
            return 2
        if not (-300 <= dx <= 300 and -300 <= dy <= 300) or not (dx or dy):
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
    xtest.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
    xtest.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
    display = x.XOpenDisplay(None)
    if not display:
        return 1
    try:
        if action in ('zoom-in', 'zoom-out'):
            button = 4 if action == 'zoom-in' else 5
            if not xtest.XTestFakeMotionEvent(display, -1, 512, 384, 0):
                return 1
            if not xtest.XTestFakeButtonEvent(display, button, 1, 0):
                return 1
            if not xtest.XTestFakeButtonEvent(display, button, 0, 0):
                return 1
            x.XFlush(display)
        else:
            directions = ([action] if action in KEYS else
                          (['left' if dx > 0 else 'right'] if dx else []) +
                          (['up' if dy > 0 else 'down'] if dy else []))
            keys = [x.XKeysymToKeycode(display, KEYS[d]) for d in directions]
            if any(not key for key in keys):
                return 1
            pressed = []
            try:
                for key in keys:
                    if not xtest.XTestFakeKeyEvent(display, key, 1, 0):
                        return 1
                    pressed.append(key)
                x.XFlush(display)
                time.sleep(0.15 if action in KEYS else min(0.2, max(0.06, max(abs(dx), abs(dy)) / 800)))
            finally:
                for key in pressed:
                    xtest.XTestFakeKeyEvent(display, key, 0, 0)
                x.XFlush(display)
    finally:
        x.XCloseDisplay(display)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
