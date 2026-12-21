"""Windows clipboard with full save/restore.

pyperclip only sees text, so borrowing the clipboard for a paste used to wipe
a copied image or file. paste() snapshots every memory-backed format; copy()
takes text or such a snapshot. Everything written here is marked to stay out
of Win+V history and cloud sync.
"""

import contextlib
import ctypes
import time
from ctypes import wintypes as wt

CF_UNICODETEXT = 13
# GDI handles and owner-drawn formats aren't memory blocks. Images still
# survive: Windows offers every bitmap as CF_DIB too.
_SKIP = {2, 3, 9, 14, 0x80, 0x81, 0x82, 0x83, 0x8E}
# OLE bookkeeping: pointers into the source app, meaningless as bytes
_SKIP_NAMES = {"DataObject", "Ole Private Data", "FileContents"}
_PRIVATE = {
    "ExcludeClipboardContentFromMonitorProcessing": b"\0\0\0\0",
    "CanIncludeInClipboardHistory": b"\0\0\0\0",
    "CanUploadToCloudClipboard": b"\0\0\0\0",
}
_GMEM_MOVEABLE = 0x0002

_u = ctypes.WinDLL("user32", use_last_error=True)
_k = ctypes.WinDLL("kernel32", use_last_error=True)


def _sig(fn, res, *args):
    fn.restype, fn.argtypes = res, args


_sig(_u.OpenClipboard, wt.BOOL, wt.HWND)
_sig(_u.CloseClipboard, wt.BOOL)
_sig(_u.EmptyClipboard, wt.BOOL)
_sig(_u.EnumClipboardFormats, wt.UINT, wt.UINT)
_sig(_u.GetClipboardData, wt.HANDLE, wt.UINT)
_sig(_u.SetClipboardData, wt.HANDLE, wt.UINT, wt.HANDLE)
_sig(_u.RegisterClipboardFormatW, wt.UINT, wt.LPCWSTR)
_sig(_u.GetClipboardFormatNameW, ctypes.c_int, wt.UINT, wt.LPWSTR, ctypes.c_int)
_sig(
    _u.CreateWindowExW, wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
)
_sig(_u.DestroyWindow, wt.BOOL, wt.HWND)
_sig(_k.GlobalAlloc, wt.HGLOBAL, wt.UINT, ctypes.c_size_t)
_sig(_k.GlobalFree, wt.HGLOBAL, wt.HGLOBAL)
_sig(_k.GlobalLock, wt.LPVOID, wt.HGLOBAL)
_sig(_k.GlobalUnlock, wt.BOOL, wt.HGLOBAL)
_sig(_k.GlobalSize, ctypes.c_size_t, wt.HGLOBAL)

Snapshot = dict[int, bytes]


@contextlib.contextmanager
def _open():
    # SetClipboardData needs an owner window; a hidden one is enough
    hwnd = _u.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, None, None, None, None)
    try:
        for _ in range(50):  # another app may hold the clipboard for a moment
            if _u.OpenClipboard(hwnd):
                break
            time.sleep(0.01)
        else:
            raise OSError("clipboard is busy")
        try:
            yield
        finally:
            _u.CloseClipboard()
    finally:
        _u.DestroyWindow(hwnd)


def _skipped(fmt: int) -> bool:
    if fmt in _SKIP or 0x200 <= fmt <= 0x3FF:
        return True
    name = ctypes.create_unicode_buffer(128)
    return bool(_u.GetClipboardFormatNameW(fmt, name, 128)) and name.value in _SKIP_NAMES


def paste() -> Snapshot:
    """Every restorable format on the clipboard, as bytes."""
    data: Snapshot = {}
    with _open():
        fmt = 0
        while fmt := _u.EnumClipboardFormats(fmt):
            handle = None if _skipped(fmt) else _u.GetClipboardData(fmt)
            size = _k.GlobalSize(handle) if handle else 0
            pointer = _k.GlobalLock(handle) if size else None
            if pointer:
                try:
                    data[fmt] = ctypes.string_at(pointer, size)
                finally:
                    _k.GlobalUnlock(handle)
    return data


def _put(fmt: int, data: bytes) -> bool:
    handle = _k.GlobalAlloc(_GMEM_MOVEABLE, max(1, len(data)))
    pointer = _k.GlobalLock(handle) if handle else None
    if not pointer:
        return False
    ctypes.memmove(pointer, data, len(data))
    _k.GlobalUnlock(handle)
    if _u.SetClipboardData(fmt, handle):  # the system owns the memory now
        return True
    _k.GlobalFree(handle)
    return False


def copy(value: str | Snapshot) -> None:
    if isinstance(value, str):
        value = {CF_UNICODETEXT: (value + "\0").encode("utf-16-le")}
    with _open():
        _u.EmptyClipboard()
        if not value:
            return
        ok = [_put(fmt, data) for fmt, data in value.items()]
        for name, data in _PRIVATE.items():
            fmt = _u.RegisterClipboardFormatW(name)
            if fmt not in value:
                _put(fmt, data)
    if not any(ok):
        raise OSError("could not write to the clipboard")
