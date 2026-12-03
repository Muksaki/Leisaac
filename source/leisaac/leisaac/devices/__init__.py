from .device_base import DeviceBase

__all__ = ["DeviceBase", "SO101Leader", "BiSO101Leader", "Se3Keyboard"]


def __getattr__(name):
    if name in ("SO101Leader", "BiSO101Leader"):
        from .lerobot import BiSO101Leader, SO101Leader

        return {"SO101Leader": SO101Leader, "BiSO101Leader": BiSO101Leader}[name]
    if name == "Se3Keyboard":
        from .keyboard import Se3Keyboard

        return Se3Keyboard
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
