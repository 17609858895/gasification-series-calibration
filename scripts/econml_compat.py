"""Compatibility shim: econml 0.17 passes `ensure_all_finite` (sklearn >= 1.6) to
sklearn validation helpers; the local sklearn 1.5 expects `force_all_finite`.
Import this module before using econml."""
import sys

import sklearn.utils.validation as _v


def _wrap(fn):
    def inner(*args, ensure_all_finite=None, **kw):
        if ensure_all_finite is not None:
            kw["force_all_finite"] = ensure_all_finite
        return fn(*args, **kw)
    return inner


_PATCH = {_v.check_array: _wrap(_v.check_array), _v.check_X_y: _wrap(_v.check_X_y)}

import econml  # noqa: E402
import econml.dml  # noqa: E402,F401
import econml.grf  # noqa: E402,F401

for name, mod in list(sys.modules.items()):
    if name.startswith("econml") and mod is not None:
        for attr in ("check_array", "check_X_y"):
            f = getattr(mod, attr, None)
            if f in _PATCH:
                setattr(mod, attr, _PATCH[f])
