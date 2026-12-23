import copy
import os
from pathlib import Path

import yaml

DEFAULT_ENV = {"DATA_ROOT": "~/datasets", "OUT_ROOT": "~/weedseg_runs"}


def _expand(v):
    if isinstance(v, str):
        for k, d in DEFAULT_ENV.items():
            os.environ.setdefault(k, d)
        return os.path.expanduser(os.path.expandvars(v))
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Carga un YAML; la clave `base:` (ruta relativa) se fusiona primero. Overrides 'a.b=valor'."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("base")), cfg)
    for o in overrides or []:
        key, val = o.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return _expand(cfg)
