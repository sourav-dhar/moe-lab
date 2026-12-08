"""Plugin registry for experiment arms.

Every module in this package (except names starting with ``_``) may define

    runs()   -> {run_name: run_dict}      same shape as ``experiments.balance_runs()``
    waves()  -> {wave_name: [run_name]}   optional; merged into ``tools/modal_app.WAVES``

so a new technique adds one file here and never edits ``experiments.py``.  Run names must be unique across the whole
repo: ``store.cached`` returns the old result when a name is reused, which would silently overwrite a finding.
"""
import importlib
import pkgutil


def _modules():
    return [importlib.import_module(f'{__name__}.{m.name}') for m in pkgutil.iter_modules(__path__)
            if not m.name.startswith('_')]


def runs(existing=()):
    out = {}
    for m in _modules():
        if not hasattr(m, 'runs'):
            continue
        for name, cfg in m.runs().items():
            if name in out or name in existing:
                raise ValueError(f'duplicate run name {name!r} (module {m.__name__}): run names must be unique')
            out[name] = cfg
    return out


def waves():
    out = {}
    for m in _modules():
        for name, names in (m.waves() if hasattr(m, 'waves') else {}).items():
            if name in out:
                raise ValueError(f'duplicate wave name {name!r} (module {m.__name__})')
            out[name] = list(names)
    return out
