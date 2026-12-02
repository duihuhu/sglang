import importlib.util
from pathlib import Path

import torch.nn as nn


HOOK_MANAGER_PATH = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/model_executor/hook_manager.py"
)
SPEC = importlib.util.spec_from_file_location("hook_manager_under_test", HOOK_MANAGER_PATH)
hook_manager = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(hook_manager)


class RecordingHook:
    def __init__(self):
        self.registered = []
        self.called = []

    def register_module(self, module_name, module):
        self.registered.append((module_name, module))

    def __call__(self, module, _inputs, _output):
        self.called.append(module)


def test_register_forward_hooks_passes_names_before_registration(monkeypatch):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
    hook = RecordingHook()
    monkeypatch.setattr(hook_manager, "resolve_callable", lambda _path: lambda _config: hook)

    hook_manager.register_forward_hooks(
        model,
        [
            {
                "name": "recording",
                "target_modules": ["model.layers.[01]", "model.layers.0"],
                "hook_factory": "unused:factory",
            }
        ],
    )

    assert [name for name, _module in hook.registered] == [
        "model.layers.0",
        "model.layers.1",
    ]
    model.model.layers[0](None)
    model.model.layers[1](None)
    assert hook.called == [model.model.layers[0], model.model.layers[1]]


def test_register_forward_hooks_keeps_plain_callable_compatible(monkeypatch):
    model = nn.Sequential(nn.Identity())
    calls = []

    def hook(module, _inputs, _output):
        calls.append(module)

    monkeypatch.setattr(hook_manager, "resolve_callable", lambda _path: lambda _config: hook)
    hook_manager.register_forward_hooks(
        model,
        [{"target_modules": ["0"], "hook_factory": "unused:factory"}],
    )
    model(None)
    assert calls == [model[0]]
