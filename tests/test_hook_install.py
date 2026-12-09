"""The executor hook must fire on the entry point ComfyUI actually calls.

ComfyUI's main.py calls ``PromptExecutor.execute_async`` directly; patching only
``execute`` left ``hook.current_prompt`` empty and every save lost its metadata.
"""

import asyncio
import types

import pytest

from ComfyUI_SaveImageWithMetaDataUniversal import saveimage_unimeta as pkg


def _fake_execution(with_async):
    seen = []

    class PromptExecutor:
        def execute(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):  # noqa: B006
            seen.append("execute")

    if with_async:

        async def execute_async(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):  # noqa: B006
            seen.append("execute_async")
            return "ran"

        PromptExecutor.execute_async = execute_async

    mod = types.SimpleNamespace(PromptExecutor=PromptExecutor, get_input_data=lambda *a, **k: None)
    return mod, seen


@pytest.mark.parametrize("with_async", [True, False])
def test_install_hooks_patches_called_entry_point(monkeypatch, with_async):
    calls = []
    monkeypatch.setattr(pkg, "pre_execute", lambda self, prompt, *a, **k: calls.append(prompt))
    monkeypatch.setattr(pkg, "pre_get_input_data", lambda *a, **k: None)
    mod, seen = _fake_execution(with_async)
    pkg.install_hooks(mod)

    executor = mod.PromptExecutor()
    prompt = {"9": {"class_type": "X", "inputs": {}}}
    if with_async:
        assert asyncio.run(executor.execute_async(prompt, "pid", {}, [])) == "ran"
        assert seen == ["execute_async"]
    else:
        executor.execute(prompt, "pid", {}, [])
        assert seen == ["execute"]
    assert calls == [prompt]
