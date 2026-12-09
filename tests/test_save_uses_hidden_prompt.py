"""save_images must not depend on the executor hook having captured the prompt.

Regression: on ComfyUI builds where the execute hook never fired, the trace logged
"start_node_id ... not found in prompt graph" and the image was saved with only
"Sampler: ," so Civitai detected no resources.
"""

import numpy as np
from PIL import Image

import folder_paths

from saveimage_unimeta.capture import Capture
from saveimage_unimeta.nodes.save_image import SaveImageWithMetaDataUniversal, hook

from .test_save_images_for_lora_strengths_in_prompt import (
    _create_stub_prompt,
    _find_node_id_by_class_type,
    _get_inputs_stub,
)


def test_save_images_uses_hidden_prompt_when_hook_missed(monkeypatch, tmp_path):
    monkeypatch.setenv("METADATA_TEST_MODE", "")
    prompt = _create_stub_prompt(2)
    save_id = _find_node_id_by_class_type(prompt, "SaveImageWithMetaDataUniversal")

    # Simulate the hook never firing: stale/empty state.
    monkeypatch.setattr(hook, "current_prompt", {})
    monkeypatch.setattr(hook, "current_save_image_node_id", -1)
    monkeypatch.setattr(Capture, "get_inputs", classmethod(_get_inputs_stub))

    node = SaveImageWithMetaDataUniversal()
    node.output_dir = str(tmp_path)
    monkeypatch.setattr(folder_paths, "get_save_image_path", lambda prefix, d, w, h: (node.output_dir, "img", 0, "", prefix))

    node.save_images(images=np.zeros((1, 16, 16, 3), dtype=np.float32), prompt=prompt, unique_id=save_id)

    (saved,) = list(tmp_path.iterdir())
    with Image.open(saved) as im:
        params = im.info["parameters"]
    assert "Steps: 20" in params
    assert "Sampler: euler" in params
    assert "Model hash: 1111111111" in params
    assert '"lora:lora-9": "9999999999"' in params
