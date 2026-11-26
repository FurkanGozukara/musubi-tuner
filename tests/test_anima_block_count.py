"""Anima: the DiT block count comes from the checkpoint (kohya-ss sd-scripts #2486 / #2502).

The base has 28 blocks; grown checkpoints such as the Anima-2.9B preview have 40. A fixed 28 failed their strict load.
"""

import pytest
import torch
from safetensors.torch import save_file

from musubi_tuner.anima import anima_utils
from musubi_tuner.anima.anima_model import Anima, AnimaParams

PARAMS = dict(
    model_channels=64,
    num_heads=2,
    crossattn_emb_channels=32,
    adaln_lora_dim=16,
    adapter_dim=32,
    adapter_layers=2,
    adapter_heads=2,
    adapter_vocab_size=50,
)


def _checkpoint(tmp_path, num_blocks: int, prefix: str = "net."):
    torch.manual_seed(0)
    model = Anima(AnimaParams(num_blocks=num_blocks, **PARAMS), attn_mode="torch")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.15)
    state = {f"{prefix}{key}": value.contiguous() for key, value in model.state_dict().items()}
    path = tmp_path / f"anima_{num_blocks}.safetensors"
    save_file(state, str(path))
    return model, str(path)


@pytest.mark.parametrize("prefix", ["net.", "model.diffusion_model."])
def test_block_count_is_read_from_the_header(tmp_path, prefix):
    _, path = _checkpoint(tmp_path, 5, prefix)
    assert anima_utils.checkpoint_num_blocks(path) == 5


def test_a_grown_checkpoint_loads_with_its_own_block_count(tmp_path):
    reference, path = _checkpoint(tmp_path, 5)
    # the caller's params say 3 blocks (as the fixed default said 28): the file's 5 win
    model = anima_utils.load_dit("cpu", path, "torch", False, "cpu", torch.float32, params=AnimaParams(num_blocks=3, **PARAMS))
    assert len(model.blocks) == 5 and model.num_blocks == 5
    for key, value in reference.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


def test_non_contiguous_blocks_are_refused(tmp_path):
    _, path = _checkpoint(tmp_path, 3)
    from safetensors.torch import load_file

    state = load_file(path)
    state = {key.replace("net.blocks.1.", "net.blocks.7."): value for key, value in state.items()}
    broken = tmp_path / "broken.safetensors"
    save_file(state, str(broken))
    with pytest.raises(ValueError, match="not contiguous"):
        anima_utils.checkpoint_num_blocks(str(broken))
