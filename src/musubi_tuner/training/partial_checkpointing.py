"""Partial gradient checkpointing: the last N transformer blocks keep their activations.

With gradient checkpointing every block recomputes its forward pass in the backward pass. ``--gradient_checkpointing_skip_blocks
N`` leaves the last N blocks (in forward order) out of the recomputation, so spare VRAM buys speed: each skipped block costs
the activation memory of one block and saves the recomputation of one block (kohya-ss sd-scripts #2485, 2026-11-02, for
MOSS-Image and Anima; generalised here to every model that implements the contract below).

Model contract: ``set_gradient_checkpointing_skip_blocks(n: int) -> None`` validates ``n`` against the number of blocks it
checkpoints (``checkpointed_block_count``), stores it, and its forward checkpoints block ``i`` of ``total`` only when
``block_is_checkpointed(i, total, n)``. Models with several block lists (double + single stream) count them in forward order,
so the skipped blocks are the last ones the forward runs. ``0`` restores full checkpointing. Gradients are the same as with
full checkpointing; only memory and time change.

Not combined with block swap: a skipped block keeps its saved tensors (inputs and weights) for the backward pass, which a
swapped block's weights must not be (the shared ``apply`` refuses the combination).
"""

from __future__ import annotations

import argparse
import logging

import torch

logger = logging.getLogger(__name__)

ARG = "gradient_checkpointing_skip_blocks"
OPTION = "--" + ARG


def add_args(parser: argparse.ArgumentParser) -> None:
    if OPTION in parser._option_string_actions:
        return
    parser.add_argument(
        OPTION,
        type=int,
        default=0,
        help="partial gradient checkpointing: the last N transformer blocks keep their activations instead of recomputing "
        "them in the backward pass (more VRAM, faster steps). 0 (default) checkpoints every block. Needs "
        "--gradient_checkpointing; not with --blocks_to_swap",
    )


def requested_skip_blocks(args) -> int:
    value = getattr(args, ARG, 0)
    if value in (None, "", False):
        return 0
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{OPTION} must be a whole number, got {value!r}") from None
    if number != float(value):
        raise ValueError(f"{OPTION} must be a whole number, got {value!r}")
    if number < 0:
        raise ValueError(f"{OPTION} must be 0 or more, got {number}")
    return number


def block_is_checkpointed(index: int, total: int, skip: int) -> bool:
    """Whether block ``index`` (0-based, forward order) of ``total`` checkpointed blocks recomputes in the backward pass."""
    return index < total - skip


def validate_skip(skip: int, total: int, model_name: str) -> int:
    skip = int(skip or 0)
    if skip < 0 or skip > total:
        raise ValueError(f"{model_name}: {OPTION} must be 0 to {total} (the blocks it checkpoints), got {skip}")
    return skip


def separate_shared_parameters(module, device_types=("cuda",)) -> int:
    """Give every parameter that is part of a larger tensor (a loader's ``chunk`` / ``split`` of a fused weight, loaded with
    ``load_state_dict(assign=True)``) its own storage and its own version counter.

    Such views share one version counter: in fine-tuning with updates during the backward pass (fused Adafactor,
    Automagic) the in-place update of one half bumps the other's version, and a block that skips checkpointing saved that
    weight in its forward, so the backward stopped with "modified by an inplace operation ... AsStrided" (Qwen-Image 2.1
    ``img_mlp.gate_up``, agent gc-image-b 2026-11-26; checkpointed blocks recompute and never noticed). ``.data = clone``
    is not enough (the version counter belongs to the Parameter), so the Parameter object is replaced, before the optimizer
    exists: in every module that holds it (tied weights stay tied), with its attributes and ``requires_grad``.
    Only trainable parameters (frozen LoRA base weights are never updated in place, and a DoRA module may hold the old
    object), and only on ``device_types``: moving a CPU model to the GPU gives each parameter its own tensor anyway, and CPU
    weights may be memory-mapped from the checkpoint file (one storage for the whole file)."""
    replaced: dict[int, torch.nn.Parameter] = {}
    originals = []  # keep the old objects alive so their ids are not reused while walking
    for owner in module.modules():
        for name, parameter in list(owner._parameters.items()):
            if parameter is None or not parameter.requires_grad or parameter.device.type not in device_types or parameter.numel() == 0:
                continue
            new = replaced.get(id(parameter))
            if new is None:
                own = parameter.numel() * parameter.element_size()
                if parameter.storage_offset() == 0 and parameter.untyped_storage().nbytes() == own:
                    continue
                new = torch.nn.Parameter(parameter.detach().clone(), requires_grad=parameter.requires_grad)
                new.__dict__.update(parameter.__dict__)
                replaced[id(parameter)] = new
                originals.append(parameter)
            owner._parameters[name] = new
    return len(replaced)


def apply(transformer, args) -> int:
    """Pass ``--gradient_checkpointing_skip_blocks`` to the model after its gradient checkpointing was enabled.

    Returns the number of skipped blocks (0 when unset). A model without the contract, block swap, or a value larger than
    the model's block count is an error rather than a silently ignored setting."""
    skip = requested_skip_blocks(args)
    if skip == 0:
        setter = getattr(transformer, "set_gradient_checkpointing_skip_blocks", None)
        if callable(setter):
            setter(0)
        return 0
    if not getattr(args, "gradient_checkpointing", False):
        logger.warning(f"{OPTION} {skip} is ignored without --gradient_checkpointing")
        return 0
    if int(getattr(args, "blocks_to_swap", 0) or 0) > 0:
        raise ValueError(
            f"{OPTION} cannot be combined with --blocks_to_swap: a block that skips checkpointing keeps its weights for the "
            "backward pass. Use block swap or skipped blocks, not both"
        )
    if getattr(args, "blockwise_checkpointing", False):
        raise ValueError(f"{OPTION} cannot be combined with --blockwise_checkpointing")
    setter = getattr(transformer, "set_gradient_checkpointing_skip_blocks", None)
    if not callable(setter):
        raise ValueError(f"{OPTION} is not supported for {type(transformer).__name__}")
    setter(skip)
    separated = separate_shared_parameters(transformer)
    logger.info(
        f"Partial gradient checkpointing: the last {skip} blocks keep their activations"
        + (f"; {separated} parameters that were views of fused weights got their own storage" if separated else "")
    )
    return skip
