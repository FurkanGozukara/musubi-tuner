"""Prompt loading and sampling trigger helpers used during training."""

import contextlib
import json
import logging
import re
from typing import Dict

import toml


logger = logging.getLogger(__name__)


def line_to_prompt_dict(line: str) -> dict:
    # subset of gen_img_diffusers
    prompt_args = line.split(" --")
    prompt_dict = {}
    prompt_dict["prompt"] = prompt_args[0]

    for parg in prompt_args[1:]:
        if not parg.strip():
            continue
        if parg.strip().lower() == "n":
            # "--n " with a blank negative prompt loses its value when the line is stripped; the blank negative
            # (" ", which turns CFG on for the trainers that need a negative prompt) is what was written
            prompt_dict["negative_prompt"] = " "
            continue
        try:
            m = re.match(r"w (\d+)", parg, re.IGNORECASE)
            if m:
                prompt_dict["width"] = int(m.group(1))
                continue

            m = re.match(r"h (\d+)", parg, re.IGNORECASE)
            if m:
                prompt_dict["height"] = int(m.group(1))
                continue

            m = re.match(r"f (\d+)", parg, re.IGNORECASE)
            if m:
                prompt_dict["frame_count"] = int(m.group(1))
                continue

            m = re.match(r"d (\d+)", parg, re.IGNORECASE)
            if m:
                prompt_dict["seed"] = int(m.group(1))
                continue

            m = re.match(r"s (\d+)", parg, re.IGNORECASE)
            if m:  # steps. 0 makes the prompt a reserved one (run control), see `is_reserved_prompt`
                prompt_dict["sample_steps"] = max(0, min(1000, int(m.group(1))))
                continue

            m = re.match(r"g ([\d\.]+)", parg, re.IGNORECASE)
            if m:  # scale
                prompt_dict["guidance_scale"] = float(m.group(1))
                continue

            m = re.match(r"fs ([\d\.]+)", parg, re.IGNORECASE)
            if m:  # scale
                prompt_dict["discrete_flow_shift"] = float(m.group(1))
                continue

            m = re.match(r"fr ([\d\.]+)", parg, re.IGNORECASE)
            if m:  # frame rate (fps) for architectures that condition on it (e.g. LTX-2)
                prompt_dict["frame_rate"] = float(m.group(1))
                continue

            m = re.match(r"fsa ([\d\.]+)", parg, re.IGNORECASE)
            if m:  # audio target flow shift (MiniMax-H3 joint AV)
                prompt_dict["discrete_flow_shift_audio"] = float(m.group(1))
                continue

            m = re.match(r"ofps (\d+)", parg, re.IGNORECASE)
            if m:  # output fps (MiniMax-H3 temporal stretch)
                prompt_dict["output_fps"] = int(m.group(1))
                continue

            m = re.match(r"skb (\d+)", parg, re.IGNORECASE)
            if m:  # stretch keep bands (MiniMax-H3 temporal stretch)
                prompt_dict["stretch_keep_bands"] = int(m.group(1))
                continue

            m = re.match(r"l ([\d\.]+)", parg, re.IGNORECASE)
            if m:  # scale
                prompt_dict["cfg_scale"] = float(m.group(1))
                continue

            m = re.match(r"n (.+)", parg, re.IGNORECASE)
            if m:  # negative prompt
                prompt_dict["negative_prompt"] = m.group(1)
                continue

            m = re.match(r"i (.+)", parg, re.IGNORECASE)
            if m:  # image path (I2V conditioning)
                prompt_dict["image_path"] = m.group(1).strip()
                continue

            m = re.match(r"v (.+)", parg, re.IGNORECASE)
            if m:  # v2v reference path (IC-LoRA / v2v conditioning)
                prompt_dict["v2v_ref_path"] = m.group(1).strip()
                continue

            m = re.match(r"ra (.+)", parg, re.IGNORECASE)
            if m:  # reference audio path (audio_ref_ic sampling)
                prompt_dict["ref_audio_path"] = m.group(1).strip()
                continue

            m = re.match(r"vra (.+)", parg, re.IGNORECASE)
            if m:  # held-out reference audio used only by validation metrics
                prompt_dict["validation_reference_audio_path"] = m.group(1).strip()
                continue

            m = re.match(r"ei (.+)", parg, re.IGNORECASE)
            if m:  # end image path
                prompt_dict["end_image_path"] = m.group(1).strip()
                continue

            m = re.match(r"cn (.+)", parg, re.IGNORECASE)
            if m:
                prompt_dict["control_video_path"] = m.group(1).strip()
                continue

            m = re.match(r"ci (.+)", parg, re.IGNORECASE)
            if m:
                # can be multiple control images
                control_image_path = m.group(1).strip()
                if "control_image_path" not in prompt_dict:
                    prompt_dict["control_image_path"] = []
                prompt_dict["control_image_path"].append(control_image_path)
                continue

            m = re.match(r"of (.+)", parg, re.IGNORECASE)
            if m:  # one frame inference options
                prompt_dict["one_frame"] = m.group(1).strip()
                continue

            m = re.match(r"im (.+)", parg, re.IGNORECASE)
            if m:  # inpaint mask path (composes with the v2v reference on the pure v2v path)
                prompt_dict["inpaint_mask_path"] = m.group(1).strip()
                continue

            m = re.match(r"ii (\d)", parg, re.IGNORECASE)
            if m:  # inpaint invert (0/1): condition the complement of the mask
                prompt_dict["inpaint_invert"] = bool(int(m.group(1)))
                continue

            m = re.match(r"it ([\d.]+)", parg, re.IGNORECASE)
            if m:  # inpaint mask binarization threshold (default 0.5)
                prompt_dict["inpaint_threshold"] = float(m.group(1))
                continue

            m = re.match(r"o (.+)", parg, re.IGNORECASE)
            if m:  # output file name (generation scripts with a prompt file)
                prompt_dict["output_name"] = m.group(1).strip()
                continue

            m = re.match(r"rj (.+)", parg, re.IGNORECASE)
            if m:  # reference JSONL (MiniMax-H3 Ref2VA)
                prompt_dict["reference_jsonl"] = m.group(1).strip()
                continue

            m = re.match(r"ref (.+)", parg, re.IGNORECASE)
            if m:
                # can be multiple inline references (MiniMax-H3 Ref2VA)
                if "ref" not in prompt_dict:
                    prompt_dict["ref"] = []
                prompt_dict["ref"].append(m.group(1).strip())
                continue

            logger.warning(f"Unknown prompt option ignored / 不明なオプションを無視します: --{parg}")

        except ValueError as ex:
            logger.error(f"Exception in parsing / 解析エラー: {parg}")
            logger.error(ex)

    return prompt_dict


def load_prompts(prompt_file: str) -> list[Dict]:
    # read prompts
    if prompt_file.endswith(".txt"):
        with open(prompt_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        prompts = [line.strip() for line in lines if len(line.strip()) > 0 and line[0] != "#"]
    elif prompt_file.endswith(".toml"):
        with open(prompt_file, "r", encoding="utf-8") as f:
            data = toml.load(f)
        prompts = [dict(**data["prompt"], **subset) for subset in data["prompt"]["subset"]]
    elif prompt_file.endswith(".json"):
        with open(prompt_file, "r", encoding="utf-8") as f:
            prompts = json.load(f)

    # preprocess prompts
    for i in range(len(prompts)):
        prompt_dict = prompts[i]
        if isinstance(prompt_dict, str):
            prompt_dict = line_to_prompt_dict(prompt_dict)
            prompts[i] = prompt_dict
        assert isinstance(prompt_dict, dict)

        # Adds an enumerator to the dict based on prompt position. Used later to name image files. Also cleanup of extra data in original prompt dict.
        prompt_dict["enum"] = i
        prompt_dict.pop("subset", None)

    return prompts


# run control `sample` command (training/run_control.py): while set, the samplers of every trainer sample at any step.
# The training is single-threaded around the sampling, so a module variable is enough.
_FORCED_SAMPLING = False


@contextlib.contextmanager
def forced_sampling():
    """In the context, `should_sample_images` is True whatever the step (a sample command from outside)."""
    global _FORCED_SAMPLING
    previous = _FORCED_SAMPLING
    _FORCED_SAMPLING = True
    try:
        yield
    finally:
        _FORCED_SAMPLING = previous


def is_reserved_prompt(prompt_dict: Dict) -> bool:
    """A prompt with 0 steps (`--s 0`) is a reserved prompt (kohya-ss sd-scripts 0936383): the scheduled sampling skips
    it, but it is encoded with the other prompts, so a run control `sample` command can use it by its index."""
    return isinstance(prompt_dict, dict) and prompt_dict.get("sample_steps") == 0


def scheduled_sample_parameters(sample_parameters):
    """The sample parameters of the scheduled sampling: without the reserved prompts."""
    if not isinstance(sample_parameters, list) or not any(is_reserved_prompt(p) for p in sample_parameters):
        return sample_parameters
    return [p for p in sample_parameters if not is_reserved_prompt(p)]


def should_sample_images(args, steps, epoch=None):
    if _FORCED_SAMPLING:
        return True
    if steps == 0:
        if not args.sample_at_first:
            return False
    else:
        should_sample_by_steps = args.sample_every_n_steps is not None and steps % args.sample_every_n_steps == 0
        should_sample_by_epochs = (
            args.sample_every_n_epochs is not None and epoch is not None and epoch % args.sample_every_n_epochs == 0
        )
        if not should_sample_by_steps and not should_sample_by_epochs:
            return False
    return True


def should_sample_at_epoch_end(global_step, last_sampled_step):
    """Whether the end-of-epoch sample call should proceed.

    Guards against re-sampling at the same global_step already handled by the
    in-loop step-based trigger, which otherwise fires a duplicate sample whenever
    an epoch boundary coincides with a step interval -- most commonly on the final
    training step (see kohya-ss/musubi-tuner#1048).
    """
    return global_step != last_sampled_step
