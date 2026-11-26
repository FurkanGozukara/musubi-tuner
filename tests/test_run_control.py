"""Run control (--run_control, training/run_control.py; kohya-ss sd-scripts 0.13.0 e82e713 .. 0936383, ported): the
status / event / per-sample loss files, the command files and their results, pause / resume, the sample commands on the
encoded sample prompts, and both training loops: the trainer_base loop runs for real on the CPU with a tiny trainer, the
extended loop's handlers and sampling wrapper run from their own source."""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.training import run_control
from musubi_tuner.training import sampling_prompts
from musubi_tuner.training.run_control import RunController

TRAINING = Path(__file__).resolve().parents[1] / "src" / "musubi_tuner" / "training"


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_events(run_dir):
    with open(os.path.join(run_dir, run_control.EVENTS_FILE), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_status(run_dir):
    return read_json(os.path.join(run_dir, run_control.STATUS_FILE))


def read_loss_rows(run_dir):
    with open(os.path.join(run_dir, run_control.LOSS_FILE), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def put_command(run_dir, name, command):
    commands_dir = os.path.join(run_dir, run_control.COMMANDS_DIR)
    os.makedirs(commands_dir, exist_ok=True)
    path = os.path.join(commands_dir, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(command if isinstance(command, str) else json.dumps(command))
    return path


def read_command_result(run_dir, name):
    return read_json(os.path.join(run_dir, run_control.COMMANDS_DIR, run_control.COMMANDS_DONE_DIR, name))


@pytest.fixture(autouse=True)
def _no_item_key_env(monkeypatch):
    monkeypatch.delenv(run_control.ITEM_KEYS_ENV, raising=False)


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setattr(RunController, "_install_exit_hooks", lambda self: None)  # no hooks left in the test process
    rc = RunController(str(tmp_path / "model_run"), status_interval=0.0)
    rc.start({"script": "test"}, max_train_steps=10, num_train_epochs=2)
    return rc


def make_args(**kwargs):
    defaults = dict(output_dir="out", output_name="model", logging_dir=None, run_control=True)
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


# region controller (kohya's tests, adapted)


def test_disabled_controller_writes_nothing(tmp_path):
    for rc in [
        run_control.create_run_controller(make_args(output_dir=str(tmp_path), run_control=False)),
        run_control.create_run_controller(make_args(output_dir=str(tmp_path)), is_main_process=False),
    ]:
        assert not rc.enabled
        rc.start({})
        rc.on_batch_fetched()
        rc.on_epoch_start(epoch=1)
        rc.on_step_end(global_step=1, loss=0.1, average_loss=0.1)
        rc.record_checkpoint("a.safetensors", step=1)
        rc.record_state("a-state", step=1)
        with rc.watch_samples(str(tmp_path), step=1) as saved:
            pass
        assert saved == [] and not rc.has_commands() and not rc.status_due() and not rc.records_sample_losses
        rc.process_commands({"save": lambda command: pytest.fail("called")}, step=1)
        rc.on_epoch_end(global_step=1)
        rc.finish()
    assert os.listdir(tmp_path) == []
    assert run_control.ITEM_KEYS_ENV not in os.environ


def test_run_dir_name(tmp_path):
    rc = run_control.create_run_controller(make_args(output_dir=str(tmp_path)))
    assert rc.run_dir == os.path.join(str(tmp_path), "model_run")
    rc = run_control.create_run_controller(make_args(output_dir=str(tmp_path), output_name=None))
    assert rc.run_dir == os.path.join(str(tmp_path), "last_run")


def test_start_writes_manifest_status_and_event(controller):
    manifest = read_json(os.path.join(controller.run_dir, run_control.MANIFEST_FILE))
    assert manifest["schema_version"] == run_control.SCHEMA_VERSION
    assert manifest["run_id"] == controller.run_id and manifest["script"] == "test"

    status = read_status(controller.run_dir)
    assert status["state"] == "starting"
    assert status["progress"] == {"global_step": 0, "max_train_steps": 10, "epoch": 0, "num_train_epochs": 2}
    assert status["loss_log"] == {"enabled": True, "reason": None}
    assert [e["event"] for e in read_events(controller.run_dir)] == ["run_start"]
    assert os.environ[run_control.ITEM_KEYS_ENV] == "1"  # the batches carry their item keys


def test_a_loop_without_per_sample_loss_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(RunController, "_install_exit_hooks", lambda self: None)
    rc = RunController(str(tmp_path / "run"), status_interval=0.0)
    rc.start({}, global_step=40, loss_log="KandinskyTrainer computes its own loss (no per-sample loss)")
    status = read_status(rc.run_dir)
    assert status["loss_log"] == {"enabled": False, "reason": "KandinskyTrainer computes its own loss (no per-sample loss)"}
    assert status["progress"]["global_step"] == 40  # resumed
    assert not os.path.exists(os.path.join(rc.run_dir, run_control.LOSS_FILE))
    assert not rc.records_sample_losses
    assert run_control.ITEM_KEYS_ENV not in os.environ


def test_step_updates_status(controller):
    logs = {"loss/current": 0.5, "loss/average": 0.4, "lr/unet": 1e-4, "norm/avg_key_norm": 0.2, "text": "x"}
    controller.on_epoch_start(epoch=1)
    controller.on_batch_fetched()
    controller.on_step_end(global_step=1, loss=0.5, average_loss=0.4, logs=logs)
    time.sleep(0.05)
    controller.on_batch_fetched()
    controller.on_step_end(global_step=2, loss=0.3, average_loss=0.35, logs=logs)

    status = read_status(controller.run_dir)
    assert status["state"] == "running"
    assert status["progress"]["global_step"] == 2 and status["progress"]["epoch"] == 1
    assert status["loss"] == {"current": 0.3, "average": 0.35}
    assert status["lr"] == {"unet": 1e-4}
    assert status["metrics"] == {"norm/avg_key_norm": 0.2}
    assert status["speed"]["steps_per_sec"] > 0 and status["speed"]["eta_sec"] >= 0
    assert 0 <= status["timing"]["data_wait_ratio"] <= 1


def test_status_is_throttled(tmp_path, monkeypatch):
    monkeypatch.setattr(RunController, "_install_exit_hooks", lambda self: None)
    rc = RunController(str(tmp_path / "run"), status_interval=3600.0)
    rc.start({})
    assert rc.status_due()  # not running yet: the first step writes
    rc.on_step_end(global_step=1, loss=0.5, average_loss=0.5)
    assert not rc.status_due()
    rc.on_step_end(global_step=2, loss=0.5, average_loss=0.5)
    assert read_status(rc.run_dir)["progress"]["global_step"] == 1
    rc.finish()
    status = read_status(rc.run_dir)
    assert status["progress"]["global_step"] == 2 and status["state"] == "finished"


def test_non_finite_loss_is_strict_json_and_reported_once(controller):
    controller.on_step_end(global_step=1, loss=float("nan"), average_loss=float("nan"))
    controller.on_step_end(global_step=2, loss=float("inf"), average_loss=float("nan"))
    with open(os.path.join(controller.run_dir, run_control.STATUS_FILE), encoding="utf-8") as f:
        text = f.read()
    assert "NaN" not in text and "Infinity" not in text
    status = json.loads(text)
    assert status["loss"] == {"current": None, "average": None}
    assert status["anomalies"] == {"non_finite_loss": 2}
    assert len([e for e in read_events(controller.run_dir) if e["event"] == "anomaly"]) == 1


def test_checkpoint_and_state_are_recorded(controller, tmp_path):
    ckpt = str(tmp_path / "model-step00000002.safetensors")
    controller.on_epoch_start(epoch=1)
    controller.record_checkpoint(ckpt, step=2)
    controller.record_state(str(tmp_path / "model-step00000002-state"), step=2)
    controller.record_state(None, step=3)
    status = read_status(controller.run_dir)
    assert status["last_checkpoint"]["path"] == os.path.abspath(ckpt)
    assert (status["last_checkpoint"]["step"], status["last_checkpoint"]["epoch"], status["last_state"]["step"]) == (2, 1, 2)
    assert [e["event"] for e in read_events(controller.run_dir)] == ["run_start", "checkpoint_saved", "state_saved"]


def test_samples_written_in_the_context_are_recorded(controller, tmp_path):
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    (sample_dir / "old.png").write_bytes(b"x")
    controller.on_epoch_start(epoch=1)
    with controller.watch_samples(str(sample_dir), step=1) as saved:
        pass  # nothing sampled at this step
    assert saved == [] and read_status(controller.run_dir)["last_sample"] is None

    with controller.watch_samples(make_args(output_dir=str(tmp_path)), step=2) as saved:  # the args name the folder
        (sample_dir / "a_000002_00.png").write_bytes(b"x")
        (sample_dir / "a_000002_01.mp4").write_bytes(b"x")
    assert [os.path.basename(p) for p in saved] == ["a_000002_00.png", "a_000002_01.mp4"]
    last_sample = read_status(controller.run_dir)["last_sample"]
    assert last_sample["files"] == ["a_000002_00.png", "a_000002_01.mp4"]
    assert last_sample["dir"] == os.path.abspath(str(sample_dir)) and (last_sample["step"], last_sample["epoch"]) == (2, 1)


def test_commands_are_executed_in_order_and_results_are_written(controller):
    calls = []

    def save(command):
        calls.append(command)
        return {"path": "model-step00000003.safetensors"}

    assert not controller.has_commands()
    controller.process_commands({"save": save}, step=1)  # no commands directory yet
    controller.on_epoch_start(epoch=1)
    path2 = put_command(controller.run_dir, "0002_save.json", {"command": "save", "note": "second"})
    path1 = put_command(controller.run_dir, "0001_save.json", {"command": "save", "note": "first"})
    put_command(controller.run_dir, "0003_save.json.tmp", {"command": "save", "note": "being written"})
    assert controller.has_commands()
    controller.process_commands({"save": save}, step=3)

    assert [c["note"] for c in calls] == ["first", "second"]
    assert not os.path.exists(path1) and not os.path.exists(path2)
    result = read_command_result(controller.run_dir, "0001_save.json")
    assert result["status"] == "ok" and result["result"] == {"path": "model-step00000003.safetensors"}
    assert (result["step"], result["epoch"], result["run_id"]) == (3, 1, controller.run_id)
    assert read_status(controller.run_dir)["last_command"]["file"] == "0002_save.json"
    controller.process_commands({"save": save}, step=4)
    assert len(calls) == 2 and not controller.has_commands()


def test_command_errors_are_reported_and_training_continues(controller):
    def sample(command):
        raise run_control.CommandError("index 9 is out of range")

    put_command(controller.run_dir, "1_sample.json", {"command": "sample", "indices": [9]})
    put_command(controller.run_dir, "2_unknown.json", {"command": "pause"})
    controller.process_commands({"sample": sample}, step=1)
    assert read_command_result(controller.run_dir, "1_sample.json")["error"] == "index 9 is out of range"
    result = read_command_result(controller.run_dir, "2_unknown.json")
    assert result["status"] == "error" and "unknown command `pause`" in result["error"]


def test_unexpected_error_of_a_command_is_reported_and_raised(controller):
    def save(command):
        raise RuntimeError("disk full")

    put_command(controller.run_dir, "1_save.json", {"command": "save"})
    with pytest.raises(RuntimeError):
        controller.process_commands({"save": save}, step=1)
    assert read_command_result(controller.run_dir, "1_save.json")["error"] == "RuntimeError: disk full"


def test_invalid_command_file_is_retried_then_rejected(controller, monkeypatch):
    path = put_command(controller.run_dir, "1_save.json", '{"command": "sa')
    controller.process_commands({}, step=1)
    assert os.path.exists(path)
    monkeypatch.setattr(run_control, "COMMAND_PARSE_GRACE_SEC", -1.0)
    controller.process_commands({}, step=2)
    assert "invalid command file" in read_command_result(controller.run_dir, "1_save.json")["error"]


def test_stop_command_ends_the_processing_and_the_rest_expires(controller):
    def stop(command):
        controller.request_stop()
        return {"checkpoint": "a.safetensors"}

    put_command(controller.run_dir, "1_stop.json", {"command": "stop"})
    put_command(controller.run_dir, "2_save.json", {"command": "save"})
    controller.process_commands({"stop": stop, "save": lambda command: pytest.fail("called after stop")}, step=5)
    assert controller.stop_requested
    controller.finish("stopped")
    assert read_status(controller.run_dir)["state"] == "stopped"
    assert read_command_result(controller.run_dir, "2_save.json")["status"] == "expired"


def test_disabled_commands_are_answered_with_the_reason(controller):
    controller.disable_commands("commands are not supported in multi-process training")
    put_command(controller.run_dir, "1_save.json", {"command": "save"})
    controller.process_commands({"save": lambda command: pytest.fail("called")}, step=1)
    assert read_command_result(controller.run_dir, "1_save.json")["error"] == "commands are not supported in multi-process training"


def make_pause_handlers(controller, calls):
    def pause(command):
        if controller.paused:
            raise run_control.CommandError("the training is already paused")
        calls.append("pause")
        controller.set_paused(True, step=3)
        return {"vram_after": []}

    def resume(command):
        if not controller.paused:
            raise run_control.CommandError("the training is not paused")
        calls.append("resume")
        return {"paused_sec": controller.set_paused(False, step=3)}

    def stop(command):
        calls.append("stop")
        controller.request_stop()

    return {"pause": pause, "resume": resume, "stop": stop, "save": lambda command: calls.append("save")}


def test_pause_and_resume(controller, monkeypatch):
    monkeypatch.setattr(run_control, "PAUSE_POLL_INTERVAL_SEC", 0.01)
    calls = []
    handlers = make_pause_handlers(controller, calls)
    controller.on_step_end(global_step=3, loss=0.5, average_loss=0.5)
    put_command(controller.run_dir, "1_pause.json", {"command": "pause"})
    put_command(controller.run_dir, "2_save.json", {"command": "save"})  # waits until the training is resumed
    controller.process_commands(handlers, step=3)
    assert controller.paused and calls == ["pause"]
    assert read_status(controller.run_dir)["state"] == "paused"

    def send_later():
        time.sleep(0.1)
        put_command(controller.run_dir, "3_pause.json", {"command": "pause"})
        time.sleep(0.1)
        put_command(controller.run_dir, "4_resume.json", {"command": "resume"})

    thread = threading.Thread(target=send_later)
    thread.start()
    controller.wait_while_paused(handlers, step=3)
    thread.join()
    assert not controller.paused and calls == ["pause", "resume"]
    assert read_command_result(controller.run_dir, "3_pause.json")["error"] == "the training is already paused"
    assert read_command_result(controller.run_dir, "4_resume.json")["result"]["paused_sec"] >= 0.1
    controller.process_commands(handlers, step=4)
    assert calls == ["pause", "resume", "save"]


def test_stop_while_paused(controller, monkeypatch):
    monkeypatch.setattr(run_control, "PAUSE_POLL_INTERVAL_SEC", 0.01)
    calls = []
    handlers = make_pause_handlers(controller, calls)
    put_command(controller.run_dir, "1_pause.json", {"command": "pause"})
    put_command(controller.run_dir, "2_stop.json", {"command": "stop"})
    controller.process_commands(handlers, step=3)
    controller.wait_while_paused(handlers, step=3)
    assert calls == ["pause", "stop"] and controller.stop_requested


def test_commands_sent_before_the_run_are_expired(tmp_path, monkeypatch):
    monkeypatch.setattr(RunController, "_install_exit_hooks", lambda self: None)
    run_dir = str(tmp_path / "run")
    put_command(run_dir, "1_stop.json", {"command": "stop"})
    rc = RunController(run_dir, status_interval=0.0)
    rc.start({})
    rc.process_commands({"stop": lambda command: pytest.fail("called")}, step=1)
    result = read_command_result(run_dir, "1_stop.json")
    assert result["status"] == "expired" and "before the training started" in result["error"]


@pytest.mark.parametrize(
    "error, expected_state",
    [
        (None, "aborted"),
        ({"type": "KeyboardInterrupt", "message": "", "traceback": []}, "interrupted"),
        ({"type": "RuntimeError", "message": "CUDA out of memory", "traceback": ["..."]}, "failed"),
    ],
)
def test_exit_without_finish(controller, error, expected_state):
    controller._error = error
    controller._on_exit()
    status = read_status(controller.run_dir)
    assert status["state"] == expected_state and status["error"] == error


def test_redaction_and_manifest(tmp_path):
    args = make_args(output_dir=str(tmp_path), wandb_api_key="secret1", huggingface_token=None, learning_rate=1e-4)
    redacted = run_control.redact_args(args)
    assert redacted["wandb_api_key"] == run_control.REDACTED and redacted["huggingface_token"] is None
    assert run_control.redact_command_line(["--wandb_api_key", "s", "--huggingface_token=t"]) == [
        "--wandb_api_key",
        run_control.REDACTED,
        f"--huggingface_token={run_control.REDACTED}",
    ]
    metadata = {"ss_datasets": json.dumps([{"resolution": [1024, 1024], "tag_frequency": {"d": 3}}]), "ss_tag_frequency": "{}"}
    manifest = run_control.build_manifest(args, metadata, training={"max_train_steps": 100})
    assert manifest["training"] == {"max_train_steps": 100}
    assert manifest["metadata"]["ss_datasets"][0]["resolution"] == [1024, 1024]
    assert "tag_frequency" not in json.dumps(manifest["metadata"])
    assert manifest["outputs"]["sample_dir"] == os.path.abspath(os.path.join(str(tmp_path), "sample"))
    assert "torch" in manifest["environment"]["packages"]
    assert "secret1" not in json.dumps(run_control.to_json_safe(manifest))


def test_sample_losses_are_recorded_per_item_with_the_bucket_size(controller):
    controller.on_epoch_start(epoch=1)
    batch = {"item_keys": ["a.png", "b.png"], "item_bucket_reso": [768, 512]}  # musubi: (width, height) of the bucket
    controller.on_batch_fetched(batch, global_step=0)
    per_element = torch.tensor([[0.2, 0.3], [0.5, 0.5]], requires_grad=True)  # averaged over all but the batch dim
    controller.record_sample_losses(batch, torch.tensor([100.0, 900.0]), per_element)
    controller.record_sample_losses(batch, None, torch.tensor([0.1, 0.2, 0.3]))  # not per item: skipped
    controller.on_step_end(global_step=1, loss=0.375, average_loss=0.375)

    rows = read_loss_rows(controller.run_dir)
    assert rows[0]["run_id"] == controller.run_id
    assert rows[1:] == [
        {"step": 1, "epoch": 1, "image": "a.png", "dataset": None, "subset": None, "timestep": 100.0, "loss": pytest.approx(0.25),
         "width": 768, "height": 512, "batch_size": 2, "loss_weight": 1.0},
        {"step": 1, "epoch": 1, "image": "b.png", "dataset": None, "subset": None, "timestep": 900.0, "loss": 0.5,
         "width": 768, "height": 512, "batch_size": 2, "loss_weight": 1.0},
    ]  # fmt: skip


def test_disable_loss_log(controller):
    controller.record_sample_losses({"item_keys": ["a.png"]}, None, torch.tensor([0.1]))
    controller.disable_loss_log("the joint audio / video loss of this trainer has no per-sample loss")
    controller.record_sample_losses({"item_keys": ["a.png"]}, None, torch.tensor([0.1]))
    controller.finish()
    assert read_status(controller.run_dir)["loss_log"]["enabled"] is False
    assert len(read_loss_rows(controller.run_dir)) == 1  # the run_id line only


def test_batches_carry_item_keys_only_for_run_control(tmp_path, monkeypatch):
    from musubi_tuner.dataset import bucket as bucket_module

    source = Path(bucket_module.__file__).read_text(encoding="utf-8")
    assert 'os.getenv("MUSUBI_RUN_CONTROL_ITEM_KEYS", "0") == "1"' in source
    assert 'batch_tensor_data["item_bucket_reso"] = list(bucket_reso)' in source
    assert run_control.ITEM_KEYS_ENV == "MUSUBI_RUN_CONTROL_ITEM_KEYS"


# endregion

# region sample commands


SAMPLE_PARAMETERS = [
    {"prompt": "a cat", "enum": 0, "seed": 1, "width": 512, "height": 512, "sample_steps": 20, "llm_embeds": torch.zeros(1)},
    {"prompt": "a dog", "negative_prompt": "blurry", "enum": 1, "sample_steps": 0, "llm_embeds": torch.ones(1)},  # reserved
    {"prompt": "a bird", "enum": 2, "sample_steps": 10},
]


def test_reserved_prompts_are_parsed_and_skipped_by_the_schedule():
    assert sampling_prompts.line_to_prompt_dict("a dog --s 0")["sample_steps"] == 0
    assert sampling_prompts.line_to_prompt_dict("a dog --s 3000")["sample_steps"] == 1000
    assert [p["enum"] for p in sampling_prompts.scheduled_sample_parameters(SAMPLE_PARAMETERS)] == [0, 2]
    plain = [SAMPLE_PARAMETERS[0]]
    assert sampling_prompts.scheduled_sample_parameters(plain) is plain
    assert sampling_prompts.scheduled_sample_parameters(None) is None


def test_forced_sampling_samples_at_any_step():
    args = SimpleNamespace(sample_at_first=False, sample_every_n_steps=None, sample_every_n_epochs=None)
    assert not sampling_prompts.should_sample_images(args, 7)
    with sampling_prompts.forced_sampling():
        assert sampling_prompts.should_sample_images(args, 7) and sampling_prompts.should_sample_images(args, 0)
    assert not sampling_prompts.should_sample_images(args, 7)


def test_forced_parameters_default_to_the_scheduled_prompts():
    forced = run_control.build_forced_sample_parameters(SAMPLE_PARAMETERS)
    assert [(p["prompt"], p["enum"]) for p in forced] == [("a cat", 100), ("a bird", 101)]
    assert forced[0]["llm_embeds"] is SAMPLE_PARAMETERS[0]["llm_embeds"]  # the encoded text is reused, not copied
    assert SAMPLE_PARAMETERS[0]["enum"] == 0  # the training's own list is unchanged


def test_forced_parameters_by_index_with_overrides():
    forced = run_control.build_forced_sample_parameters(
        SAMPLE_PARAMETERS, indices=[1, 0], overrides={"seed": 42, "steps": 8, "scale": 4.0, "width": None}
    )
    assert [p["prompt"] for p in forced] == ["a dog", "a cat"]
    assert forced[0]["sample_steps"] == 8 and forced[1]["sample_steps"] == 8
    assert forced[0]["seed"] == 42 and forced[0]["cfg_scale"] == 4.0 and forced[1]["width"] == 512
    reserved = run_control.build_forced_sample_parameters(SAMPLE_PARAMETERS, indices=[1])
    assert "sample_steps" not in reserved[0]  # 0 steps: the trainer's default


def test_forced_parameters_from_prompt_lines_of_the_prompt_file():
    forced = run_control.build_forced_sample_parameters(SAMPLE_PARAMETERS, prompts=["a cat --w 768 --d 9", "a dog --n blurry"])
    assert (forced[0]["width"], forced[0]["height"], forced[0]["seed"]) == (768, 512, 9)
    assert forced[1]["llm_embeds"] is SAMPLE_PARAMETERS[1]["llm_embeds"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(indices=[3]), "out of range"),
        (dict(indices=[True]), "out of range"),
        (dict(prompts=["a fish"]), "not in the prompt file"),
        (dict(prompts=["a dog --n sharp"]), "not in the prompt file"),
        (dict(overrides={"negative_prompt": "ugly"}), "negative prompt cannot be changed"),
        (dict(overrides={"prompt": "x"}), "cannot be overridden"),
        (dict(overrides=[1]), "must be a dict"),
    ],
)
def test_forced_parameters_reject_what_was_not_encoded(kwargs, message):
    with pytest.raises(ValueError, match=message):
        run_control.build_forced_sample_parameters(SAMPLE_PARAMETERS, **kwargs)


def test_forced_parameters_need_sample_prompts():
    with pytest.raises(ValueError, match="no sample prompts"):
        run_control.build_forced_sample_parameters(None)
    with pytest.raises(ValueError, match="select the prompts by index"):
        run_control.build_forced_sample_parameters([SAMPLE_PARAMETERS[1]])


# endregion

# region pause


def test_pause_support_is_checked():
    run_control.verify_pause_supported(SimpleNamespace(blocks_to_swap=10), SimpleNamespace(num_processes=1))
    run_control.verify_pause_supported(SimpleNamespace(blocks_to_swap=10, block_swap_h2d_only=True))  # the ring is parked
    for args, message in [
        (SimpleNamespace(blocks_to_swap=10, block_swap_trainable_ring=True), "trainable_ring"),
        (SimpleNamespace(deepspeed=True), "DeepSpeed"),
        (SimpleNamespace(compile=True, compile_mode="reduce-overhead"), "CUDA graphs"),
    ]:
        with pytest.raises(ValueError, match=message):
            run_control.verify_pause_supported(args)
    with pytest.raises(ValueError, match="multi-process"):
        run_control.verify_pause_supported(SimpleNamespace(), SimpleNamespace(num_processes=2))


class _Offloader:
    def __init__(self):
        self.futures = {3: "pending"}
        self.waited = []

    def _wait_blocks_move(self, block_idx):
        self.waited.append(block_idx)
        self.futures.pop(block_idx)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="moves tensors between CUDA and the CPU")
def test_pause_offload_returns_every_tensor_to_its_device():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)).cuda()
    model[1].to("cpu")  # a block the block swap keeps on the CPU
    model.offloader = _Offloader()
    params = [model[0].weight, model[1].weight]
    values = [p.detach().cpu().clone() for p in params]
    restore = run_control.offload_modules_for_pause([model], torch.device("cuda"))
    assert model.offloader.waited == [3]
    assert all(p.device.type == "cpu" for p in model.parameters())
    run_control.restore_modules_after_pause(restore)
    assert model[0].weight.device.type == "cuda" and model[1].weight.device.type == "cpu"
    assert [p is q for p, q in zip(params, [model[0].weight, model[1].weight])] == [True, True]
    assert all(torch.equal(p.detach().cpu(), v) for p, v in zip(params, values))


class _StreamOffloader:
    """The parts of LoRAStreamOffloader (H2D-only block swap) that pause touches."""

    def __init__(self, block):
        self.block = block
        self.ring_param = ["ring weight of slot 0", "ring weight of slot 1"]
        self.cpu_master = {7: torch.nn.Parameter(torch.ones(2), requires_grad=False)}
        self.in_slot = [7, None]
        self.free_event = ["event", None]
        self.calls = []
        self.copier = SimpleNamespace(sync=lambda: self.calls.append("sync"), reset=lambda: self.calls.append("reset"))

    def _bind(self, block_idx, tensors):
        self.calls.append(("bind", block_idx))
        self.block.weight = tensors


def test_pause_parks_the_h2d_ring_so_the_next_forward_reloads_it():
    model = torch.nn.Linear(2, 2)
    model.offloader = _StreamOffloader(model)
    master = model.offloader.cpu_master[7]
    run_control.offload_modules_for_pause([model], torch.device("cpu"))
    assert model.offloader.calls == ["sync", ("bind", 7), "reset"]
    assert model.weight is master  # the streamed block points at its CPU master, not at a ring slot
    assert model.offloader.in_slot == [None, None] and model.offloader.free_event == [None, None]


def test_pause_offload_waits_for_the_block_swap_and_keeps_cpu_tensors():
    model = torch.nn.Linear(4, 4)
    model.offloader = _Offloader()
    weight = model.weight
    restore = run_control.offload_modules_for_pause([model, None], torch.device("cpu"))
    assert model.offloader.waited == [3] and restore == []  # nothing is on an accelerator
    run_control.restore_modules_after_pause(restore)
    assert model.weight is weight


# endregion

# region the trainer_base loop, for real on the CPU


class TinyDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.register_buffer("scale", torch.ones(4))

    def forward(self, x):
        return self.proj(x) * self.scale


class TinyNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.normal_(self.delta.weight, std=0.01)

    def on_epoch_start(self, transformer):
        self.train()

    def on_step_start(self):
        pass

    def get_trainable_params(self):
        return list(self.parameters())

    def save_weights(self, file, dtype, metadata):
        from safetensors.torch import save_file

        save_file({"delta": self.delta.weight.detach().clone().contiguous()}, file, metadata=metadata)


def _tiny_trainer_class():
    from musubi_tuner.training import trainer_base

    class TinyTrainer(trainer_base.NetworkTrainer):
        architecture = "tiny"
        architecture_full_name = "tiny"

        def __init__(self, network, commands=None):
            super().__init__()
            self.blocks_to_swap = 0
            self.net = network
            self.commands = commands or {}  # optimizer step index (0-based) -> [(file name, command)]
            self.weights = []
            self.sampled = []

        def scale_shift_latents(self, latents):
            return latents

        def get_noisy_model_input_and_timesteps(self, args, noise, latents, timesteps, noise_scheduler, device, dtype):
            t = torch.rand(latents.shape[0])
            return latents * (1 - t[:, None]) + noise * t[:, None], t * 1000

        def call_dit(self, args, accelerator, transformer, latents, batch, noise, noisy_model_input, timesteps, network_dtype, **kw):
            pred = transformer(noisy_model_input) + self.net.delta(noisy_model_input)
            return trainer_base.DiTOutput(pred=pred, target=noise - latents)

        def on_post_optimizer_step(self, args, accelerator, network, transformer, sync_gradients, global_step):
            self.weights.append(self.net.delta.weight.detach().clone())
            for name, command in self.commands.get(global_step, []):
                put_command(os.path.join(args.output_dir, args.output_name + "_run"), name, command)

        def sample_images(self, accelerator, args, epoch, steps, resources, transformer, sample_parameters, dit_dtype):
            if not sampling_prompts.should_sample_images(args, steps, epoch):
                return
            save_dir = os.path.join(args.output_dir, "sample")
            os.makedirs(save_dir, exist_ok=True)
            for parameter in sample_parameters:
                self.sampled.append((steps, parameter["enum"], parameter.get("seed"), parameter.get("sample_steps")))
                name = f"{args.output_name}_{steps:06d}_{parameter['enum']:02d}.png"
                Path(save_dir, name).write_bytes(b"png")

    return TinyTrainer


def _run_tiny_training(tmp_path, *, run_control_on, commands=None, max_train_steps=6, sample_parameters="default"):
    from accelerate import Accelerator

    from musubi_tuner.training.parser_common import setup_parser_common

    parser = setup_parser_common()
    args = parser.parse_args([])
    args.output_dir = str(tmp_path)
    args.output_name = "tiny"
    args.max_train_steps = max_train_steps
    args.run_control = run_control_on
    args.seed = 0
    args.network_module = "tiny"
    args.optimizer_type = "SGD"
    args.sample_every_n_steps = 4
    torch.manual_seed(0)
    network = TinyNetwork()
    transformer = TinyDIT = TinyDiT()
    transformer.requires_grad_(False)
    trainer = _tiny_trainer_class()(network, commands)
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1, mixed_precision="no")
    batches = [
        {"latents": torch.randn(2, 4), "timesteps": None, "item_keys": [f"img{2 * i}.png", f"img{2 * i + 1}.png"], "item_bucket_reso": [64, 32]}
        for i in range(4)
    ]
    dataset_group = SimpleNamespace(num_train_items=8, datasets=[SimpleNamespace(batch_size=2, get_metadata=lambda: {"n": 8})])
    optimizer = torch.optim.SGD(network.parameters(), lr=0.5)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    parameters = [dict(p) for p in SAMPLE_PARAMETERS] if sample_parameters == "default" else sample_parameters
    trainer._run_training_loop(
        args, accelerator, 1, 0.0, dataset_group, batches, SimpleNamespace(value=0), TinyDIT, network, network, optimizer,
        "SGD", "", lambda: None, lambda: None, lr_scheduler, None, None, parameters, torch.float32, torch.float32,
    )  # fmt: skip
    return trainer, args


@pytest.fixture
def no_exit_hooks(monkeypatch):
    from musubi_tuner.training import trainer_base

    monkeypatch.setattr(RunController, "_install_exit_hooks", lambda self: None)
    monkeypatch.setattr(trainer_base.sai_model_spec, "build_metadata", lambda *a, **k: {"modelspec.architecture": "tiny"})


def test_trainer_base_loop_runs_every_command(tmp_path, no_exit_hooks):
    run_dir = str(tmp_path / "tiny_run")
    commands = {
        0: [("1_sample.json", {"command": "sample"}), ("2_save.json", {"command": "save"})],
        1: [("3_sample.json", {"command": "sample", "indices": [1], "overrides": {"seed": 5}})],
        2: [("4_save_state.json", {"command": "save_state"}), ("5_sample.json", {"command": "sample", "prompts": ["a fish"]})],
        3: [("6_pause.json", {"command": "pause"}), ("7_resume.json", {"command": "resume"})],
        4: [("8_stop.json", {"command": "stop"}), ("9_save.json", {"command": "save"})],
    }
    trainer, args = _run_tiny_training(tmp_path, run_control_on=True, commands=commands)

    results = {name: read_command_result(run_dir, name) for step in commands.values() for name, _ in step}
    assert {name: r["status"] for name, r in results.items()} == {
        "1_sample.json": "ok", "2_save.json": "ok", "3_sample.json": "ok", "4_save_state.json": "ok", "5_sample.json": "error",
        "6_pause.json": "ok", "7_resume.json": "ok", "8_stop.json": "ok", "9_save.json": "expired",
    }  # fmt: skip
    assert [os.path.basename(f) for f in results["1_sample.json"]["result"]["files"]] == ["tiny_000001_100.png", "tiny_000001_101.png"]
    assert "not in the prompt file" in results["5_sample.json"]["error"]
    assert results["2_save.json"]["result"]["path"] == os.path.abspath(str(tmp_path / "tiny-step00000001.safetensors"))
    assert os.path.isdir(results["4_save_state.json"]["result"]["path"])
    assert results["7_resume.json"]["result"]["paused_sec"] >= 0
    assert results["8_stop.json"]["result"]["checkpoint"].endswith("tiny-step00000005.safetensors")
    assert os.path.isdir(results["8_stop.json"]["result"]["state"])
    # (step, enum, seed, steps): the scheduled sampling at step 4 skips the reserved prompt, a command samples it by index
    assert trainer.sampled == [(1, 100, 1, 20), (1, 101, None, 10), (2, 100, 5, None), (4, 0, 1, 20), (4, 2, None, 10)]
    assert len(trainer.weights) == 5  # stopped after step 5: no step 6
    assert not os.path.exists(tmp_path / "tiny.safetensors")  # a stopped run has no final model

    status = read_status(run_dir)
    assert status["state"] == "stopped" and status["progress"]["global_step"] == 5
    assert status["last_checkpoint"]["path"].endswith("tiny-step00000005.safetensors")
    events = [e["event"] for e in read_events(run_dir)]
    assert events[0] == "run_start" and events[-1] == "run_end" and "paused" in events and "resumed" in events
    rows = read_loss_rows(run_dir)[1:]
    assert len(rows) == 10 and {r["image"] for r in rows} == {f"img{i}.png" for i in range(8)}
    assert all(r["loss"] is not None and 0 <= r["timestep"] <= 1000 and (r["width"], r["height"]) == (64, 32) for r in rows)
    assert [r["step"] for r in rows[::2]] == [1, 2, 3, 4, 5]


def test_trainer_base_loop_trains_the_same_with_run_control(tmp_path, no_exit_hooks):
    plain, _ = _run_tiny_training(tmp_path / "off", run_control_on=False)
    observed, _ = _run_tiny_training(tmp_path / "on", run_control_on=True)
    assert len(plain.weights) == len(observed.weights) == 6
    assert all(torch.equal(a, b) for a, b in zip(plain.weights, observed.weights))
    assert not os.path.exists(tmp_path / "off" / "tiny_run")
    assert read_status(str(tmp_path / "on" / "tiny_run"))["state"] == "finished"
    assert os.path.exists(tmp_path / "on" / "tiny.safetensors")


def test_trainer_base_loop_without_sample_prompts_rejects_sample(tmp_path, no_exit_hooks):
    commands = {0: [("1_sample.json", {"command": "sample"})]}
    _run_tiny_training(tmp_path, run_control_on=True, commands=commands, max_train_steps=2, sample_parameters=None)
    result = read_command_result(str(tmp_path / "tiny_run"), "1_sample.json")
    assert result["status"] == "error" and "no sample prompts" in result["error"]


# endregion

# region the extended loop (training/training_loop.py), from its own source


def _nested_functions(path: Path, outer: str, names: list[str]) -> str:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    outer_node = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == outer)
    segments = []
    for name in names:
        node = next(n for n in ast.walk(outer_node) if isinstance(n, ast.FunctionDef) and n.name == name)
        segments.append(textwrap.dedent(ast.get_source_segment(source, node, padded=True)))
    return "\n\n".join(segments)


def _extended_loop_handlers(tmp_path, *, sample_parameters, saved_files=None):
    from musubi_tuner.utils import train_utils

    names = ["command_sample", "command_save", "command_save_state", "command_stop", "command_pause", "command_resume"]
    body = textwrap.indent(_nested_functions(TRAINING / "training_loop.py", "train", names), "    ")
    factory = (
        "def factory(args, accelerator, network, transformer, sample_parameters, optimizer, logger, loss_recorder,\n"
        "            save_checkpoint_with_optional_ema, sample_images_with_optional_ema, run_controller, state):\n"
        "    global_step, epoch, step = state\n"
        "    pause_restore = []\n"
        f"{body}\n"
        "    return dict(sample=command_sample, save=command_save, save_state=command_save_state, stop=command_stop,\n"
        "                pause=command_pause, resume=command_resume)\n"
    )
    namespace = {
        "run_control_lib": run_control,
        "train_utils": train_utils,
        "forced_sampling": sampling_prompts.forced_sampling,
        "offload_optimizer_state_during_validation": lambda *a, **k: contextlib.nullcontext(),
        "clean_memory_on_device": lambda device: None,
        "os": os,
    }
    exec(factory, namespace)
    args = SimpleNamespace(output_dir=str(tmp_path), output_name="ext", save_state_to_huggingface=False, offload_optimizer_during_validation=False)
    calls = []
    sampled = []

    def save_checkpoint(name, network, steps, epoch_no):
        calls.append((name, steps, epoch_no))

    def sample(epoch_no, step_no, forced_parameters=None):
        assert sampling_prompts.should_sample_images(SimpleNamespace(sample_at_first=False, sample_every_n_steps=None, sample_every_n_epochs=None), step_no)
        sampled.append(forced_parameters)
        return list(saved_files or [])

    rc = RunController(str(tmp_path / "ext_run"), status_interval=0.0)
    rc.start({})
    accelerator = SimpleNamespace(
        unwrap_model=lambda m: m, device=torch.device("cpu"), num_processes=1, save_state=lambda d: os.makedirs(d, exist_ok=True)
    )
    loss_recorder = SimpleNamespace(moving_average=0.5, loss_list=[0.5])
    handlers = namespace["factory"](
        args, accelerator, torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), sample_parameters, None, None, loss_recorder,
        save_checkpoint, sample, rc, (7, 0, 2),
    )  # fmt: skip
    return handlers, rc, calls, sampled


def test_extended_loop_handlers_use_the_loops_own_save_and_sampling(tmp_path, no_exit_hooks, monkeypatch):
    from musubi_tuner.utils import train_utils

    monkeypatch.setattr(train_utils, "save_accelerator_state", lambda args, accelerator, state_dir: os.makedirs(state_dir) or "full")
    handlers, rc, calls, sampled = _extended_loop_handlers(
        tmp_path, sample_parameters=[dict(p) for p in SAMPLE_PARAMETERS], saved_files=[str(tmp_path / "sample" / "x.png")]
    )
    assert handlers["save"]({"command": "save"}) == {"path": os.path.abspath(str(tmp_path / "ext-step00000007.safetensors"))}
    assert calls == [("ext-step00000007.safetensors", 7, 0)]

    result = handlers["sample"]({"command": "sample", "indices": [2], "overrides": {"seed": 3}})
    assert result == {"files": [os.path.abspath(str(tmp_path / "sample" / "x.png"))]}
    assert [(p["prompt"], p["enum"], p["seed"]) for p in sampled[0]] == [("a bird", 100, 3)]
    with pytest.raises(run_control.CommandError, match="out of range"):
        handlers["sample"]({"command": "sample", "indices": [5]})

    state = handlers["save_state"]({"command": "save_state"})["path"]
    assert state == os.path.abspath(str(tmp_path / "ext-step00000007-state"))
    metadata = train_utils.load_resume_metadata(state)
    assert (metadata["global_step"], metadata["epoch"], metadata["step_in_epoch"], metadata["loss_avg"]) == (7, 1, 3, 0.5)

    stop = handlers["stop"]({"command": "stop", "save_state": False})
    assert set(stop) == {"checkpoint"} and rc.stop_requested


def test_extended_loop_pause_and_resume_handlers(tmp_path, no_exit_hooks):
    handlers, rc, _, _ = _extended_loop_handlers(tmp_path, sample_parameters=None)
    with pytest.raises(run_control.CommandError, match="not paused"):
        handlers["resume"]({"command": "resume"})
    result = handlers["pause"]({"command": "pause"})
    assert set(result) == {"vram_before", "vram_after"} and rc.paused
    with pytest.raises(run_control.CommandError, match="already paused"):
        handlers["pause"]({"command": "pause"})
    assert handlers["resume"]({"command": "resume"})["paused_sec"] >= 0 and not rc.paused
    with pytest.raises(run_control.CommandError, match="no sample prompts"):
        handlers["sample"]({"command": "sample"})


def test_extended_loop_sampling_wrapper_skips_reserved_prompts_and_samples_forced_ones(tmp_path, no_exit_hooks):
    body = textwrap.indent(_nested_functions(TRAINING / "training_loop.py", "train", ["sample_images_with_optional_ema"]), "    ")
    factory = (
        "def factory(self, args, accelerator, vae, transformer, network, sample_parameters, dit_dtype, run_controller):\n"
        "    last_sampled_step = None\n"
        "    apply_ema_weights_for_eval = apply_self_flow_weights_for_eval = lambda: None\n"
        "    restore_self_flow_weights_for_eval = restore_ema_weights_for_eval = lambda _: None\n"
        f"{body}\n"
        "    return sample_images_with_optional_ema\n"
    )
    namespace = {
        "should_sample_images": sampling_prompts.should_sample_images,
        "scheduled_sample_parameters": sampling_prompts.scheduled_sample_parameters,
        "run_control_lib": run_control,
    }
    exec(factory, namespace)
    args = SimpleNamespace(output_dir=str(tmp_path), sample_at_first=False, sample_every_n_steps=5, sample_every_n_epochs=None)
    sampled = []

    class Trainer:
        def on_before_sample_images(self, *a):
            pass

        def on_after_sample_images(self, *a):
            pass

        def sample_images(self, accelerator, args, epoch, steps, vae, transformer, parameters, dit_dtype):
            if sampling_prompts.should_sample_images(args, steps, epoch):
                sampled.append((steps, [p["enum"] for p in parameters]))
                os.makedirs(tmp_path / "sample", exist_ok=True)
                (tmp_path / "sample" / f"s{steps}.png").write_bytes(b"x")

    rc = RunController(str(tmp_path / "run"), status_interval=0.0)
    rc.start({})
    network = torch.nn.Linear(2, 2)
    wrapper = namespace["factory"](Trainer(), args, None, None, None, network, [dict(p) for p in SAMPLE_PARAMETERS], None, rc)
    assert wrapper(None, 3) == []  # not due
    assert [os.path.basename(p) for p in wrapper(None, 5)] == ["s5.png"]
    forced = run_control.build_forced_sample_parameters(SAMPLE_PARAMETERS, indices=[1])
    with sampling_prompts.forced_sampling():
        assert [os.path.basename(p) for p in wrapper(None, 6, forced_parameters=forced)] == ["s6.png"]
    assert sampled == [(5, [0, 2]), (6, [100])] and network.training
    assert read_status(rc.run_dir)["last_sample"]["files"] == ["s6.png"]


def test_both_loops_process_commands_after_the_optimizer_step_and_stop_without_the_final_save():
    for path in (TRAINING / "training_loop.py", TRAINING / "trainer_base.py"):
        source = path.read_text(encoding="utf-8")
        assert source.index("run_controller.process_commands(command_handlers") > source.index("global_step += 1")
        assert "run_controller.wait_while_paused(command_handlers" in source
        assert source.count('run_controller.finish("stopped")') >= 1
        assert source.index("if run_controller.stop_requested:\n") < source.index("get_last_ckpt_name(args.output_name)")


# endregion
