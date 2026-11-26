"""File-based observation and control of a running training (``--run_control``).

Port of kohya-ss sd-scripts 0.13.0 run control (e82e713, 1f4e8b3, f40aa1d, 6da0d73, a115793, 0936383) for the fork's two
training loops (``training/training_loop.py`` and ``training/trainer_base.py``). The file formats are kohya's, so the
same readers (``tools/run_control_cli.py``, ``tools/analyze_run_loss.py`` of sd-scripts, the SECourses GUI) work for both.

A run directory ``<output_dir>/<output_name>_run`` receives plain files that a human, a script or an AI agent can read
while the training is running:

- ``manifest.json``: written once at start. Resolved arguments, dataset summary, environment.
- ``status.json``: current snapshot (state, step, loss, lr, speed, ETA, VRAM, last outputs). Overwritten every few seconds.
- ``events.jsonl``: append-only log, one JSON object per line (run start/end, checkpoints, states, samples, anomalies).
- ``loss.jsonl``: append-only log of the loss of each training sample (item, timestep, loss, size), where the loop has
  per-sample losses. ``status.json`` says in ``loss_log`` whether this run writes it.

Commands: JSON files put into ``commands/`` are executed after the next optimizer step (sample, save, save_state, stop,
pause, resume); the result is written to ``commands/done/``. The handlers come from the training loop, so a command
saves and samples with the loop's own functions.

Writing these files never breaks the training: I/O errors are logged once and ignored. Only the main process writes;
other processes get a disabled controller, whose methods do nothing.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import copy
import datetime
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Optional

import torch

import logging

logger = logging.getLogger(__name__)


SCHEMA_VERSION = 1
MB = 1024 * 1024
RUN_DIR_SUFFIX = "_run"
DEFAULT_OUTPUT_NAME = "last"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.json"
EVENTS_FILE = "events.jsonl"
LOSS_FILE = "loss.jsonl"
COMMANDS_DIR = "commands"  # command files (*.json) are put here from outside
COMMANDS_DONE_DIR = "done"  # in COMMANDS_DIR. the processed commands are moved here with the result

# the dataset's batch manager adds the item keys and the bucket resolution to each batch while this is "1"
ITEM_KEYS_ENV = "MUSUBI_RUN_CONTROL_ITEM_KEYS"

# a command file which cannot be parsed is retried for this time, in case it is still being written
COMMAND_PARSE_GRACE_SEC = 2.0

# while the training is paused, only these commands are executed. the others wait until the training is resumed
COMMANDS_WHILE_PAUSED = ["resume", "stop", "pause"]
PAUSE_POLL_INTERVAL_SEC = 0.5

# key of the batch dict in which the step and the epoch of the batch are kept for the per-sample loss log
BATCH_TAG_KEY = "run_control_step_epoch"

# the file names of the samples of a `sample` command use numbers from this, not to overwrite the scheduled samples
FORCED_PROMPT_ENUM_OFFSET = 100

SENSITIVE_ARGS = ["wandb_api_key", "huggingface_token"]
REDACTED = "***"

# The tag frequency is large and already stored in the model metadata, so it is not copied to the manifest.
MANIFEST_EXCLUDED_METADATA_KEYS = ["ss_tag_frequency"]

PACKAGES_IN_MANIFEST = [
    "torch",
    "torchvision",
    "accelerate",
    "diffusers",
    "transformers",
    "safetensors",
    "numpy",
    "bitsandbytes",
    "xformers",
    "prodigyopt",
    "schedulefree",
]

TRACEBACK_MAX_LINES = 30

# sample prompt keys a `sample` command may override (kohya's names; `scale` is the CFG scale, musubi's `cfg_scale`)
OVERRIDE_KEY_ALIASES = {"scale": "cfg_scale", "steps": "sample_steps", "guidance": "guidance_scale"}


class CommandError(Exception):
    """Raised by a command handler when the command cannot be executed as requested (e.g. invalid arguments), before
    anything is changed in the training. The message is returned to the sender and the training continues."""


def add_run_control_arguments(parser: argparse.ArgumentParser) -> None:
    if "--run_control" in parser._option_string_actions:
        return
    parser.add_argument(
        "--run_control",
        action="store_true",
        help="write machine-readable manifest, status, event and per-sample loss files of the training to"
        " `<output_dir>/<output_name>_run`, and accept commands (sample / save / save_state / stop / pause / resume) put"
        " into its `commands` folder (kohya-ss sd-scripts run control)"
        " / 学習のマニフェスト、状態、イベント、サンプルごとの loss を `<output_dir>/<output_name>_run` に書き出し、"
        "その `commands` フォルダのコマンドを受け付ける",
    )


def get_run_dir(args: argparse.Namespace) -> str:
    model_name = DEFAULT_OUTPUT_NAME if not getattr(args, "output_name", None) else args.output_name
    return os.path.join(args.output_dir, model_name + RUN_DIR_SUFFIX)


def get_sample_dir(args: argparse.Namespace) -> str:
    # the same as the sampling functions of the trainers
    return os.path.join(args.output_dir, "sample")


def to_mb(num_bytes: Optional[int]) -> Optional[int]:
    return None if num_bytes is None else int(num_bytes) // MB


def to_json_safe(obj: Any) -> Any:
    """Convert to something `json.dump` writes as strict JSON. Non-finite floats become None, unknown objects become str."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, torch.Tensor) and obj.numel() == 1:
        return to_json_safe(obj.item())
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        try:
            return to_json_safe(obj.item())
        except Exception:
            pass
    return str(obj)


def write_json_atomic(path: str, obj: Any) -> bool:
    """Write to a temporary file and rename, so that readers never see a partial file.

    Returns False if it could not be written, e.g. because another process has the file open on Windows.
    The caller is expected to retry later.
    """
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(to_json_safe(obj), f, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp_path, path)
        return True
    except OSError:
        return False


def redact_args(args: argparse.Namespace) -> dict:
    redacted = {}
    for k, v in vars(args).items():
        redacted[k] = REDACTED if (k in SENSITIVE_ARGS and v is not None) else v
    return redacted


def redact_command_line(argv: list[str]) -> list[str]:
    redacted = []
    redact_next = False
    for arg in argv:
        if redact_next:
            redacted.append(REDACTED)
            redact_next = False
            continue
        if arg.startswith("--"):
            name, sep, _ = arg[2:].partition("=")
            if name in SENSITIVE_ARGS:
                if sep:
                    redacted.append(f"--{name}={REDACTED}")
                else:
                    redacted.append(arg)
                    redact_next = True
                continue
        redacted.append(arg)
    return redacted


def decode_metadata(metadata: dict) -> dict:
    """The model metadata keeps nested values as JSON strings and numbers as strings. Decode the nested ones for readability."""
    decoded = {}
    for k, v in metadata.items():
        if k in MANIFEST_EXCLUDED_METADATA_KEYS:
            continue
        if isinstance(v, str) and v[:1] in ("{", "["):
            try:
                v = json.loads(v)
            except ValueError:
                pass
        if k == "ss_datasets" and isinstance(v, list):
            v = [{dk: dv for dk, dv in d.items() if dk != "tag_frequency"} if isinstance(d, dict) else d for d in v]
        decoded[k] = v
    return decoded


def get_git_revision_hash() -> Optional[str]:
    try:
        root = os.path.dirname(os.path.abspath(__file__))
        kwargs = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5, check=False, **kwargs
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def get_device_descriptions() -> list[dict]:
    devices = []
    try:
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append({"device": f"cuda:{index}", "name": props.name, "total_memory": props.total_memory})
    except Exception:
        pass
    return devices


def get_device_memory_stats() -> list[dict]:
    """Memory of each CUDA device this process has initialized (allocated / reserved / peak allocated, bytes)."""
    stats = []
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return stats
        for index in range(torch.cuda.device_count()):
            reserved = torch.cuda.memory_reserved(index)
            if reserved == 0 and index != torch.cuda.current_device():
                continue  # not used by this process
            stats.append(
                {
                    "device": f"cuda:{index}",
                    "allocated": torch.cuda.memory_allocated(index),
                    "reserved": reserved,
                    "peak_allocated": torch.cuda.max_memory_allocated(index),
                }
            )
    except Exception:
        pass
    return stats


def get_environment_info() -> dict:
    packages = {}
    for name in PACKAGES_IN_MANIFEST:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    gpus = [{"device": d["device"], "name": d["name"], "total_memory_mb": to_mb(d["total_memory"])} for d in get_device_descriptions()]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda": torch.version.cuda,
        "packages": packages,
        "gpus": gpus,
    }


def build_manifest(args: argparse.Namespace, metadata: Optional[dict] = None, training: Optional[dict] = None) -> dict:
    """Build the content of manifest.json (kohya's fields; ``musubi_tuner_commit_hash`` for the commit)."""
    return {
        "script": os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else None,
        "command_line": redact_command_line(sys.argv[1:]),
        "cwd": os.getcwd(),
        "musubi_tuner_commit_hash": get_git_revision_hash(),
        "training": training or {},
        "outputs": {
            "output_dir": os.path.abspath(args.output_dir),
            "output_name": getattr(args, "output_name", None),
            "sample_dir": os.path.abspath(get_sample_dir(args)),
            "logging_dir": os.path.abspath(args.logging_dir) if getattr(args, "logging_dir", None) else None,
        },
        "environment": get_environment_info(),
        "args": redact_args(args),
        "metadata": decode_metadata(metadata) if metadata is not None else {},
    }


def create_run_controller(args: argparse.Namespace, is_main_process: bool = True) -> "RunController":
    """Returns an enabled controller only if `--run_control` is specified and this is the main process."""
    if not getattr(args, "run_control", False) or not is_main_process:
        return RunController(None)
    return RunController(get_run_dir(args))


def list_sample_files(sample_dir: str) -> dict[str, float]:
    """name -> mtime of the files in the sample directory (the samplers of the trainers write there)."""
    files = {}
    try:
        with os.scandir(sample_dir) as it:
            for entry in it:
                if entry.is_file():
                    try:
                        files[entry.name] = entry.stat().st_mtime
                    except OSError:
                        pass
    except OSError:
        pass
    return files


class RunController:
    """Writes the status and the events of a training run. All methods are no-op if `run_dir` is None."""

    def __init__(self, run_dir: Optional[str], *, status_interval: float = 5.0):
        self.run_dir = run_dir
        self.status_interval = status_interval

        self.run_id: Optional[str] = None
        self._pid = os.getpid()
        self._started = False
        self._finished = False
        self._warned_io_error = False
        self._error: Optional[dict] = None
        self._prev_excepthook = None

        self._status: dict = {}
        self._epoch = 0  # current epoch, 1-based. 0 before the first epoch
        self._last_status_write = 0.0

        # speed and timing
        self._first_step: Optional[int] = None
        self._first_step_time = 0.0
        self._window_step = 0
        self._window_time = 0.0
        self._window_batches = 0
        self._window_data_wait = 0.0
        self._last_step_end: Optional[float] = None

        # per-sample losses, not yet written.
        # (step, epoch, item keys, sizes (h, w), loss weights, (dataset, subset) indices, timestep tensor, loss tensor)
        self._pending_losses: list[tuple] = []

        # commands
        self._stop_requested = False
        self._commands_disabled_reason: Optional[str] = None
        self._paused_since: Optional[float] = None
        self._paused_total = 0.0  # seconds, excluded from the ETA
        self._processed_commands: set[str] = set()  # not to run a command twice if its file could not be removed

    @property
    def enabled(self) -> bool:
        return self.run_dir is not None

    # region file writing

    def _warn_io_error(self, message: str):
        if not self._warned_io_error:
            self._warned_io_error = True
            logger.warning(f"run control: {message}. Training continues. This warning is shown only once.")

    def log_event(self, event: str, step: Optional[int] = None, **fields):
        """Append one line to events.jsonl."""
        if not self.enabled or not self._started:
            return
        now = time.time()
        record = {
            "ts": now,
            "time": datetime.datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "event": event,
            "step": step,
            "epoch": self._epoch,
        }
        record.update(fields)
        self._append_lines(EVENTS_FILE, [record])

    def _append_lines(self, file_name: str, records: list[dict]):
        try:
            with open(os.path.join(self.run_dir, file_name), "a", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(to_json_safe(record), ensure_ascii=False, allow_nan=False) + "\n")
        except OSError as e:
            self._warn_io_error(f"failed to write to {file_name}: {e}")

    def status_due(self) -> bool:
        """True when the next `on_step_end` writes the status (the caller may then gather its step logs)."""
        if not self.enabled or not self._started:
            return False
        return self._status.get("state") != "running" or time.time() - self._last_status_write >= self.status_interval

    def _write_status(self, force: bool = False):
        if not self.enabled or not self._started:
            return
        now = time.time()
        if not force and now - self._last_status_write < self.status_interval:
            return
        self._flush_sample_losses()
        self._status["updated_at"] = now
        self._status["vram"] = self._get_vram()
        # if this fails (another process may be reading the file on Windows), it is retried at the next step
        if write_json_atomic(os.path.join(self.run_dir, STATUS_FILE), self._status):
            self._last_status_write = now

    @staticmethod
    def _get_vram() -> list[dict]:
        return [
            {
                "device": stats["device"],
                "allocated_mb": to_mb(stats["allocated"]),
                "reserved_mb": to_mb(stats["reserved"]),
                "peak_allocated_mb": to_mb(stats["peak_allocated"]),
            }
            for stats in get_device_memory_stats()
        ]

    # endregion

    # region lifecycle

    def start(
        self,
        manifest: dict,
        *,
        max_train_steps: Optional[int] = None,
        num_train_epochs: Optional[int] = None,
        global_step: int = 0,
        loss_log: Optional[str] = None,
    ):
        """Create the run directory, write manifest.json and the first status.json.

        ``global_step`` is the step the training starts from (resumed). ``loss_log`` is None when this loop writes
        loss.jsonl, else the reason it does not (written to ``status.json`` as ``loss_log``).
        """
        if not self.enabled or self._started:
            return

        now = time.time()
        self.run_id = f"{datetime.datetime.fromtimestamp(now):%Y%m%d-%H%M%S}-{self._pid}"

        try:
            os.makedirs(self.run_dir, exist_ok=True)
        except OSError as e:
            self._warn_io_error(f"failed to create the run directory {self.run_dir}: {e}")
            self.run_dir = None  # disable
            return

        manifest = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id, "created_at": now, "pid": self._pid, **manifest}
        if not write_json_atomic(os.path.join(self.run_dir, MANIFEST_FILE), manifest):
            self._warn_io_error(f"failed to write {MANIFEST_FILE}")

        self._started = True
        self._status = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "pid": self._pid,
            "state": "starting",
            "started_at": now,
            "updated_at": now,
            "progress": {
                "global_step": global_step,
                "max_train_steps": max_train_steps,
                "epoch": 0,
                "num_train_epochs": num_train_epochs,
            },
            "loss": {"current": None, "average": None},
            "lr": {},
            "metrics": {},
            "speed": {"steps_per_sec": None, "sec_per_step": None, "elapsed_sec": 0.0, "eta_sec": None},
            "timing": {"data_wait_sec_per_batch": None, "data_wait_ratio": None},
            "vram": [],
            "last_checkpoint": None,
            "last_state": None,
            "last_sample": None,
            "last_command": None,
            "paused_since": None,
            "anomalies": {},
            "loss_log": {"enabled": loss_log is None, "reason": loss_log},
            "error": None,
        }
        if loss_log is None:
            os.environ[ITEM_KEYS_ENV] = "1"  # the batches carry their item keys (dataset/bucket.py)

        # commands which were sent before this run started must not be executed (e.g. `stop` for the previous run)
        self._expire_pending_commands("the command was sent before the training started")

        self.log_event("run_start", step=global_step, run_dir=os.path.abspath(self.run_dir), manifest=MANIFEST_FILE)
        # the file is appended over the runs, so each run starts with a line which has the run_id
        if loss_log is None:
            self._append_lines(LOSS_FILE, [{"run_id": self.run_id, "ts": now}])
        self._write_status(force=True)
        self._install_exit_hooks()
        logger.info(f"run control is enabled. run directory: {self.run_dir}")

    def finish(self, state: str = "finished"):
        """Write the final status. `state` is one of `finished`, `stopped`, `failed`, `interrupted`, `aborted`."""
        if not self.enabled or not self._started or self._finished:
            return
        self._finished = True
        self._expire_pending_commands("the training ended before the command was executed")
        self._status["state"] = state
        self._status["paused_since"] = None
        self._status["error"] = self._error
        self._update_speed(time.time(), end_of_window=False)
        self.log_event("run_end", step=self._status["progress"]["global_step"], state=state, error=self._error)
        self._write_status(force=True)

    def _install_exit_hooks(self):
        # The training loop is long and has no single exit point, so the end of the process is watched instead.
        # A hard kill cannot be caught: the status stays `running` with an old `updated_at`.
        self._prev_excepthook = sys.excepthook

        def excepthook(exc_type, exc, tb):
            lines = traceback.format_exception(exc_type, exc, tb)
            self._error = {
                "type": exc_type.__name__,
                "message": str(exc),
                "traceback": "".join(lines).splitlines()[-TRACEBACK_MAX_LINES:],
            }
            self._prev_excepthook(exc_type, exc, tb)

        sys.excepthook = excepthook
        atexit.register(self._on_exit)

    def record_exception(self, exc: BaseException):
        """Record an exception that ends the training (for loops that catch it before sys.excepthook would)."""
        if self._error is None:
            self._error = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exception(type(exc), exc, exc.__traceback__)[-TRACEBACK_MAX_LINES:],
            }

    def _on_exit(self):
        if self._finished or os.getpid() != self._pid:
            return
        if self._error is None:
            state = "aborted"  # exited without an exception before the training finished
        elif self._error["type"] == "KeyboardInterrupt":
            state = "interrupted"
        else:
            state = "failed"
        self.finish(state)

    # endregion

    # region training loop hooks

    def on_epoch_start(self, *, epoch: int):
        """Call at the start of each epoch. `epoch` is 1-based. The events after this are recorded with this epoch."""
        if not self.enabled or not self._started:
            return
        self._epoch = epoch
        self._status["progress"]["epoch"] = epoch

    def on_batch_fetched(self, batch: Optional[dict] = None, *, global_step: Optional[int] = None):
        """Call at the top of the loop body, to measure the time waiting for the DataLoader.

        If `batch` and `global_step` (the number of optimizer steps done before this batch) are given, the batch is
        tagged with the step and the epoch for `record_sample_losses`.
        """
        if not self.enabled or not self._started:
            return
        if isinstance(batch, dict) and global_step is not None:
            batch[BATCH_TAG_KEY] = (global_step + 1, self._epoch)
        if self._last_step_end is not None:
            self._window_data_wait += time.perf_counter() - self._last_step_end
            self._window_batches += 1

    def on_step_end(
        self,
        *,
        global_step: int,
        loss: Optional[float] = None,
        average_loss: Optional[float] = None,
        logs: Optional[dict] = None,
    ):
        """Call at the end of the loop body for each batch.

        Args:
            global_step: number of optimizer steps done so far.
            loss: loss of this batch.
            average_loss: moving average of the loss.
            logs: step logs for the trackers. `lr/*` goes to `lr`, the rest except `loss/*` goes to `metrics`.
        """
        if not self.enabled or not self._started:
            return

        now = time.time()
        status = self._status
        state_changed = status["state"] != "running"
        status["state"] = "running"
        status["progress"]["global_step"] = global_step
        status["loss"]["current"] = loss
        status["loss"]["average"] = average_loss
        if logs is not None:
            status["lr"] = {k[len("lr/") :]: v for k, v in logs.items() if k.startswith("lr/")}
            status["metrics"] = {
                k: v
                for k, v in logs.items()
                if not k.startswith("lr/") and not k.startswith("loss/") and isinstance(v, (int, float, bool))
            }

        if loss is not None and not math.isfinite(loss):
            count = status["anomalies"].get("non_finite_loss", 0) + 1
            status["anomalies"]["non_finite_loss"] = count
            if count == 1:  # only the first one is logged as an event, the status has the count
                self.log_event("anomaly", step=global_step, kind="non_finite_loss", loss=str(loss))
                state_changed = True

        if self._first_step is None:
            self._first_step = global_step
            self._first_step_time = now
            self._window_step = global_step
            self._window_time = now

        if state_changed or now - self._last_status_write >= self.status_interval:
            self._update_speed(now, end_of_window=True)
            self._write_status(force=True)

        self._last_step_end = time.perf_counter()

    def _update_speed(self, now: float, end_of_window: bool):
        if self._first_step is None:
            return
        status = self._status
        global_step = status["progress"]["global_step"]
        speed = status["speed"]
        speed["elapsed_sec"] = now - status["started_at"]

        window_steps = global_step - self._window_step
        window_sec = now - self._window_time
        if window_steps > 0 and window_sec > 0:
            speed["steps_per_sec"] = window_steps / window_sec
            speed["sec_per_step"] = window_sec / window_steps
            if self._window_batches > 0:
                status["timing"]["data_wait_sec_per_batch"] = self._window_data_wait / self._window_batches
                status["timing"]["data_wait_ratio"] = min(1.0, self._window_data_wait / window_sec)

        # ETA is from the average since the first step, which includes the time for sampling and saving (not the pauses)
        total_steps = global_step - self._first_step
        total_sec = now - self._first_step_time - self._paused_total
        max_train_steps = status["progress"]["max_train_steps"]
        if total_steps > 0 and total_sec > 0 and max_train_steps is not None:
            speed["eta_sec"] = max(0, max_train_steps - global_step) * total_sec / total_steps

        if end_of_window and window_steps > 0:
            self._window_step = global_step
            self._window_time = now
            self._window_batches = 0
            self._window_data_wait = 0.0

    def disable_loss_log(self, reason: str):
        """This run has no per-sample loss after all (found at the first batch): `status.json` says so."""
        if not self.enabled or not self._started or not self._status.get("loss_log", {}).get("enabled"):
            return
        self._pending_losses = []
        self._status["loss_log"] = {"enabled": False, "reason": reason}
        self.log_event("loss_log_disabled", step=self._status["progress"]["global_step"], reason=reason)
        self._write_status(force=True)

    @property
    def records_sample_losses(self) -> bool:
        return self.enabled and self._started and not self._finished and bool(self._status.get("loss_log", {}).get("enabled"))

    def record_sample_losses(self, batch: dict, timesteps: Optional[torch.Tensor], losses: torch.Tensor):
        """Call for each training batch with the loss of each sample, shape (B,) (or per element: it is averaged over
        all but the first dimension on the device), before it is averaged over the batch.

        Only the references to the (detached) tensors are kept. They are converted and written to loss.jsonl together
        with the status, so that the training is not synchronized with the device here.
        """
        if not self.records_sample_losses or not isinstance(batch, dict) or not isinstance(losses, torch.Tensor):
            return
        image_keys = batch.get("image_keys", batch.get("item_keys"))
        if image_keys is None or losses.ndim == 0 or losses.shape[0] != len(image_keys):
            return  # the dataset does not provide the keys, or the loss is not per sample
        with torch.no_grad():
            losses = losses.detach()
            if losses.ndim > 1:
                losses = losses.float().mean(dim=tuple(range(1, losses.ndim)))
        step, epoch = batch.get(BATCH_TAG_KEY, (None, self._epoch))
        sizes_hw = batch.get("target_sizes_hw")
        if sizes_hw is None and batch.get("item_bucket_reso") is not None:
            reso = list(batch["item_bucket_reso"])  # (width, height[, frames]) of the bucket
            sizes_hw = [(reso[1], reso[0])] * len(image_keys) if len(reso) >= 2 else None
        subset_indices = batch.get("subset_indices")
        self._pending_losses.append(
            (
                step,
                epoch,
                [str(key) for key in image_keys],
                sizes_hw.tolist() if isinstance(sizes_hw, torch.Tensor) and not sizes_hw.is_cuda else sizes_hw,
                batch.get("loss_weights"),
                list(subset_indices) if subset_indices is not None else None,
                timesteps.detach() if isinstance(timesteps, torch.Tensor) else None,
                losses,
            )
        )

    def _flush_sample_losses(self):
        if not self._pending_losses:
            return
        pending, self._pending_losses = self._pending_losses, []

        def to_list(values, n):
            if isinstance(values, torch.Tensor):
                values = values.detach().float().reshape(-1).tolist() if values.numel() == n else None
            if isinstance(values, (list, tuple)) and len(values) == n:
                return list(values)
            return [None] * n

        rows = []
        for step, epoch, image_keys, sizes_hw, loss_weights, subset_indices, timesteps, losses in pending:
            try:
                n = len(image_keys)
                loss_values = to_list(losses, n)
                timestep_values = to_list(timesteps, n)
                weight_values = to_list(loss_weights, n)
                if isinstance(sizes_hw, torch.Tensor):
                    sizes_hw = sizes_hw.tolist()
                if not isinstance(sizes_hw, (list, tuple)) or len(sizes_hw) != n:
                    sizes_hw = [(None, None)] * n
                if subset_indices is None or len(subset_indices) != n:
                    subset_indices = [(None, None)] * n
                for i in range(n):
                    rows.append(
                        {
                            "step": step,
                            "epoch": epoch,
                            "image": image_keys[i],
                            "dataset": subset_indices[i][0],
                            "subset": subset_indices[i][1],
                            "timestep": timestep_values[i],
                            "loss": loss_values[i],
                            "width": sizes_hw[i][1],
                            "height": sizes_hw[i][0],
                            "batch_size": n,
                            "loss_weight": weight_values[i] if weight_values[i] is not None else 1.0,
                        }
                    )
            except Exception:
                pass  # e.g. the device is not usable any more after an error. the rows of this batch are lost
        if rows:
            self._append_lines(LOSS_FILE, rows)

    def on_epoch_end(self, *, global_step: int, average_loss: Optional[float] = None):
        """Call at the very end of each epoch, after saving and sampling."""
        if not self.enabled or not self._started:
            return
        self.log_event("epoch_end", step=global_step, average_loss=average_loss)
        # validation, saving and sampling at the end of the epoch must not be counted as waiting for data
        self._last_step_end = None

    def record_checkpoint(self, path: str, *, step: int):
        if not self.enabled or not self._started:
            return
        path = os.path.abspath(path)
        self._status["last_checkpoint"] = {"path": path, "step": step, "epoch": self._epoch, "time": time.time()}
        self.log_event("checkpoint_saved", step=step, path=path)
        self._write_status(force=True)

    def record_state(self, path: Optional[str], *, step: int):
        if not self.enabled or not self._started or path is None:
            return
        path = os.path.abspath(path)
        self._status["last_state"] = {"path": path, "step": step, "epoch": self._epoch, "time": time.time()}
        self.log_event("state_saved", step=step, path=path)
        self._write_status(force=True)

    @contextlib.contextmanager
    def watch_samples(self, sample_dir, *, step: int):
        """Wrap a call of the sampling function, which decides by itself whether it generates samples at this step.
        The files written to the sample directory (a path, or the training args) in the context are recorded; yields
        the list of their paths."""
        if not self.enabled or not self._started:
            yield []
            return
        if not isinstance(sample_dir, str):
            sample_dir = get_sample_dir(sample_dir)
        before = list_sample_files(sample_dir)
        saved: list[str] = []
        try:
            yield saved
        finally:
            after = list_sample_files(sample_dir)
            saved.extend(
                os.path.join(sample_dir, name) for name, mtime in sorted(after.items(), key=lambda item: item[1]) if before.get(name) != mtime
            )
            self.record_samples(saved, step=step)

    def record_samples(self, paths: list[str], *, step: int):
        if not self.enabled or not self._started or not paths:
            return
        sample_dir = os.path.abspath(os.path.dirname(paths[0]))
        files = [os.path.basename(path) for path in paths]
        self._status["last_sample"] = {"dir": sample_dir, "files": files, "step": step, "epoch": self._epoch, "time": time.time()}
        self.log_event("samples_generated", step=step, dir=sample_dir, files=files)
        self._write_status(force=True)

    # endregion

    # region commands

    @property
    def stop_requested(self) -> bool:
        """True after `request_stop`. The training loop should end the training without the final save."""
        return self._stop_requested

    def request_stop(self):
        self._stop_requested = True

    @property
    def paused(self) -> bool:
        return self._paused_since is not None

    def set_paused(self, paused: bool, *, step: int) -> Optional[float]:
        """Record that the training is paused / resumed. Returns the paused seconds when resumed.
        The training loop offloads / restores the models, and calls `wait_while_paused` after pausing."""
        if not self.enabled or not self._started or paused == self.paused:
            return None
        now = time.time()
        if paused:
            self._paused_since = now
            self._status["state"] = "paused"
            self._status["paused_since"] = now
            self.log_event("paused", step=step)
            self._write_status(force=True)
            return None

        paused_sec = now - self._paused_since
        self._paused_since = None
        self._paused_total += paused_sec
        self._status["state"] = "running"
        self._status["paused_since"] = None
        # the paused time must not be counted for the speed and for the wait for the data
        self._window_step = self._status["progress"]["global_step"]
        self._window_time = now
        self._window_batches = 0
        self._window_data_wait = 0.0
        self._last_step_end = None
        self.log_event("resumed", step=step, paused_sec=paused_sec)
        self._write_status(force=True)
        return paused_sec

    def wait_while_paused(self, handlers: dict[str, Callable[[dict], Optional[dict]]], *, step: int):
        """Block until the training is resumed or stopped by a command. Only the commands in COMMANDS_WHILE_PAUSED
        are executed here; the others are left and executed after the training is resumed."""
        while self.paused and not self._stop_requested:
            self.process_commands(handlers, step=step, only=COMMANDS_WHILE_PAUSED)
            if not self.paused or self._stop_requested:
                break
            self._write_status(force=False)  # keeps `updated_at` fresh, so that readers know the process is alive
            time.sleep(PAUSE_POLL_INTERVAL_SEC)

    def current_vram(self) -> list[dict]:
        """The same as `vram` in the status."""
        return self._get_vram()

    def disable_commands(self, reason: str):
        """Commands are answered with the error `reason` instead of being executed."""
        self._commands_disabled_reason = reason

    def _list_command_files(self) -> list[str]:
        try:
            with os.scandir(os.path.join(self.run_dir, COMMANDS_DIR)) as it:
                names = [e.name for e in it if e.name.endswith(".json") and e.is_file()]
        except OSError:
            return []  # the directory does not exist: no command was sent
        return sorted(name for name in names if name not in self._processed_commands)

    def has_commands(self) -> bool:
        """Cheap check (one directory listing) whether a command waits; `process_commands` reads them."""
        if not self.enabled or not self._started or self._finished:
            return False
        return bool(self._list_command_files())

    def _finish_command(self, name: str, command: Optional[dict], status: str, *, step: int, **fields):
        """Write the result to the done directory and remove the command file."""
        now = time.time()
        commands_dir = os.path.join(self.run_dir, COMMANDS_DIR)
        record = {
            "run_id": self.run_id,
            "command": command,
            "status": status,
            "step": step,
            "epoch": self._epoch,
            "finished_at": now,
            **fields,
        }
        self._processed_commands.add(name)
        try:
            os.makedirs(os.path.join(commands_dir, COMMANDS_DONE_DIR), exist_ok=True)
            if not write_json_atomic(os.path.join(commands_dir, COMMANDS_DONE_DIR, name), record):
                self._warn_io_error(f"failed to write the result of the command {name}")
            os.remove(os.path.join(commands_dir, name))
        except OSError as e:
            self._warn_io_error(f"failed to finish the command {name}: {e}")

        command_name = command.get("command") if isinstance(command, dict) else None
        self._status["last_command"] = {"file": name, "command": command_name, "status": status, "step": step, "time": now}
        self.log_event("command_finished", step=step, file=name, command=command_name, status=status, **fields)

    def _expire_pending_commands(self, reason: str):
        if not self.enabled or not self._started:
            return
        for name in self._list_command_files():
            self._finish_command(name, None, "expired", step=self._status["progress"]["global_step"], error=reason)

    def process_commands(
        self, handlers: dict[str, Callable[[dict], Optional[dict]]], *, step: int, only: Optional[list[str]] = None
    ):
        """Execute the command files in the commands directory. Call at a step boundary, after the optimizer step.

        A command file is a JSON object with `command` (the name) and the arguments of the command. `handlers` maps
        the command name to a function which takes the command dict and returns the result dict.
        A handler raises CommandError if the command cannot be executed as requested: the error is reported to the
        sender and the training continues. Other exceptions are reported and raised again, the same as a failure of
        the scheduled sampling or saving: the training may be in the middle of the operation and cannot continue.

        If `only` is given, the other commands are left in the directory for a later call.
        The processing ends after a command which stops or pauses the training; the rest is left.
        """
        if not self.enabled or not self._started or self._finished:
            return
        for name in self._list_command_files():
            path = os.path.join(self.run_dir, COMMANDS_DIR, name)
            try:
                with open(path, encoding="utf-8") as f:
                    command = json.load(f)
                if not isinstance(command, dict) or not isinstance(command.get("command"), str):
                    raise ValueError("a command must be a JSON object with `command`")
            except (OSError, ValueError) as e:
                try:
                    age = time.time() - os.stat(path).st_mtime
                except OSError:
                    continue  # removed by the sender
                if age >= COMMAND_PARSE_GRACE_SEC:
                    self._finish_command(name, None, "error", step=step, error=f"invalid command file: {e}")
                continue  # may be still being written. retried at the next step

            command_name = command["command"]
            if only is not None and command_name not in only:
                continue
            if self._commands_disabled_reason is not None:
                self._finish_command(name, command, "error", step=step, error=self._commands_disabled_reason)
                continue
            self.log_event("command_received", step=step, file=name, command=command_name)
            logger.info(f"run control: command `{command_name}` ({name}) at step {step}")
            handler = handlers.get(command_name)
            if handler is None:
                error = f"unknown command `{command_name}`. available commands: {', '.join(sorted(handlers))}"
                self._finish_command(name, command, "error", step=step, error=error)
                continue
            was_paused = self.paused
            try:
                result = handler(command)
            except CommandError as e:
                logger.warning(f"run control: command `{command_name}` was not executed: {e}")
                self._finish_command(name, command, "error", step=step, error=str(e))
                continue
            except BaseException as e:
                self._finish_command(name, command, "error", step=step, error=f"{type(e).__name__}: {e}")
                raise
            self._finish_command(name, command, "ok", step=step, result=result or {})
            if self._stop_requested:
                break  # the rest is expired at the end of the training
            if self.paused != was_paused:
                break  # paused: the rest waits. resumed: the rest is executed at the next step boundary
        self._write_status(force=False)

    # endregion


# region sample commands (musubi: the sample prompts are encoded before the DiT is loaded)


def _apply_overrides(prompt: dict, overrides: Optional[dict]) -> None:
    if not overrides:
        return
    if not isinstance(overrides, dict):
        raise ValueError("overrides must be a dict")
    for key, value in overrides.items():
        if value is None:
            continue
        key = OVERRIDE_KEY_ALIASES.get(key, key)
        if key in ("prompt", "enum"):
            raise ValueError(f"`{key}` cannot be overridden")
        if key == "negative_prompt":
            if prompt.get("negative_prompt", None) != value:
                raise ValueError(
                    "the negative prompt cannot be changed: the sample prompts were encoded before the training started"
                    " (the text encoder is not in the training). Put the negative prompt into the prompt file (--n)"
                )
            continue
        prompt[key] = value


def build_forced_sample_parameters(
    sample_parameters,
    prompts: Optional[list] = None,
    indices: Optional[list] = None,
    overrides: Optional[dict] = None,
) -> list[dict]:
    """The sample parameters for a `sample` command, built from the encoded sample prompts of the training.

    Args:
        sample_parameters: the list the trainer's ``process_sample_prompts`` returned (one dict per prompt of the
            prompt file, with its encoded text).
        prompts: prompt lines in the syntax of the prompt file. Only prompts (and negative prompts) of the prompt file
            can be used, because they were encoded before the training started; the line's other options (size, seed,
            steps ...) apply.
        indices: positions of the prompts in the prompt file, from 0.
        overrides: values set on every prompt of the command (`seed`, `sample_steps` / `steps`, `width`, `height`,
            `frame_count`, `guidance_scale`, `cfg_scale` / `scale`, `discrete_flow_shift`).

    Without prompts and indices, the prompts of the scheduled sampling are used (all prompts except the reserved ones,
    `--s 0`). A reserved prompt chosen by index is sampled with the trainer's default steps unless overridden.
    Raises ValueError if the request is not valid.
    """
    from musubi_tuner.training.sampling_prompts import is_reserved_prompt, line_to_prompt_dict

    if not isinstance(sample_parameters, (list, tuple)) or len(sample_parameters) == 0:
        raise ValueError("the training has no sample prompts (--sample_prompts): nothing can be sampled")
    result: list[dict] = []

    if indices or not prompts:
        if indices:
            if not isinstance(indices, (list, tuple)):
                raise ValueError("indices must be a list")
            for index in indices:
                if not isinstance(index, int) or isinstance(index, bool) or not (0 <= index < len(sample_parameters)):
                    raise ValueError(f"index {index} is out of range. the prompt file has {len(sample_parameters)} prompts")
                result.append(copy.copy(sample_parameters[index]))
        else:
            result.extend(copy.copy(p) for p in sample_parameters if not is_reserved_prompt(p))
            if len(result) == 0:
                raise ValueError("the prompt file has no prompts for the scheduled sampling. select the prompts by index")

    for prompt in prompts or []:
        if isinstance(prompt, str):
            prompt_dict = line_to_prompt_dict(prompt)
        elif isinstance(prompt, dict):
            prompt_dict = dict(prompt)
        else:
            raise ValueError(f"a prompt must be a string or a dict: {prompt!r}")
        text = prompt_dict.get("prompt", "")
        negative = prompt_dict.get("negative_prompt", None)
        match = None
        for candidate in sample_parameters:
            if candidate.get("prompt", "") == text and ("negative_prompt" not in prompt_dict or candidate.get("negative_prompt") == negative):
                match = candidate
                break
        if match is None:
            raise ValueError(
                f"the prompt `{text}`"
                + (f" with the negative prompt `{negative}`" if "negative_prompt" in prompt_dict else "")
                + " is not in the prompt file (--sample_prompts). Only the prompts of the prompt file can be used, because"
                " they were encoded before the training started (the text encoder is not in the training)"
            )
        forced = copy.copy(match)
        for key, value in prompt_dict.items():
            if key not in ("prompt", "negative_prompt", "enum"):
                forced[key] = value
        result.append(forced)

    for i, prompt in enumerate(result):
        _apply_overrides(prompt, overrides)
        if is_reserved_prompt(prompt):
            del prompt["sample_steps"]  # 0 steps cannot be sampled: the trainer's default
        prompt["enum"] = FORCED_PROMPT_ENUM_OFFSET + i
    return result


# endregion


# region pause


def _wait_for_offloaders(module: torch.nn.Module) -> None:
    """Wait for the block-swap transfers still running in the background (classic ModelOffloader)."""
    for sub in module.modules():
        for value in list(vars(sub).values()):
            futures = getattr(value, "futures", None)
            wait = getattr(value, "_wait_blocks_move", None)
            if isinstance(futures, dict) and callable(wait):
                for block_idx in list(futures):
                    wait(block_idx)


def _stream_offloaders(module: torch.nn.Module) -> list:
    """The H2D-only block-swap offloaders (``LoRAStreamOffloader``) a model holds."""
    found, seen = [], set()
    for sub in module.modules():
        for value in list(vars(sub).values()):
            if id(value) in seen or not all(hasattr(value, name) for name in ("ring_param", "in_slot", "cpu_master", "copier", "_bind")):
                continue
            seen.add(id(value))
            found.append(value)
    return found


def _park_stream_offloaders(module: torch.nn.Module) -> int:
    """H2D-only block swap: finish the transfers, point every streamed block back to its (pinned) CPU master and mark the
    ring empty, so that the offload below moves only the resident tensors and the next forward reloads the ring by
    itself (``wait_for_block`` self-heals a block that is not in its slot). The ring buffers (``ring_size`` blocks) stay
    on the device."""
    count = 0
    for offloader in _stream_offloaders(module):
        offloader.copier.sync()
        for block_idx in list(offloader.in_slot):
            if block_idx is not None:
                offloader._bind(block_idx, offloader.cpu_master[block_idx])
        offloader.in_slot = [None] * len(offloader.in_slot)
        offloader.free_event = [None] * len(offloader.in_slot)
        offloader.copier.reset()
        count += 1
    return count


def verify_pause_supported(args: argparse.Namespace, accelerator=None) -> None:
    """Raises ValueError with the reason if the training cannot be paused in this configuration."""
    if accelerator is not None and getattr(accelerator, "num_processes", 1) > 1:
        raise ValueError("pause is not supported in multi-process training")
    if getattr(args, "deepspeed", False):
        raise ValueError("pause is not supported with DeepSpeed")
    if (getattr(args, "blocks_to_swap", 0) or 0) > 0 and getattr(args, "block_swap_trainable_ring", False):
        raise ValueError("pause is not supported with --block_swap_trainable_ring yet")
    compile_mode = str(getattr(args, "compile_mode", "") or "")
    if getattr(args, "compile", False) and compile_mode in ("reduce-overhead", "max-autotune"):
        # CUDA graphs keep the addresses of the weights they captured
        raise ValueError(f"pause is not supported with CUDA graphs (--compile_mode {compile_mode})")


def offload_modules_for_pause(modules: list, device: torch.device) -> list:
    """Move every parameter and buffer of ``modules`` that is on an accelerator device to the CPU, keeping the tensor
    objects (``.data`` is replaced), and return what `restore_modules_after_pause` needs to put each back.

    Each tensor goes back to the device it was on, so any placement survives: the blocks a block swap keeps on the CPU
    stay there, resident blocks and wrappers return to the GPU. The trained network and the optimizer state stay on the
    device (small in LoRA training)."""
    restore = []
    seen = set()
    for module in modules:
        if module is None:
            continue
        _wait_for_offloaders(module)
        _park_stream_offloaders(module)
        for tensor in list(module.parameters()) + list(module.buffers()):
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            if tensor.device.type not in ("cuda", "xpu", "mps"):
                continue
            original = tensor.device
            if isinstance(tensor, torch.nn.Parameter) and tensor.grad is not None:
                tensor.grad = None  # gradients are cleared after each optimizer step; a leftover one is dropped
            tensor.data = tensor.data.to("cpu")
            restore.append((tensor, original))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return restore


def restore_modules_after_pause(restore: list) -> None:
    for tensor, device in restore:
        tensor.data = tensor.data.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# endregion
