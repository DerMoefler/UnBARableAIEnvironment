"""
Train an experiment headless and watch its newest replays live.

Starts the normal training (``python -m src.train.training <run_name>``) and,
for each training environment, one graphical engine in a window. Every viewer
plays the newest finished replay of its training engine. When that replay is
over, the in-game widget "UnBARable Replay Cycler" loads the next newest one
with Spring.Reload, so the window stays open the whole time.

Usage, from the ``python`` directory:

    uv run python scripts/train_with_replays.py 2v1Test

For two engines with two replay windows, set in the experiment's config.json:

    "training": { "number_of_environments": 2, "number_of_engines": 2, ... }

Ctrl+C stops the training and the viewers.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PYTHON_DIRECTORY = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_DIRECTORY.parent
ENGINE_ROOT = REPO_ROOT / "RecoilEngine"
SPRING_EXECUTABLE = ENGINE_ROOT / "build-amd64-linux" / "install" / "spring"
EXPERIMENTS_DIRECTORY = PYTHON_DIRECTORY / "experiments"

ISOLATION_DIRECTORY = Path("~/bar-data").expanduser()
INSTANCES_DIRECTORY = ISOLATION_DIRECTORY / "instances"

WIDGET_NAME = "gui_unbarable_replay_cycler.lua"
WIDGET_SOURCE = REPO_ROOT / "doc" / "bar-data_Gadgets_and_Widgets" / WIDGET_NAME
WIDGET_DESTINATION = (
    ISOLATION_DIRECTORY / "games" / "BAR.sdd" / "luaui" / "Widgets" / WIDGET_NAME
)

# Must match VIEWER_MARKER / NEXT_SCRIPT in the widget.
VIEWER_FOLDER = "unbarable_replay_viewer"
VIEWER_MARKER = "viewer.txt"
NEXT_SCRIPT = "next_script.txt"

# A replay file is finished once it has data and has not changed for this long.
# The engine writes a replay only when its game is over: until then it is empty.
REPLAY_SETTLE_SECONDS = 2.0

logger = logging.getLogger("train_with_replays")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an experiment headless and play the newest replay of "
            "every training engine in its own window."
        )
    )
    parser.add_argument(
        "run_name",
        help="Experiment folder below python/experiments, e.g. '2v1Test'.",
    )
    parser.add_argument(
        "--viewers",
        type=int,
        default=None,
        help=(
            "Number of replay windows (default: one per training "
            "environment, i.e. training.number_of_environments)."
        ),
    )
    parser.add_argument(
        "--width",
        type=int,
        default=960,
        help="Width of one replay window in pixels (default 960).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=540,
        help="Height of one replay window in pixels (default 540).",
    )
    parser.add_argument(
        "--no-training",
        action="store_true",
        help=(
            "Only show replays, for a training that is already running "
            "with the same config."
        ),
    )
    return parser.parse_args()


def load_environment_ids(run_name: str) -> list[int]:
    """The ids of the training environments, which name their engine folders."""
    config_path = EXPERIMENTS_DIRECTORY / run_name / "config.json"

    if not config_path.is_file():
        raise FileNotFoundError(f"Experiment configuration not found: {config_path}")

    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    training = config.get("training", {})
    base_id = int(training["environment_id"])
    count = int(training["number_of_environments"])

    return [base_id + index for index in range(count)]


def install_widget() -> None:
    """Copy the replay cycler widget into the game, where it may reload the engine."""
    if not WIDGET_SOURCE.is_file():
        raise FileNotFoundError(f"Widget not found: {WIDGET_SOURCE}")

    if WIDGET_DESTINATION.is_file() and filecmp.cmp(
        WIDGET_SOURCE, WIDGET_DESTINATION, shallow=False
    ):
        return

    if not WIDGET_DESTINATION.parent.is_dir():
        raise FileNotFoundError(
            f"BAR widget folder not found: {WIDGET_DESTINATION.parent}"
        )

    shutil.copyfile(WIDGET_SOURCE, WIDGET_DESTINATION)
    logger.info("Installed the replay widget: %s", WIDGET_DESTINATION)


def replay_script(demo_file: Path) -> str:
    """A startscript that plays ``demo_file``."""
    return (
        "[GAME]\n"
        "{\n"
        f"\tDemoFile={demo_file};\n"
        "\tHostIP=127.0.0.1;\n"
        "\tHostPort=0;\n"
        "\tIsHost=1;\n"
        "\tMyPlayerName=UnBARableViewer;\n"
        "}\n"
    )


def write_atomically(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


@dataclass
class ReplayViewer:
    """One window that plays the replays of one training engine."""

    index: int
    environment_id: int
    width: int
    height: int
    not_before: float

    process: subprocess.Popen | None = None
    last_offered: Path | None = None
    _sizes: dict[Path, tuple[int, float]] = field(default_factory=dict)

    @property
    def demos_directory(self) -> Path:
        return INSTANCES_DIRECTORY / f"engine-{self.environment_id:03d}" / "demos"

    @property
    def write_directory(self) -> Path:
        return INSTANCES_DIRECTORY / f"viewer-{self.environment_id:03d}"

    @property
    def viewer_directory(self) -> Path:
        return self.write_directory / VIEWER_FOLDER

    def newest_finished_replay(self) -> Path | None:
        """The newest replay of this run that the engine has finished writing."""
        if not self.demos_directory.is_dir():
            return None

        now = time.time()
        candidates: list[tuple[float, Path]] = []

        for path in self.demos_directory.glob("*.sdfz"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue

            if stat.st_mtime < self.not_before or stat.st_size == 0:
                continue

            # Still being written if its size changed recently.
            previous = self._sizes.get(path)
            if previous is None or previous[0] != stat.st_size:
                self._sizes[path] = (stat.st_size, now)
                continue
            if now - previous[1] < REPLAY_SETTLE_SECONDS:
                continue

            candidates.append((stat.st_mtime, path))

        if not candidates:
            return None

        return max(candidates)[1]

    def prepare(self) -> None:
        self.viewer_directory.mkdir(parents=True, exist_ok=True)
        (self.viewer_directory / VIEWER_MARKER).write_text(
            f"Replay viewer of engine-{self.environment_id:03d}\n",
            encoding="utf-8",
        )
        # Do not play a replay left from an earlier run.
        (self.viewer_directory / NEXT_SCRIPT).unlink(missing_ok=True)

        # Own config per window: windowed, side by side.
        (self.write_directory / "springsettings.cfg").write_text(
            "Fullscreen = 0\n"
            f"XResolutionWindowed = {self.width}\n"
            f"YResolutionWindowed = {self.height}\n"
            f"WindowPosX = {self.index * self.width}\n"
            "WindowPosY = 0\n"
            "WindowBorderless = 0\n",
            encoding="utf-8",
        )

    def start(self, demo_file: Path) -> None:
        startscript = self.viewer_directory / "first_script.txt"
        write_atomically(startscript, replay_script(demo_file))

        log_file = (self.write_directory / "viewer_stdout.log").open("w")
        self.process = subprocess.Popen(
            [
                str(SPRING_EXECUTABLE),
                "--window",
                "--isolation-dir", str(ISOLATION_DIRECTORY),
                "--write-dir", str(self.write_directory),
                "--config", str(self.write_directory / "springsettings.cfg"),
                str(startscript),
            ],
            cwd=str(ENGINE_ROOT),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            # Ctrl+C goes to the training only; the viewers are stopped below.
            start_new_session=True,
        )
        log_file.close()
        self.last_offered = demo_file
        logger.info(
            "Viewer %d started with replay of engine-%03d: %s",
            self.index, self.environment_id, demo_file.name,
        )

    def offer(self, demo_file: Path) -> None:
        """Make ``demo_file`` the replay the widget loads next."""
        write_atomically(self.viewer_directory / NEXT_SCRIPT, replay_script(demo_file))
        self.last_offered = demo_file
        logger.info(
            "Viewer %d: next replay %s", self.index, demo_file.name,
        )

    def poll(self) -> None:
        replay = self.newest_finished_replay()

        if replay is None or replay == self.last_offered:
            return

        if self.process is None:
            self.start(replay)
        elif self.is_running():
            self.offer(replay)

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self) -> None:
        if not self.is_running():
            return
        assert self.process is not None
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(timeout=5)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [replays] %(message)s",
        datefmt="%H:%M:%S",
    )
    arguments = parse_arguments()

    if not SPRING_EXECUTABLE.is_file():
        raise FileNotFoundError(f"Graphical engine not found: {SPRING_EXECUTABLE}")

    environment_ids = load_environment_ids(arguments.run_name)
    viewer_count = (
        len(environment_ids)
        if arguments.viewers is None
        else min(arguments.viewers, len(environment_ids))
    )
    if viewer_count < 1:
        raise ValueError("At least one viewer is needed.")

    install_widget()

    started_at = time.time()
    viewers = [
        ReplayViewer(
            index=index,
            environment_id=environment_ids[index],
            width=arguments.width,
            height=arguments.height,
            not_before=started_at,
        )
        for index in range(viewer_count)
    ]
    for viewer in viewers:
        viewer.prepare()

    training: subprocess.Popen | None = None
    if not arguments.no_training:
        training = subprocess.Popen(
            [sys.executable, "-m", "src.train.training", arguments.run_name],
            cwd=str(PYTHON_DIRECTORY),
        )
        logger.info("Training started (pid %d)", training.pid)

    logger.info(
        "Waiting for the first replays of %s",
        ", ".join(f"engine-{viewer.environment_id:03d}" for viewer in viewers),
    )

    training_reported = False
    try:
        while True:
            for viewer in viewers:
                viewer.poll()

            if training is not None and training.poll() is not None and not training_reported:
                training_reported = True
                logger.info(
                    "Training finished with exit code %d. The windows stay "
                    "open; close them or press Ctrl+C to quit.",
                    training.returncode,
                )

            started = [viewer for viewer in viewers if viewer.process is not None]
            if training_reported and not any(viewer.is_running() for viewer in started):
                logger.info("No replay window open any more.")
                break
            if training is None and started and not any(
                viewer.is_running() for viewer in started
            ):
                logger.info("All replay windows closed.")
                break

            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("Stopping.")
    finally:
        for viewer in viewers:
            viewer.stop()
        if training is not None and training.poll() is None:
            # Ctrl+C reached the training as well; give it time to save.
            try:
                training.wait(timeout=60)
            except subprocess.TimeoutExpired:
                training.terminate()
                training.wait()

    return 0 if training is None or training.returncode in (0, None) else training.returncode


if __name__ == "__main__":
    sys.exit(main())
