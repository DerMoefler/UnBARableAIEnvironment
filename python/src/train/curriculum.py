"""
Curriculum learning for BAR training experiments.

The curriculum only changes the *roster counts* of a match (for example
15 armstump vs 5 armpw instead of 15 vs 200). Network input sizes are always
derived from the final ("target") roster in ``engine.units``, so:

- every stage shares the same observation / action / shared-observation
  dimensions,
- checkpoints stay compatible across stages (and with checkpoints trained
  before the curriculum existed),
- units that are missing in an easy stage simply appear as empty slots
  (inactive agents / zeroed enemy slots).

Stages are listed in ``config["curriculum"]["stages"]``. The target roster
from ``config["engine"]["units"]`` is appended automatically as the last
stage.

Example
-------
>>> config = {
...     "engine": {"units": {"own": {"armstump": 15}, "enemy": {"armpw": 200}}},
...     "curriculum": {
...         "enabled": True,
...         "window_games": 4,
...         "promote_win_rate": 0.75,
...         "stages": [{"enemy": {"armpw": 5}}, {"enemy": {"armpw": 20}}],
...     },
... }
>>> manager = CurriculumManager.from_config(config)
>>> [stage.name for stage in manager.stages]
['15v5', '15v20', '15v200']
"""

from __future__ import annotations

import copy
import json
import logging
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STATE_VERSION = 1


@dataclass(frozen=True)
class CurriculumStage:
    """One difficulty level: how many units of each type spawn per side."""

    name: str
    own: dict[str, int]
    enemy: dict[str, int]

    @property
    def own_count(self) -> int:
        return sum(self.own.values())

    @property
    def enemy_count(self) -> int:
        return sum(self.enemy.values())


def _validated_roster(
    roster: Any,
    target: Mapping[str, int],
    *,
    label: str,
) -> dict[str, int]:
    if not isinstance(roster, Mapping) or not roster:
        raise ValueError(
            f"{label} must be a non-empty object mapping "
            "unit names to counts."
        )

    if set(roster) != set(target):
        raise ValueError(
            f"{label} must use exactly the unit types of the target "
            f"roster {sorted(target)}, got {sorted(roster)}. The "
            "observation encoding depends on the unit types, so only "
            "the counts may change between stages."
        )

    result: dict[str, int] = {}

    for unit_name, count in roster.items():
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):
            raise ValueError(
                f"{label}[{unit_name!r}] must be an integer >= 1, "
                f"got {count!r}."
            )

        if count > int(target[unit_name]):
            raise ValueError(
                f"{label}[{unit_name!r}]={count} exceeds the target "
                f"count {target[unit_name]}. Network input sizes are "
                "derived from the target roster, so a stage can never "
                "be larger than it."
            )

        result[str(unit_name)] = count

    return result


class CurriculumManager:
    """
    Tracks win rate per stage and decides when to move to the next one.

    A stage is completed when the win rate over the last ``window_games``
    games *of that stage* reaches ``promote_win_rate``. The window is
    cleared on promotion, so games from an easier stage never count towards
    the next one. The final (target) stage never advances.
    """

    def __init__(
        self,
        stages: list[CurriculumStage],
        *,
        window_games: int = 50,
        promote_win_rate: float = 0.7,
        max_games_per_stage: int | None = None,
        cap_min_win_rate: float | None = None,
        start_stage: int | str = 0,
    ) -> None:
        if len(stages) < 1:
            raise ValueError("A curriculum needs at least one stage.")

        names = [stage.name for stage in stages]
        if len(names) != len(set(names)):
            raise ValueError(
                f"Curriculum stage names must be unique, got {names}. "
                "The target roster is appended automatically; remove "
                "an explicit stage that equals it."
            )

        if (
            isinstance(window_games, bool)
            or not isinstance(window_games, int)
            or window_games < 1
        ):
            raise ValueError(
                f"window_games must be an integer >= 1, got {window_games!r}."
            )

        if not 0.0 < float(promote_win_rate) <= 1.0:
            raise ValueError(
                "promote_win_rate must be in (0, 1], "
                f"got {promote_win_rate!r}."
            )

        if max_games_per_stage is not None and (
            isinstance(max_games_per_stage, bool)
            or not isinstance(max_games_per_stage, int)
            or max_games_per_stage < window_games
        ):
            raise ValueError(
                "max_games_per_stage must be null or an integer >= "
                f"window_games ({window_games}), got {max_games_per_stage!r}."
            )

        self.stages: tuple[CurriculumStage, ...] = tuple(stages)
        self.window_games = int(window_games)
        self.promote_win_rate = float(promote_win_rate)
        self.max_games_per_stage = max_games_per_stage

        # When max_games_per_stage is reached, the stage is only left if the
        # current window win rate is at least this value (None = promote
        # regardless, the old behaviour). It stops a failing policy from being
        # pushed into ever harder stages.
        if cap_min_win_rate is not None and not 0.0 <= float(cap_min_win_rate) <= 1.0:
            raise ValueError(
                f"cap_min_win_rate must be null or in [0, 1], got {cap_min_win_rate!r}."
            )
        self.cap_min_win_rate = (
            None if cap_min_win_rate is None else float(cap_min_win_rate)
        )
        self._cap_hold_logged = False

        self.stage_index = self._resolve_stage(start_stage)
        self.games_in_stage = 0
        self.total_games = 0
        self._window: deque[int] = deque(maxlen=self.window_games)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
    ) -> CurriculumManager | None:
        """Build a manager from the experiment config, or None if disabled."""
        curriculum_config = config.get("curriculum")

        if curriculum_config is None:
            return None

        if not isinstance(curriculum_config, Mapping):
            raise ValueError("'curriculum' must be a JSON object.")

        if not curriculum_config.get("enabled", False):
            return None

        engine_units = (config.get("engine") or {}).get("units")

        if (
            not isinstance(engine_units, Mapping)
            or "own" not in engine_units
            or "enemy" not in engine_units
        ):
            raise ValueError(
                "The curriculum needs engine.units.own and "
                "engine.units.enemy as the target roster."
            )

        target_own = {
            str(name): int(count)
            for name, count in engine_units["own"].items()
        }
        target_enemy = {
            str(name): int(count)
            for name, count in engine_units["enemy"].items()
        }

        raw_stages = curriculum_config.get("stages", [])

        if not isinstance(raw_stages, list):
            raise ValueError("'curriculum.stages' must be a list.")

        stages: list[CurriculumStage] = []

        for index, raw_stage in enumerate(raw_stages):
            if not isinstance(raw_stage, Mapping):
                raise ValueError(
                    f"curriculum.stages[{index}] must be a JSON object."
                )

            own = _validated_roster(
                raw_stage.get("own", target_own),
                target_own,
                label=f"curriculum.stages[{index}].own",
            )
            enemy = _validated_roster(
                raw_stage.get("enemy", target_enemy),
                target_enemy,
                label=f"curriculum.stages[{index}].enemy",
            )

            stages.append(
                CurriculumStage(
                    name=str(
                        raw_stage.get(
                            "name",
                            f"{sum(own.values())}v{sum(enemy.values())}",
                        )
                    ),
                    own=own,
                    enemy=enemy,
                )
            )

        stages.append(
            CurriculumStage(
                name=(
                    f"{sum(target_own.values())}"
                    f"v{sum(target_enemy.values())}"
                ),
                own=target_own,
                enemy=target_enemy,
            )
        )

        return cls(
            stages,
            window_games=curriculum_config.get("window_games", 50),
            promote_win_rate=curriculum_config.get("promote_win_rate", 0.7),
            max_games_per_stage=curriculum_config.get("max_games_per_stage"),
            cap_min_win_rate=curriculum_config.get("cap_min_win_rate"),
            start_stage=curriculum_config.get("start_stage", 0),
        )

    def _resolve_stage(self, start_stage: int | str) -> int:
        if isinstance(start_stage, str):
            names = [stage.name for stage in self.stages]
            if start_stage not in names:
                raise ValueError(
                    f"start_stage {start_stage!r} is not one of {names}."
                )
            return names.index(start_stage)

        if (
            isinstance(start_stage, bool)
            or not isinstance(start_stage, int)
            or not 0 <= start_stage < len(self.stages)
        ):
            raise ValueError(
                f"start_stage must be a stage name or an index in "
                f"[0, {len(self.stages) - 1}], got {start_stage!r}."
            )

        return start_stage

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.stage_index]

    @property
    def target_stage(self) -> CurriculumStage:
        return self.stages[-1]

    @property
    def is_final_stage(self) -> bool:
        return self.stage_index == len(self.stages) - 1

    @property
    def window_win_rate(self) -> float | None:
        if not self._window:
            return None
        return sum(self._window) / len(self._window)

    def describe(self) -> str:
        win_rate = self.window_win_rate
        win_rate_text = "n/a" if win_rate is None else f"{win_rate:.3f}"

        return (
            f"stage {self.stage_index + 1}/{len(self.stages)} "
            f"'{self.current_stage.name}' "
            f"games_in_stage={self.games_in_stage} "
            f"window_win_rate={win_rate_text} "
            f"(need {self.promote_win_rate:.2f} over "
            f"{self.window_games} games)"
        )

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------

    def record_game(self, won: bool) -> bool:
        """
        Record one finished game of the current stage.

        Returns True if this game moved the curriculum to the next stage.
        The caller must then rebuild the environments for
        ``current_stage``.
        """
        self._window.append(1 if won else 0)
        self.games_in_stage += 1
        self.total_games += 1

        if self.is_final_stage:
            return False

        win_rate = self.window_win_rate
        window_full = len(self._window) == self.window_games

        if (
            window_full
            and win_rate is not None
            and win_rate >= self.promote_win_rate
        ):
            logger.info(
                "Curriculum: win rate %.3f >= %.2f over %d games on "
                "stage '%s'; promoting.",
                win_rate,
                self.promote_win_rate,
                self.window_games,
                self.current_stage.name,
            )
        elif (
            self.max_games_per_stage is not None
            and self.games_in_stage >= self.max_games_per_stage
            and self.cap_min_win_rate is not None
            and (win_rate is None or win_rate < self.cap_min_win_rate)
        ):
            if not self._cap_hold_logged:
                logger.warning(
                    "Curriculum: stage '%s' hit max_games_per_stage=%d but the "
                    "window win rate %s is below cap_min_win_rate=%.2f; "
                    "staying on this stage until it is reached.",
                    self.current_stage.name,
                    self.max_games_per_stage,
                    "n/a" if win_rate is None else f"{win_rate:.3f}",
                    self.cap_min_win_rate,
                )
                self._cap_hold_logged = True
            return False
        elif (
            self.max_games_per_stage is not None
            and self.games_in_stage >= self.max_games_per_stage
        ):
            logger.warning(
                "Curriculum: stage '%s' hit max_games_per_stage=%d with "
                "window win rate %s; promoting anyway.",
                self.current_stage.name,
                self.max_games_per_stage,
                "n/a" if win_rate is None else f"{win_rate:.3f}",
            )
        else:
            return False

        self.stage_index += 1
        self.games_in_stage = 0
        self._cap_hold_logged = False
        self._window.clear()
        return True

    # ------------------------------------------------------------------
    # Persistence (so continue_training resumes at the right stage)
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "stage_index": self.stage_index,
            "stage_name": self.current_stage.name,
            "games_in_stage": self.games_in_stage,
            "total_games": self.total_games,
            "window": list(self._window),
        }

    def save_state(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")

        with temporary_path.open("w", encoding="utf-8") as state_file:
            json.dump(self.state_dict(), state_file, indent=2)

        temporary_path.replace(path)

    def load_state(self, path: Path) -> bool:
        """Restore progress from ``path``. Returns False if nothing was used."""
        path = Path(path)

        if not path.is_file():
            logger.info(
                "No curriculum state at %s; starting at stage '%s'.",
                path,
                self.current_stage.name,
            )
            return False

        try:
            with path.open("r", encoding="utf-8") as state_file:
                state = json.load(state_file)

            saved_name = str(state["stage_name"])
            saved_index = int(state["stage_index"])
            window = [int(value) for value in state.get("window", [])]
            games_in_stage = int(state.get("games_in_stage", 0))
            total_games = int(state.get("total_games", 0))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning(
                "Could not read curriculum state %s (%s); ignoring it.",
                path,
                exc,
            )
            return False

        names = [stage.name for stage in self.stages]

        if 0 <= saved_index < len(names) and names[saved_index] == saved_name:
            index = saved_index
        elif saved_name in names:
            index = names.index(saved_name)
        else:
            logger.warning(
                "Saved curriculum stage %r is not in the configured "
                "stages %s; ignoring the saved state.",
                saved_name,
                names,
            )
            return False

        self.stage_index = index
        self.games_in_stage = games_in_stage
        self.total_games = total_games
        self._window = deque(window, maxlen=self.window_games)

        logger.info("Restored curriculum state: %s", self.describe())
        return True


def write_stage_config(
    base_config: Mapping[str, Any],
    stage: CurriculumStage,
    path: Path,
) -> Path:
    """
    Write a copy of ``base_config`` whose ``engine.units`` match ``stage``.

    The file is meant to be passed to ``EnvironmentPool`` instead of the
    original config. Keep it in the experiment directory: environment logs
    are written next to the config file.
    """
    stage_config = copy.deepcopy(dict(base_config))

    engine_config = stage_config.setdefault("engine", {})
    units_config = engine_config.setdefault("units", {})
    units_config["own"] = dict(stage.own)
    units_config["enemy"] = dict(stage.enemy)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as config_file:
        json.dump(stage_config, config_file, indent=4)

    temporary_path.replace(path)
    return path
