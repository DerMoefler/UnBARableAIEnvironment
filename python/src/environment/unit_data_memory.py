from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set

import logging
import bar_ai

logger = logging.getLogger(__name__)

@dataclass
class UnitMemoryEntry:
    unit: bar_ai.UnitData
    visible: bool
    last_seen_step: int
    confirmed_dead: bool = False
    # True if the death was inferred (unit vanished next to own units) rather
    # than observed as is_dead=True.
    inferred_dead: bool = False


class UnitMemory:
    """
    Remembers copies of UnitData objects across LOS changes.

    If an enemy disappears from the current observation, its latest UnitData
    remains stored. Disappearance is interpreted as LOS loss, not death.

    Optional death inference (``infer_deaths``): the engine never reports an
    enemy that dies as ``is_dead=True``; it simply stops listing it. An enemy
    that was visible in the previous observation, is missing now, and was last
    seen within ``inference_radius`` (game units) of one of our living units
    cannot have left line of sight in a single turn, so it is marked dead.
    """
    def __init__(
        self,
        training_team_id: int,
        enemy_team_ids: Iterable[int],
        infer_deaths: bool = False,
        inference_radius: float = 250.0,
    ) -> None:
        self.training_team_id = int(
            training_team_id
        )

        self.enemy_team_ids = {
            int(team_id)
            for team_id in enemy_team_ids
        }

        if (
            self.training_team_id
            in self.enemy_team_ids
        ):
            raise ValueError(
                "training_team_id must not be "
                "contained in enemy_team_ids."
            )

        if not self.enemy_team_ids:
            raise ValueError(
                "At least one enemy team ID "
                "must be configured."
            )

        self._enemies: Dict[
            int,
            UnitMemoryEntry,
        ] = {}

        self._current_step = 0

        self.infer_deaths = bool(infer_deaths)
        self.inference_radius = float(inference_radius)
        self.inferred_death_count = 0

    def reset(
        self,
        visible_units: Iterable[bar_ai.UnitData],
        step: int = 0,
    ) -> None:
        """Reset memory at the start of an episode."""
        self._enemies.clear()
        self._current_step = int(step)
        self.inferred_death_count = 0
        self.update(visible_units, step)

    def update(
        self,
        visible_units: Iterable[bar_ai.UnitData],
        step: Optional[int] = None,
    ) -> None:
        """
        Update memory from the current LOS observation.

        Remembered enemies missing from the current observation are marked as
        invisible. Their last UnitData remains unchanged.
        """
        visible_units = list(visible_units)

        if step is None:
            self._current_step += 1
        else:
            self._current_step = int(step)

        previously_visible: Set[int] = {
            unit_id
            for unit_id, entry in self._enemies.items()
            if entry.visible
        }

        visible_enemy_ids: Set[int] = set()

        for unit in visible_units:
            unit_team_id = int(
                unit.team_id
            )

            if unit_team_id not in self.enemy_team_ids:
                continue

            unit_id = int(unit.unit_id)
            visible_enemy_ids.add(unit_id)

            previous = self._enemies.get(unit_id)

            confirmed_dead = bool(unit.is_dead)

            if previous is not None:
                confirmed_dead = (
                    confirmed_dead or previous.confirmed_dead
                )

            self._enemies[unit_id] = UnitMemoryEntry(
                unit=bar_ai.UnitData(unit),
                visible=True,
                last_seen_step=self._current_step,
                confirmed_dead=confirmed_dead,
            )

        # Nicht mehr sichtbare Units bleiben unverändert gespeichert.
        for unit_id, entry in self._enemies.items():
            if unit_id not in visible_enemy_ids:
                entry.visible = False

        if self.infer_deaths:
            self._infer_deaths(
                visible_units,
                previously_visible - visible_enemy_ids,
            )

        logger.debug(
            "UnitMemory step=%d: visible=%d, hidden=%d, remembered=%d",
            self._current_step,
            self.visible_enemy_count,
            self.hidden_enemy_count,
            self.remembered_enemy_count,
        )

    def _infer_deaths(
        self,
        current_units: List[bar_ai.UnitData],
        vanished_ids: Set[int],
    ) -> None:
        """Mark enemies that vanished right next to our units as dead."""
        if not vanished_ids or self.inference_radius <= 0.0:
            return

        observers = [
            (float(unit.pos_x), float(unit.pos_z))
            for unit in current_units
            if int(unit.team_id) == self.training_team_id
            and not bool(unit.is_dead)
            and float(unit.health) > 0.0
        ]

        if not observers:
            return

        radius_sq = self.inference_radius * self.inference_radius

        for unit_id in vanished_ids:
            entry = self._enemies[unit_id]

            if entry.confirmed_dead:
                continue

            ex = float(entry.unit.pos_x)
            ez = float(entry.unit.pos_z)

            for ox, oz in observers:
                if (ex - ox) ** 2 + (ez - oz) ** 2 <= radius_sq:
                    entry.confirmed_dead = True
                    entry.inferred_dead = True
                    self.inferred_death_count += 1
                    break

    @property
    def dead_count(self) -> int:
        """Remembered enemies known or inferred to be dead."""
        return sum(
            1
            for entry in self._enemies.values()
            if entry.confirmed_dead
            or bool(entry.unit.is_dead)
            or float(entry.unit.health) <= 0.0
        )

    def get_visible_entries(self) -> List[UnitMemoryEntry]:
        return [
            entry
            for entry in self._enemies.values()
            if entry.visible and not entry.confirmed_dead
        ]

    def get_hidden_entries(self) -> List[UnitMemoryEntry]:
        return [
            entry
            for entry in self._enemies.values()
            if not entry.visible and not entry.confirmed_dead
        ]

    def get_alive_units(self) -> List[bar_ai.UnitData]:
        """
        Return remembered enemies that have not been confirmed dead.

        This includes enemies outside LOS using their last known UnitData.
        """
        return [
            entry.unit
            for entry in self._enemies.values()
            if not entry.confirmed_dead
            and not bool(entry.unit.is_dead)
            and float(entry.unit.health) > 0.0
        ]

    @property
    def remembered_enemy_count(self) -> int:
        return len(self._enemies)

    @property
    def visible_enemy_count(self) -> int:
        return len(self.get_visible_entries())

    @property
    def hidden_enemy_count(self) -> int:
        return len(self.get_hidden_entries())
