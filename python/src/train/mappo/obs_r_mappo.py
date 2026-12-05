from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

NO_COMMAND_TARGET_UNIT_ID = (1 << 32) - 1
# Zero-based Actor-Index.
# Entspricht C++ ActionId::Attack = 6.
SET_TARGET_ACTION_INDEX = 5


@dataclass(frozen=True)
class PreparedStep:
    """
    Complete fixed-size input for one R-MAPPO environment step.

    All arrays use the same stable controlled-unit slot assignment.
    """

    obs: np.ndarray
    share_obs: np.ndarray
    available_actions: np.ndarray

    own_unit_ids: np.ndarray
    target_ids: np.ndarray
    target_features: np.ndarray
    target_mask: np.ndarray
    target_selectable_mask: np.ndarray

    active_mask: np.ndarray


class RMAPPOObservationAdapter:
    """
    Converts raw BAR UnitData observations into fixed-size R-MAPPO data.

    Controlled units receive stable slots at episode reset. If a unit
    dies and disappears from shared memory, its original slot remains
    reserved and receives:

    - a zero observation,
    - own_unit_id = -1,
    - active_mask = 0,
    - no valid target,
    - one valid dummy action at action index 0.

    The stable slot assignment is recreated on every episode reset.
    """

    SELF_FEATURE_NAMES = (
        "max_health",
        "health_fraction",
        "pos_x",
        "pos_y",
        "pos_z",
        "los_radius",
        "is_dead",
        "being_built",
    )

    TARGET_FEATURE_NAMES = (
        "occupied",
        "max_health",
        "health_fraction",
        "relative_pos_x",
        "relative_pos_y",
        "relative_pos_z",
        "distance",
        "is_nearest_enemy",
        "los_radius",
        "is_dead",
        "being_built",
    )

    def __init__(
        self,
        *,
        num_agents: int,
        action_dim: int,
        training_team_id: int,
        max_enemy_slots: int,
        max_ally_slots: int | None = None,
        position_scale: float,
        unit_def_ids: Sequence[int] = (),
        health_scale: float = 1000.0,
    ) -> None:
        if (
            not isinstance(num_agents, int)
            or isinstance(num_agents, bool)
            or num_agents <= 0
        ):
            raise ValueError(
                "num_agents must be a positive integer."
            )

        if (
            not isinstance(action_dim, int)
            or isinstance(action_dim, bool)
            or action_dim <= 0
        ):
            raise ValueError(
                "action_dim must be a positive integer."
            )

        if (
            not isinstance(max_enemy_slots, int)
            or isinstance(max_enemy_slots, bool)
            or max_enemy_slots <= 0
        ):
            raise ValueError(
                "max_enemy_slots must be a positive integer."
            )

        if float(position_scale) <= 0.0:
            raise ValueError(
                "position_scale must be greater than 0."
            )

        self.num_agents = int(num_agents)
        self.action_dim = int(action_dim)
        self.training_team_id = int(
            training_team_id
        )
        self.max_enemy_slots = int(
            max_enemy_slots
        )
        if max_ally_slots is None:
            max_ally_slots = self.num_agents - 1
        if (
            not isinstance(max_ally_slots, int)
            or isinstance(max_ally_slots, bool)
            or max_ally_slots < self.num_agents - 1
        ):
            raise ValueError(
                "max_ally_slots must be an integer at least "
                f"num_agents - 1 ({self.num_agents - 1}), "
                f"got {max_ally_slots!r}."
            )
        self.max_ally_slots = int(
            max_ally_slots
        )
        self.position_scale = float(
            position_scale
        )

        self.agent_unit_ids: tuple[int, ...] | None = None
        
        self._enemy_slots: dict[int, int] = {}

        if float(health_scale) <= 0.0:
            raise ValueError("health_scale must be greater than 0.")

        ids = [int(unit_def_id) for unit_def_id in unit_def_ids]
        if len(ids) != len(set(ids)):
            raise ValueError(f"unit_def_ids contains duplicates: {ids}.")

        self.unit_def_ids: tuple[int, ...] = tuple(ids)
        self.health_scale = float(health_scale)
        self._type_index = {
            unit_def_id: index
            for index, unit_def_id in enumerate(self.unit_def_ids)
        }
        self._warned_unknown_def_ids: set[int] = set()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        team_id: int,
        num_agents: int,
        max_enemy_slots: int,
        max_ally_slots: int | None = None,
    ) -> RMAPPOObservationAdapter:
        """
        Create an adapter for one controlled BAR team from the central
        training configuration.
        """
        observation_config = config.get(
            "adapter"
        )

        if not isinstance(
            observation_config,
            Mapping,
        ):
            raise ValueError(
                "Configuration must contain an "
                "'adapter' object."
            )

        required_root_keys = {
            "action_dimension",
        }

        missing_root_keys = sorted(
            required_root_keys - config.keys()
        )

        if missing_root_keys:
            raise ValueError(
                "Missing configuration keys: "
                + ", ".join(missing_root_keys)
            )

        required_observation_keys = {
            "position_scale",
        }

        missing_observation_keys = sorted(
            required_observation_keys
            - observation_config.keys()
        )

        if missing_observation_keys:
            raise ValueError(
                "Missing observation configuration keys: "
                + ", ".join(
                    missing_observation_keys
                )
            )

        return cls(
            num_agents=int(
                num_agents
            ),
            action_dim=int(
                config["action_dimension"]
            ),
            training_team_id=int(
                team_id
            ),
            max_enemy_slots=int(
                max_enemy_slots
            ),
            max_ally_slots=max_ally_slots,
            position_scale=float(
                observation_config[
                    "position_scale"
                ]
            ),
            unit_def_ids=observation_config.get("unit_def_ids", []),
            health_scale=float(observation_config.get("health_scale", 1000.0)),
        )

    @classmethod
    def discover_unit_def_ids(
        cls,
        obs_raw: Mapping[str, Any],
    ) -> tuple[int, ...]:
        if not isinstance(obs_raw, Mapping):
            raise TypeError(
                "Unit definition IDs can only be discovered "
                "from a mapping observation."
            )

        unit_def_ids = tuple(
            sorted(
                {
                    int(
                        cls._field(
                            cls._unwrap_unit(value),
                            "unit_def_id",
                        )
                    )
                    for value in obs_raw.values()
                }
            )
        )

        if not unit_def_ids:
            raise ValueError(
                "Cannot discover unit_def_ids from an empty observation."
            )

        return unit_def_ids

    @property
    def unit_type_dim(self) -> int:
        return len(self.unit_def_ids) + 1

    @property
    def self_feature_dim(self) -> int:
        return len(self.SELF_FEATURE_NAMES) + self.unit_type_dim

    @property
    def target_feature_dim(self) -> int:
        return len(self.TARGET_FEATURE_NAMES) + self.unit_type_dim

    @property
    def obs_dim(self) -> int:
        return (
            self.self_feature_dim
            + self.max_enemy_slots
            * self.target_feature_dim
            + self.max_ally_slots
            * self.target_feature_dim
            + (self.max_ally_slots + 1)
            * self.command_target_feature_dim
        )

    @property
    def command_target_feature_dim(self) -> int:
        return self.max_enemy_slots + 1

    def reset_episode(
        self,
        obs_raw: Mapping[str, Any],
    ) -> None:
        """
        Initialize stable controlled-unit slots for a new episode.

        Living controlled units are assigned to slots in ascending unit-ID
        order. Unused slots are initialized with -1.
        """
        if not isinstance(obs_raw, Mapping):
            raise TypeError(
                "The reset observation must be a mapping "
                "containing UnitData objects."
            )

        controlled_units = self._controlled_units(
            obs_raw
        )

        unit_ids = [
            int(self._field(unit, "unit_id"))
            for unit in controlled_units
        ]

        if len(unit_ids) > self.num_agents:
            raise ValueError(
                f"Found {len(unit_ids)} living controlled units, "
                f"but only {self.num_agents} agent slots are configured: "
                f"{unit_ids}."
            )

        # Keep the number of agent slots fixed.
        # -1 represents a slot without a living controlled unit.
        unit_ids.extend(
            [-1] * (self.num_agents - len(unit_ids))
        )

        self.agent_unit_ids = tuple(unit_ids)

        self._enemy_slots = {}

    def prepare(
        self,
        obs_raw: Mapping[str, Any],
        share_obs_raw: Any = None,
        available_actions_raw: Any = None,
    ) -> PreparedStep:
        """
        Prepare all policy inputs from one raw environment snapshot.

        Observation features, target IDs, target features and masks are
        built together so they always share the same agent slots and
        enemy ordering.
        """
        self._require_initialized()

        if not isinstance(obs_raw, Mapping):
            raise TypeError(
                "RMAPPOObservationAdapter.prepare requires "
                "a mapping containing UnitData objects."
            )

        units = self._all_units(
            obs_raw
        )

        controlled_by_id = {
            int(
                self._field(
                    unit,
                    "unit_id",
                )
            ): unit
            for unit in self._controlled_units(
                obs_raw
            )
        }

        # Stable enemy slots are initialized once and then reused
        # for every controlled agent and every following step.
        self._assign_enemy_slots(
            units,
            controlled_by_id,
        )

        logger.debug( 
            "agent_unit_ids=%s enemy_slots=%s",
            self.agent_unit_ids,
            dict(
                sorted(
                    self._enemy_slots.items(),
                    key=lambda item: item[1],
                )
            ),
        )

        for unit in sorted(
            units,
            key=lambda item: int(
                self._field(
                    item,
                    "unit_id",
                )
            ),
        ):
            logger.debug(
                "[RAW_UNIT] "
                "unit_id=%d team_id=%d ally_team_id=%d "
                "health=%.3f max_health=%.3f "
                "position=(%.3f,%.3f,%.3f) "
                "dead=%s command_target=%d",
                int(self._field(unit, "unit_id")),
                int(self._field(unit, "team_id")),
                int(self._field(unit, "ally_team_id")),
                float(self._field(unit, "health")),
                float(self._field(unit, "max_health")),
                float(self._field(unit, "pos_x")),
                float(self._field(unit, "pos_y")),
                float(self._field(unit, "pos_z")),
                bool(self._field(unit, "is_dead")),
                int(
                    self._field(
                        unit,
                        "command_target_unit_id",
                    )
                ),
            )

        obs = np.zeros(
            (
                self.num_agents,
                self.obs_dim,
            ),
            dtype=np.float32,
        )

        own_unit_ids = np.full(
            (self.num_agents,),
            -1,
            dtype=np.int64,
        )

        target_ids = np.full(
            (
                self.num_agents,
                self.max_enemy_slots,
            ),
            -1,
            dtype=np.int64,
        )

        target_features = np.zeros(
            (
                self.num_agents,
                self.max_enemy_slots,
                self.target_feature_dim,
            ),
            dtype=np.float32,
        )

        target_mask = np.zeros(
            (
                self.num_agents,
                self.max_enemy_slots,
            ),
            dtype=np.bool_,
        )

        target_selectable_mask = np.zeros(
            (
                self.num_agents,
                self.max_enemy_slots,
            ),
            dtype=np.bool_,
        )

        for row, unit_id in enumerate(
            self.agent_unit_ids
        ):
            controlled_unit = controlled_by_id.get(
                unit_id
            )

            # Die Unit ist tot oder nicht mehr im Shared Memory.
            # Ihr Agentenslot bleibt als Nullzeile bestehen.
            if controlled_unit is None:
                continue

            own_unit_ids[row] = unit_id

            obs[
                row,
                :self.self_feature_dim,
            ] = self._encode_self(
                controlled_unit
            )

            enemies_by_slot = (
                self._enemies_by_stable_slot(
                    units,
                    controlled_unit,
                )
            )

            living_enemy_slots = [
                enemy_slot
                for enemy_slot, enemy
                in enumerate(enemies_by_slot)
                if enemy is not None
            ]

            nearest_enemy_slot = (
                min(
                    living_enemy_slots,
                    key=lambda enemy_slot: (
                        self._distance_squared(
                            enemies_by_slot[enemy_slot],
                            controlled_unit,
                        )
                    ),
                )
                if living_enemy_slots
                else None
            )

            logger.debug(
                "[OBS_AGENT_TARGETS] "
                "row=%d own_unit_id=%d "
                "stable_target_ids=%s "
                "distances=%s nearest_slot=%s",
                row,
                unit_id,
                [
                    (
                        int(
                            self._field(
                                enemy,
                                "unit_id",
                            )
                        )
                        if enemy is not None
                        else None
                    )
                    for enemy in enemies_by_slot
                ],
                [
                    (
                        round(
                            self._scaled_distance(
                                enemy,
                                controlled_unit,
                            ),
                            6,
                        )
                        if enemy is not None
                        else None
                    )
                    for enemy in enemies_by_slot
                ],
                nearest_enemy_slot,
            )

            # Stabile Identität der Gegnerslots. Diese Liste enthält
            # auch die ID eines inzwischen getöteten Gegners.
            enemy_ids_by_slot: list[int | None] = [
                None
                for _ in range(
                    self.max_enemy_slots
                )
            ]

            for enemy_id, stable_slot in (
                self._enemy_slots.items()
            ):
                if not (
                    0
                    <= stable_slot
                    < self.max_enemy_slots
                ):
                    raise RuntimeError(
                        "Invalid stable enemy slot while "
                        "encoding local observation: "
                        f"enemy_id={enemy_id}, "
                        f"slot={stable_slot}, "
                        f"max_enemy_slots="
                        f"{self.max_enemy_slots}."
                    )

                enemy_ids_by_slot[
                    stable_slot
                ] = enemy_id

            for enemy_slot, enemy in enumerate(
                enemies_by_slot
            ):
                # Der Slot bleibt reserviert, wird für einen toten oder
                # verschwundenen Gegner aber als leer dargestellt.
                if enemy is None:
                    continue

                encoded_enemy = self._encode_target(
                    enemy,
                    controlled_unit,
                    is_nearest_enemy=(
                        enemy_slot
                        == nearest_enemy_slot
                    ),
                )

                obs_start = (
                    self.self_feature_dim
                    + enemy_slot
                    * self.target_feature_dim
                )

                obs_end = (
                    obs_start
                    + self.target_feature_dim
                )

                obs[
                    row,
                    obs_start:obs_end,
                ] = encoded_enemy

                target_ids[
                    row,
                    enemy_slot,
                ] = int(
                    self._field(
                        enemy,
                        "unit_id",
                    )
                )

                target_features[
                    row,
                    enemy_slot,
                ] = encoded_enemy

                target_mask[
                    row,
                    enemy_slot,
                ] = True

                target_selectable_mask[
                    row,
                    enemy_slot,
                ] = True

            current_target_id = int(
                self._field(
                    controlled_unit,
                    "command_target_unit_id",
                )
            )

            if (
                current_target_id
                != NO_COMMAND_TARGET_UNIT_ID
            ):
                for enemy_slot in range(
                    self.max_enemy_slots
                ):
                    if (
                        target_ids[
                            row,
                            enemy_slot,
                        ]
                        == current_target_id
                    ):
                        target_selectable_mask[
                            row,
                            enemy_slot,
                        ] = False

            logger.debug(
                "[OBS_MASKS] "
                "row=%d own_unit_id=%d "
                "current_target_id=%d "
                "target_ids=%s "
                "alive_mask=%s "
                "selectable_mask=%s",
                row,
                unit_id,
                current_target_id,
                target_ids[row].tolist(),
                target_mask[row].tolist(),
                target_selectable_mask[row].tolist(),
            )
            
            ally_start = (
                self.self_feature_dim
                + self.max_enemy_slots
                * self.target_feature_dim
            )
            ally_slot = 0
            for ally_id in self.agent_unit_ids:
                if ally_id == unit_id:
                    continue
                if ally_slot >= self.max_ally_slots:
                    break

                ally = controlled_by_id.get(
                    ally_id
                )
                if ally is not None:
                    start = (
                        ally_start
                        + ally_slot
                        * self.target_feature_dim
                    )
                    obs[
                        row,
                        start:start + self.target_feature_dim,
                    ] = self._encode_target(
                        ally,
                        controlled_unit,
                    )
                ally_slot += 1

            target_intent_start = (
                self.self_feature_dim
                + self.max_enemy_slots * self.target_feature_dim
                + self.max_ally_slots * self.target_feature_dim
            )
            intent_dim = self.command_target_feature_dim
            controlled_target_id = int(
                self._field(
                    controlled_unit,
                    "command_target_unit_id",
                )
            )

            obs[
                row,
                target_intent_start:
                target_intent_start + intent_dim,
            ] = self._encode_command_target_id(
                controlled_target_id,
                enemy_ids_by_slot,
            )

            ally_intent_start = target_intent_start + intent_dim
            ally_slot = 0
            for ally_id in self.agent_unit_ids:
                if ally_id == unit_id:
                    continue
                if ally_slot >= self.max_ally_slots:
                    break

                ally = controlled_by_id.get(ally_id)
                if ally is not None:
                    start = ally_intent_start + ally_slot * intent_dim
                    ally_target_id = int(
                        self._field(
                            ally,
                            "command_target_unit_id",
                        )
                    )

                    obs[
                        row,
                        start:start + intent_dim,
                    ] = self._encode_command_target_id(
                        ally_target_id,
                        enemy_ids_by_slot,
                    )
                ally_slot += 1

        active_mask = (
            own_unit_ids >= 0
        ).astype(
            np.float32
        ).reshape(
            self.num_agents,
            1,
        )

        share_obs = self._encode_share_obs(
            share_obs_raw,
            units,
            controlled_by_id,
        )

        available_actions = (
            self._encode_available_actions(
                available_actions_raw,
                active_mask,
            )
        )

        has_selectable_target = (
            target_selectable_mask.any(
                axis=-1
            )
        )

        available_actions[
            ~has_selectable_target,
            SET_TARGET_ACTION_INDEX,
        ] = 0.0

        for row in range(
            self.num_agents
        ):
            logger.debug(
                "[OBS_FINAL] "
                "row=%d own_unit_id=%d "
                "active=%s available_actions=%s "
                "target_ids=%s alive_mask=%s "
                "selectable_mask=%s obs=%s",
                row,
                int(own_unit_ids[row]),
                bool(active_mask[row, 0]),
                available_actions[row].tolist(),
                target_ids[row].tolist(),
                target_mask[row].tolist(),
                target_selectable_mask[row].tolist(),
                (
                    np.round(
                        obs[row],
                        5,
                    ).tolist()
                ),
            )

        return PreparedStep(
            obs=obs,
            share_obs=share_obs,
            available_actions=available_actions,
            own_unit_ids=own_unit_ids,
            target_ids=target_ids,
            target_features=target_features,
            target_mask=target_mask,
            target_selectable_mask=target_selectable_mask,
            active_mask=active_mask,
        )

    def prepare_reward(
        self,
        reward: Any,
    ) -> np.ndarray:
        """
        Convert a scalar or array reward into shape (num_agents, 1).
        """
        if reward is None:
            return np.zeros(
                (self.num_agents, 1),
                dtype=np.float32,
            )

        reward_array = np.asarray(
            reward,
            dtype=np.float32,
        ).reshape(-1)

        if reward_array.size == 1:
            return np.full(
                (self.num_agents, 1),
                float(reward_array[0]),
                dtype=np.float32,
            )

        result = np.zeros(
            (self.num_agents, 1),
            dtype=np.float32,
        )

        count = min(
            self.num_agents,
            reward_array.size,
        )

        result[:count, 0] = reward_array[:count]

        return result

    def _encode_share_obs(self, share_obs_raw, units, controlled_by_id):
        if share_obs_raw is not None:
            return self._fit_array(share_obs_raw, (self.share_obs_dim,))

        share = np.zeros(self.share_obs_dim, dtype=np.float32)
        ally_width = self.self_feature_dim + 1

        for slot, unit_id in enumerate(self.agent_unit_ids):
            unit = controlled_by_id.get(unit_id)
            if unit is None:
                continue
            start = slot * ally_width
            share[start:start + self.self_feature_dim] = self._encode_self(unit)
            share[start + self.self_feature_dim] = 1.0

        reference = next(iter(controlled_by_id.values()), None)
        if reference is None:
            return share

        own_ally_team = int(self._field(reference, "ally_team_id"))
        enemy_offset = self.num_agents * ally_width

        enemies_by_id = {
            int(
                self._field(
                    enemy,
                    "unit_id",
                )
            ): enemy
            for enemy in units
            if (
                int(
                    self._field(
                        enemy,
                        "ally_team_id",
                    )
                )
                != own_ally_team
                and self._is_alive(enemy)
            )
        }

        for enemy_id, slot in self._enemy_slots.items():
            if not (
                0
                <= slot
                < self.max_enemy_slots
            ):
                raise RuntimeError(
                    "Invalid stable enemy slot in share observation: "
                    f"enemy_id={enemy_id}, slot={slot}."
                )

            enemy = enemies_by_id.get(
                enemy_id
            )

            if enemy is None:
                continue

            start = (
                enemy_offset
                + slot
                * self.target_feature_dim
            )

            share[
                start:
                start + self.target_feature_dim
            ] = self._encode_enemy_absolute(
                enemy
            )

        intent_offset = enemy_offset + self.max_enemy_slots * self.target_feature_dim
        enemy_ids_by_slot: list[int | None] = [None] * self.max_enemy_slots
        for enemy_id, slot in self._enemy_slots.items():
            if slot < self.max_enemy_slots:
                enemy_ids_by_slot[slot] = enemy_id
        intent_dim = self.command_target_feature_dim
        for slot, unit_id in enumerate(self.agent_unit_ids):
            unit = controlled_by_id.get(unit_id)
            if unit is None:
                continue
            start = intent_offset + slot * intent_dim
            target_id = int(self._field(unit, "command_target_unit_id"))
            share[start:start + intent_dim] = self._encode_command_target_id(
                target_id,
                enemy_ids_by_slot,
            )
        return share

    def _encode_available_actions(
        self,
        available_actions_raw: Any,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Create fixed action masks.

        Living agent slots receive all actions if the environment does
        not supply an explicit mask.

        Dead slots receive only action index 0 as a valid dummy action.
        The PolicyRunner does not send that dummy action to BAR.
        """
        if available_actions_raw is None:
            result = np.ones(
                (
                    self.num_agents,
                    self.action_dim,
                ),
                dtype=np.float32,
            )
        else:
            result = self._fit_array(
                available_actions_raw,
                (
                    self.num_agents,
                    self.action_dim,
                ),
                fill_value=1.0,
            )

        for row, active in enumerate(
            active_mask.reshape(-1)
        ):
            if active <= 0.0:
                result[row] = 0.0
                result[row, 0] = 1.0

        return result.astype(
            np.float32,
            copy=False,
        )

    def _encode_self(self, unit: Any) -> np.ndarray:
        base = np.asarray(
            [
                self._scaled_max_health(unit),
                self._health_fraction(unit),
                self._scaled_position(unit, "pos_x"),
                self._scaled_position(unit, "pos_y"),
                self._scaled_position(unit, "pos_z"),
                float(self._field(unit, "los_radius")) / self.position_scale,
                float(bool(self._field(unit, "is_dead"))),
                float(bool(self._field(unit, "being_built"))),
            ],
            dtype=np.float32,
        )
        result = np.concatenate([base, self._unit_type_one_hot(unit)])

        if result.shape != (self.self_feature_dim,):
            raise RuntimeError(
                "Self feature schema does not match "
                f"encoded data: schema={self.self_feature_dim}, "
                f"encoded={result.shape}."
            )
        return result

    def _encode_target(
        self,
        target: Any,
        observing_unit: Any,
        *,
        is_nearest_enemy: bool = False,
    ) -> np.ndarray:
        base = np.asarray(
            [
                1.0,
                self._scaled_max_health(target),
                self._health_fraction(target),
                self._relative_position(
                    target,
                    observing_unit,
                    "pos_x",
                ),
                self._relative_position(
                    target,
                    observing_unit,
                    "pos_y",
                ),
                self._relative_position(
                    target,
                    observing_unit,
                    "pos_z",
                ),
                self._scaled_distance(
                    target,
                    observing_unit,
                ),
                float(is_nearest_enemy),
                float(
                    self._field(
                        target,
                        "los_radius",
                    )
                ) / self.position_scale,
                float(
                    bool(
                        self._field(
                            target,
                            "is_dead",
                        )
                    )
                ),
                float(
                    bool(
                        self._field(
                            target,
                            "being_built",
                        )
                    )
                ),
            ],
            dtype=np.float32,
        )

        result = np.concatenate(
            [
                base,
                self._unit_type_one_hot(target),
            ]
        )

        if result.shape != (
            self.target_feature_dim,
        ):
            raise RuntimeError(
                "Target feature schema does not match "
                f"encoded data: "
                f"schema={self.target_feature_dim}, "
                f"encoded={result.shape}."
            )

        return result

    def _encode_enemy_absolute(
        self,
        enemy: Any,
    ) -> np.ndarray:
        """
        Encode an enemy for the centralized critic.

        Distance and nearest-enemy are agent-relative features. They are
        therefore set to zero in the absolute centralized representation.
        The critic receives absolute positions of all units and can derive
        the relevant spatial relationships from them.
        """
        base = np.asarray(
            [
                1.0,
                self._scaled_max_health(
                    enemy
                ),
                self._health_fraction(
                    enemy
                ),
                self._scaled_position(
                    enemy,
                    "pos_x",
                ),
                self._scaled_position(
                    enemy,
                    "pos_y",
                ),
                self._scaled_position(
                    enemy,
                    "pos_z",
                ),

                # Agent-relative features have no unique meaning
                # in the centralized absolute enemy representation.
                0.0,  # distance
                0.0,  # is_nearest_enemy

                float(
                    self._field(
                        enemy,
                        "los_radius",
                    )
                ) / self.position_scale,
                float(
                    bool(
                        self._field(
                            enemy,
                            "is_dead",
                        )
                    )
                ),
                float(
                    bool(
                        self._field(
                            enemy,
                            "being_built",
                        )
                    )
                ),
            ],
            dtype=np.float32,
        )

        result = np.concatenate(
            [
                base,
                self._unit_type_one_hot(
                    enemy
                ),
            ]
        )

        if result.shape != (
            self.target_feature_dim,
        ):
            raise RuntimeError(
                "Absolute enemy feature schema does not "
                "match target feature width: "
                f"expected="
                f"{self.target_feature_dim}, "
                f"actual={result.shape}."
            )

        return result

    def _encode_command_target(
        self,
        unit: Any,
        enemies: Sequence[Any],
    ) -> np.ndarray:
        target_id = int(self._field(unit, "command_target_unit_id"))
        enemy_ids = [
            int(self._field(enemy, "unit_id"))
            for enemy in enemies
        ]
        return self._encode_command_target_id(target_id, enemy_ids)

    def _encode_command_target_id(
        self,
        target_id: int,
        enemy_ids: Sequence[int | None],
    ) -> np.ndarray:
        result = np.zeros(self.command_target_feature_dim, dtype=np.float32)
        if target_id == NO_COMMAND_TARGET_UNIT_ID:
            return result

        result[0] = 1.0
        for enemy_slot, enemy_id in enumerate(enemy_ids):
            if enemy_id == target_id:
                result[enemy_slot + 1] = 1.0
                break

        return result

    def _controlled_units(
        self,
        unit_dictionary: Mapping[str, Any],
    ) -> list[Any]:
        """
        Return living controlled units sorted by BAR unit ID.
        """
        controlled_units = sorted(
            (
                unit
                for unit in self._all_units(
                    unit_dictionary
                )
                if int(
                    self._field(
                        unit,
                        "team_id",
                    )
                ) == self.training_team_id
                and self._is_alive(unit)
            ),
            key=lambda unit: int(
                self._field(
                    unit,
                    "unit_id",
                )
            ),
        )

        unit_ids = [
            int(self._field(unit, "unit_id"))
            for unit in controlled_units
        ]

        if len(unit_ids) != len(set(unit_ids)):
            raise ValueError(
                "Duplicate controlled unit IDs: "
                f"{unit_ids}"
            )

        return controlled_units

    def _assign_enemy_slots(
        self,
        units: Sequence[Any],
        controlled_by_id: Mapping[int, Any],
    ) -> None:
        """
        Assign every observed enemy to a stable episode-local slot.

        Once an enemy unit ID has received a slot, that slot remains
        reserved until reset_episode() is called. Dead or disappeared
        enemies therefore leave an empty slot and do not cause the
        remaining enemies to shift.
        """
        reference_unit = next(
            iter(controlled_by_id.values()),
            None,
        )

        if reference_unit is None:
            return

        own_ally_team_id = int(
            self._field(
                reference_unit,
                "ally_team_id",
            )
        )

        enemies = sorted(
            (
                unit
                for unit in units
                if (
                    int(
                        self._field(
                            unit,
                            "ally_team_id",
                        )
                    )
                    != own_ally_team_id
                )
            ),
            key=lambda unit: int(
                self._field(
                    unit,
                    "unit_id",
                )
            ),
        )

        for enemy in enemies:
            enemy_id = int(
                self._field(
                    enemy,
                    "unit_id",
                )
            )

            if enemy_id in self._enemy_slots:
                continue

            if (
                len(self._enemy_slots)
                >= self.max_enemy_slots
            ):
                logger.warning(
                    "Cannot assign enemy unit %d to a stable slot: "
                    "all %d enemy slots are already reserved.",
                    enemy_id,
                    self.max_enemy_slots,
                )
                continue

            self._enemy_slots[enemy_id] = len(
                self._enemy_slots
            )

           
            logger.debug(
                "[OBS_SLOT_ASSIGN] "
                "enemy_unit_id=%d stable_slot=%d",
                enemy_id,
                self._enemy_slots[enemy_id],
            )


    def _enemies_by_stable_slot(
        self,
        units: Sequence[Any],
        observing_unit: Any,
    ) -> list[Any | None]:
        """
        Return living enemies in their stable episode-local slots.

        The returned list always has max_enemy_slots entries.
        Dead, missing or unassigned enemies are represented by None.
        """
        ally_team_id = int(
            self._field(
                observing_unit,
                "ally_team_id",
            )
        )

        result: list[Any | None] = [
            None
            for _ in range(
                self.max_enemy_slots
            )
        ]

        for candidate in units:
            if (
                int(
                    self._field(
                        candidate,
                        "ally_team_id",
                    )
                )
                == ally_team_id
            ):
                continue

            if not self._is_alive(candidate):
                continue

            candidate_id = int(
                self._field(
                    candidate,
                    "unit_id",
                )
            )

            slot = self._enemy_slots.get(
                candidate_id
            )

            if slot is None:
                continue

            if not (
                0
                <= slot
                < self.max_enemy_slots
            ):
                raise RuntimeError(
                    "Invalid stable enemy slot: "
                    f"enemy_id={candidate_id}, "
                    f"slot={slot}, "
                    f"max_enemy_slots="
                    f"{self.max_enemy_slots}."
                )

            result[slot] = candidate

        return result

    def _health_fraction(
        self,
        unit: Any,
    ) -> float:
        max_health = max(
            0.0,
            float(
                self._field(
                    unit,
                    "max_health",
                )
            ),
        )

        if max_health == 0.0:
            return 0.0

        health = float(
            self._field(
                unit,
                "health",
            )
        )

        return float(
            np.clip(
                health / max_health,
                0.0,
                1.0,
            )
        )

    def _scaled_position(
        self,
        unit: Any,
        coordinate: str,
    ) -> float:
        return (
            float(
                self._field(
                    unit,
                    coordinate,
                )
            )
            / self.position_scale
        )

    def _relative_position(
        self,
        target: Any,
        observing_unit: Any,
        coordinate: str,
    ) -> float:
        return (
            float(
                self._field(
                    target,
                    coordinate,
                )
            )
            - float(
                self._field(
                    observing_unit,
                    coordinate,
                )
            )
        ) / self.position_scale

    def _distance_squared(
        self,
        first: Any,
        second: Any,
    ) -> float:
        return sum(
            (
                float(
                    self._field(
                        first,
                        coordinate,
                    )
                )
                - float(
                    self._field(
                        second,
                        coordinate,
                    )
                )
            ) ** 2
            for coordinate in (
                "pos_x",
                "pos_y",
                "pos_z",
            )
        )

    def _scaled_distance(
        self,
        first: Any,
        second: Any,
    ) -> float:
        squared_distance = sum(
            (
                float(self._field(first, coordinate))
                - float(self._field(second, coordinate))
            ) ** 2
            for coordinate in (
                "pos_x",
                "pos_y",
                "pos_z",
            )
        )

        return (
            float(np.sqrt(squared_distance))
            / self.position_scale
        )

    def _is_alive(
        self,
        unit: Any,
    ) -> bool:
        return (
            not bool(
                self._field(
                    unit,
                    "is_dead",
                )
            )
            and float(
                self._field(
                    unit,
                    "health",
                )
            ) > 0.0
        )

    def _all_units(
        self,
        unit_dictionary: Mapping[str, Any],
    ) -> list[Any]:
        return [
            self._unwrap_unit(value)
            for value in unit_dictionary.values()
        ]

    def _require_initialized(self) -> None:
        if self.agent_unit_ids is None:
            raise RuntimeError(
                "Agent slots are not initialized. "
                "Call reset_episode(obs_raw) after "
                "environment.reset()."
            )


    def _unit_type_one_hot(self, unit: Any) -> np.ndarray:
        result = np.zeros(self.unit_type_dim, dtype=np.float32)
        def_id = int(self._field(unit, "unit_def_id"))
        index = self._type_index.get(def_id)

        if index is None:
            index = len(self.unit_def_ids)
            if def_id not in self._warned_unknown_def_ids:
                self._warned_unknown_def_ids.add(def_id)
                logger.warning(
                    "Unknown unit_def_id %d (not in adapter.unit_def_ids). "
                    "Encoded as 'unknown'.",
                    def_id,
                )

        result[index] = 1.0
        return result

    def _scaled_max_health(self, unit: Any) -> float:
        return max(
            0.0,
            float(self._field(unit, "max_health")),
        ) / self.health_scale

    @staticmethod
    def _unwrap_unit(value: Any) -> Any:
        if (
            isinstance(value, np.ndarray)
            and value.shape == ()
        ):
            return value.item()

        return value

    @staticmethod
    def _field(
        unit: Any,
        name: str,
    ) -> Any:
        if isinstance(unit, Mapping):
            return unit[name]

        return getattr(unit, name)

    @staticmethod
    def _fit_array(
        value: Any,
        shape: tuple[int, ...],
        fill_value: float = 0.0,
    ) -> np.ndarray:
        source = np.asarray(
            value,
            dtype=np.float32,
        ).reshape(-1)

        result = np.full(
            int(np.prod(shape)),
            fill_value,
            dtype=np.float32,
        )

        count = min(
            source.size,
            result.size,
        )

        result[:count] = source[:count]

        return result.reshape(shape)

    @property
    def share_obs_dim(self) -> int:
        # [Ally-Slots: self_features + alive] + [Gegner-Slots: absolute Features]
        ally_part = self.num_agents * (self.self_feature_dim + 1)
        enemy_part = self.max_enemy_slots * self.target_feature_dim
        target_intent_part = self.num_agents * self.command_target_feature_dim
        return ally_part + enemy_part + target_intent_part
