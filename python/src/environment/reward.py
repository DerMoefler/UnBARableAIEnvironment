from dataclasses import dataclass
from typing import Any, Dict, Optional, List, Iterable
from src.environment.episode_outcome import EpisodeOutcome
from src.environment.unit_data_memory import UnitMemory
import bar_ai
import logging

import numpy as np

logger = logging.getLogger(__name__)
@dataclass
class RewardConfig:
    damage_enemy_coef: float = 0.02
    damage_own_coef: float = 0.01
    enemy_kill: float = 2.0
    own_death: float = 1.0
    win: float = 10.0
    loss: float = 10.0
    time_penalty: float = 0.002
    clip_min: float = -15.0
    clip_max: float = 15.0


class RewardCalculator:
    """Calculates training rewards from per-step team statistics."""
    

    def __init__(self, training_team_id: int, enemy_team_ids: Iterable[int], config: RewardConfig) -> None:
        self.training_team_id = training_team_id
        self.enemy_team_ids = tuple(
            int(team_id)
            for team_id in enemy_team_ids
        )
        self.config = config

        self.prev_own_health_sum = 0.0
        self.prev_enemy_health_sum = 0.0
        self.prev_own_alive_count = 0
        self.prev_enemy_alive_count = 0
        self.initialized = False
        self.last_info: Dict[str, Any] = {}
        self.unit_memory = UnitMemory(training_team_id=self.training_team_id, enemy_team_ids=self.enemy_team_ids)

    def reset(self, units: List[bar_ai.UnitData]) -> None:
        """Set the initial reward baseline for an episode."""

        self.unit_memory.reset(units)
        stats = self._get_team_stats(units)

        self.prev_own_health_sum = stats["own_health_sum"]
        self.prev_enemy_health_sum = stats["enemy_health_sum"]
        self.prev_own_alive_count = stats["own_alive_count"]
        self.prev_enemy_alive_count = stats["enemy_alive_count"]
        self.initialized = not (
            self.prev_own_alive_count == 0 and self.prev_enemy_alive_count == 0
        )
        self.last_info = self._make_info(stats, self.initialized)

    def calculate(
        self,
        units: List[bar_ai.UnitData],
        *,
        terminated: bool = False,
        truncated: bool = False,
        outcome: Optional[EpisodeOutcome] = None,
    ) -> float:
        """Calculate a clipped reward and retain its component diagnostics."""

        self.unit_memory.update(units)
        stats = self._get_team_stats(units)

        own_health_sum = stats["own_health_sum"]
        enemy_health_sum = stats["enemy_health_sum"]
        own_alive_count = stats["own_alive_count"]
        enemy_alive_count = stats["enemy_alive_count"]

        if (own_alive_count == 0 and enemy_alive_count == 0 and not terminated and not truncated):
            self.initialized = False
            self.last_info = self._make_info(stats, False)
            return 0.0

        if not self.initialized:
            self.prev_own_health_sum = own_health_sum
            self.prev_enemy_health_sum = enemy_health_sum
            self.prev_own_alive_count = own_alive_count
            self.prev_enemy_alive_count = enemy_alive_count
            self.initialized = True
            self.last_info = self._make_info(stats, True)
            return 0.0

        enemy_damage_done = max(0.0, self.prev_enemy_health_sum - enemy_health_sum)
        own_damage_taken = max(0.0, self.prev_own_health_sum - own_health_sum)
        enemy_kills = max(0, self.prev_enemy_alive_count - enemy_alive_count)
        own_deaths = max(0, self.prev_own_alive_count - own_alive_count)

        config = self.config

        enemy_damage_reward = (
            config.damage_enemy_coef
            * enemy_damage_done
        )

        own_damage_penalty = (
            config.damage_own_coef
            * own_damage_taken
        )

        enemy_kill_reward = (
            config.enemy_kill
            * enemy_kills
        )

        own_death_penalty = (
            config.own_death
            * own_deaths
        )

        reward = (
            enemy_damage_reward
            - own_damage_penalty
            + enemy_kill_reward
            - own_death_penalty
        )

        # Determine episode outcome reward
        win_bonus = 0.0
        loss_penalty = 0.0

        if terminated or truncated:
            if outcome == EpisodeOutcome.WON:
                win_bonus = config.win
 
            elif outcome == EpisodeOutcome.LOST:
                loss_penalty = config.loss

        reward += win_bonus - loss_penalty - config.time_penalty

        raw_reward = float(reward)
        clipped_reward = float(np.clip(raw_reward, config.clip_min, config.clip_max))

        self.prev_own_health_sum = own_health_sum
        self.prev_enemy_health_sum = enemy_health_sum
        self.prev_own_alive_count = own_alive_count
        self.prev_enemy_alive_count = enemy_alive_count
        self.last_info = self._make_info(
            stats,
            True,
            enemy_damage_done=enemy_damage_done,
            own_damage_taken=own_damage_taken,
            enemy_kills=enemy_kills,
            own_deaths=own_deaths,
            win_bonus=win_bonus,
            loss_penalty=loss_penalty,
            time_penalty=config.time_penalty,
            raw_reward=raw_reward,
            clipped_reward=clipped_reward,
        )


        reconstructed_reward = (
            enemy_damage_reward
            - own_damage_penalty
            + enemy_kill_reward
            - own_death_penalty
            + win_bonus
            - loss_penalty
            - config.time_penalty
        )

        logger.debug(
            "[REWARD] "
            "own_health=%.6f "
            "enemy_health=%.6f "
            "own_alive=%d "
            "enemy_alive=%d | "
            "enemy_damage=%.6f * %.6f = +%.6f | "
            "own_damage=%.6f * %.6f = -%.6f | "
            "enemy_kills=%d * %.6f = +%.6f | "
            "own_deaths=%d * %.6f = -%.6f | "
            "win_bonus=+%.6f "
            "loss_penalty=-%.6f "
            "time_penalty=-%.6f | "
            "reconstructed=%.6f "
            "raw=%.6f "
            "clipped=%.6f "
            "terminated=%s "
            "truncated=%s "
            "outcome=%s",
            own_health_sum,
            enemy_health_sum,
            own_alive_count,
            enemy_alive_count,

            enemy_damage_done,
            config.damage_enemy_coef,
            enemy_damage_reward,

            own_damage_taken,
            config.damage_own_coef,
            own_damage_penalty,

            enemy_kills,
            config.enemy_kill,
            enemy_kill_reward,

            own_deaths,
            config.own_death,
            own_death_penalty,

            win_bonus,
            loss_penalty,
            config.time_penalty,

            reconstructed_reward,
            raw_reward,
            clipped_reward,

            terminated,
            truncated,
            (
                outcome.value
                if isinstance(
                    outcome,
                    EpisodeOutcome,
                )
                else str(outcome)
            ),
        )

        return clipped_reward

    def _get_team_stats(
            self,
            current_units: List[bar_ai.UnitData],
        ) -> Dict[str, Any]:
    
            own_alive = [
                unit
                for unit in current_units
                if int(unit.team_id) == self.training_team_id
                and not bool(unit.is_dead)
                and float(unit.health) > 0.0
            ]
    
            remembered_enemy_alive = self.unit_memory.get_alive_units()
    
            return {
                "own_health_sum": float(sum(
                    self._health_units(unit)
                    for unit in own_alive
                )),
                "enemy_health_sum": float(sum(
                    self._health_units(unit)
                    for unit in remembered_enemy_alive
                )),
                "own_alive_count": len(own_alive),
                "enemy_alive_count": len(remembered_enemy_alive),
            }
    
    @staticmethod
    def _make_info(
        stats: Dict[str, Any],
        initialized: bool,
        enemy_damage_done: float = 0.0,
        own_damage_taken: float = 0.0,
        enemy_kills: int = 0,
        own_deaths: int = 0,
        win_bonus: float = 0.0,
        loss_penalty: float = 0.0,
        time_penalty: float = 0.0,
        raw_reward: float = 0.0,
        clipped_reward: float = 0.0,
    ) -> Dict[str, Any]:
        return {
            "reward_state_initialized": initialized,
            "own_health_sum": stats["own_health_sum"],
            "enemy_health_sum": stats["enemy_health_sum"],
            "own_alive_count": stats["own_alive_count"],
            "enemy_alive_count": stats["enemy_alive_count"],
            "enemy_damage_done": float(enemy_damage_done),
            "own_damage_taken": float(own_damage_taken),
            "enemy_kills": int(enemy_kills),
            "own_deaths": int(own_deaths),
            "win_bonus": float(win_bonus),
            "loss_penalty": float(loss_penalty),
            "time_penalty": float(time_penalty),
            "raw_reward": float(raw_reward),
            "clipped_reward": float(clipped_reward),
        }

    @staticmethod
    def _health_units(unit: bar_ai.UnitData) -> float:
        """Remaining health as a fraction of max health (unit equivalents)."""
        max_health = max(1.0, float(unit.max_health))
        return min(1.0, max(0.0, float(unit.health)) / max_health)