from dataclasses import dataclass
from logging import config
from typing import Any, Dict, Optional, List, Iterable
from src.environment.episode_outcome import EpisodeOutcome
from src.environment.unit_data_memory import UnitMemory
import bar_ai

import numpy as np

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
    # If True, the damage and kill terms are divided by the size of the team
    # they refer to (enemy terms by the enemy team size, own terms by the own
    # team size). The coefficients then mean "total reward for wiping out the
    # whole enemy team" / "total penalty for losing the whole own team", so
    # the shaped return has the same scale in every curriculum stage.
    # win / loss / time_penalty are never scaled.
    normalize_by_team_size: bool = False

    # Reward mode.
    #   "legacy":    the damage / kill / death terms above (default).
    #   "potential": potential-based shaping on the own-vs-enemy margin
    #                (see RewardCalculator) plus win / loss / time_penalty.
    #                damage_*, enemy_kill and own_death are ignored; win and
    #                loss then act as the terminal bonus / penalty. Needs the
    #                team sizes (taken from the start script automatically).
    mode: str = "legacy"
    # Discount used by the potential shaping. Must equal training.mappo.gamma.
    gamma: float = 0.99
    # Weight of the whole shaping term. Phi lies in [-1, 1], so the shaping
    # over a full episode is at most +/- potential_scale (in practice about
    # the survivor margin).
    potential_scale: float = 1.0
    # Phi = w_c * (own_alive_frac - enemy_alive_frac)
    #     + w_h * (own_hp_frac    - enemy_hp_frac)       (w normalised to 1).
    # The count part values kills (removing a shooter) and survivors; the HP
    # part values damage. A large count weight is what makes focus fire pay.
    potential_count_weight: float = 0.5
    potential_hp_weight: float = 0.5

    # Mark enemies as dead when they vanish right next to our units (the
    # engine never reports kills of enemies directly). Works in both modes.
    infer_enemy_deaths: bool = False
    # Radius in game units (elmos). Must be comfortably below the line-of-sight
    # range of the controlled units plus one turn of enemy movement.
    death_inference_radius: float = 250.0


def config_mode_is_potential(config: RewardConfig) -> bool:
    return config.mode == "potential"


class RewardCalculator:
    """
    Calculates training rewards from per-step team statistics.

    legacy mode: damage / kill / death terms (see RewardConfig).

    potential mode: with Phi(s) the own-versus-enemy margin in [-1, 1],

        r_t = potential_scale * (gamma * Phi(s_t+1) - Phi(s_t))
              + win / - loss at the end - time_penalty

    The shaping telescopes to roughly the final margin (survivors for a win,
    share of the enemy destroyed for a loss), so close games are told apart
    from clear ones, and credit for kills and damage arrives when it happens.
    Phi is not zero at the end of the episode, which makes the return depend
    on the margin on purpose, not only on who won.
    """


    def __init__(
        self,
        training_team_id: int,
        enemy_team_ids: Iterable[int],
        config: RewardConfig,
        own_team_size: Optional[int] = None,
        enemy_team_size: Optional[int] = None,
    ) -> None:
        self.training_team_id = training_team_id
        self.enemy_team_ids = tuple(
            int(team_id)
            for team_id in enemy_team_ids
        )
        self.config = config

        # Scale factors for the damage / kill terms. Team sizes are passed in
        # explicitly (from the start script) instead of being read from the
        # first observation, because enemies may not all be visible at reset.
        if config.normalize_by_team_size:
            for label, size in (
                ("own_team_size", own_team_size),
                ("enemy_team_size", enemy_team_size),
            ):
                if size is None or int(size) < 1:
                    raise ValueError(
                        f"normalize_by_team_size requires {label} >= 1, "
                        f"got {size!r}."
                    )
            self.own_scale = 1.0 / int(own_team_size)
            self.enemy_scale = 1.0 / int(enemy_team_size)
        else:
            self.own_scale = 1.0
            self.enemy_scale = 1.0

        if config.mode not in ("legacy", "potential"):
            raise ValueError(
                "reward.mode must be 'legacy' or 'potential', "
                f"got {config.mode!r}."
            )

        self.own_team_size = None if own_team_size is None else int(own_team_size)
        self.enemy_team_size = None if enemy_team_size is None else int(enemy_team_size)

        if config.mode == "potential":
            for label, size in (
                ("own_team_size", self.own_team_size),
                ("enemy_team_size", self.enemy_team_size),
            ):
                if size is None or size < 1:
                    raise ValueError(
                        f"reward.mode='potential' requires {label} >= 1, "
                        f"got {size!r}."
                    )
            if not 0.0 < float(config.gamma) <= 1.0:
                raise ValueError("reward.gamma must be in (0, 1].")
            if (
                config.potential_count_weight < 0.0
                or config.potential_hp_weight < 0.0
                or config.potential_count_weight + config.potential_hp_weight <= 0.0
            ):
                raise ValueError(
                    "potential_count_weight and potential_hp_weight must be "
                    "non-negative and not both zero."
                )

        self.prev_own_health_sum = 0.0
        self.prev_enemy_health_sum = 0.0
        self.prev_own_alive_count = 0
        self.prev_enemy_alive_count = 0
        self.prev_potential = 0.0
        self.prev_enemy_dead = 0.0
        self.prev_enemy_hp_lost = 0.0
        self.initialized = False
        self.last_info: Dict[str, Any] = {}
        self.unit_memory = UnitMemory(
            training_team_id=self.training_team_id,
            enemy_team_ids=self.enemy_team_ids,
            infer_deaths=bool(config.infer_enemy_deaths),
            inference_radius=float(config.death_inference_radius),
        )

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
        if config_mode_is_potential(self.config):
            self._store_potential_baseline(stats)
            stats = self._with_estimated_enemy_alive(
                stats, self.prev_enemy_dead, False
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

            if config_mode_is_potential(self.config):
                self._store_potential_baseline(stats)
                stats = self._with_estimated_enemy_alive(
                    stats, self.prev_enemy_dead, False
                )

            self.last_info = self._make_info(stats, True)
            return 0.0

        if config_mode_is_potential(self.config):
            return self._calculate_potential(
                stats, terminated, truncated, outcome
            )

        enemy_damage_done = max(0.0, self.prev_enemy_health_sum - enemy_health_sum)
        own_damage_taken = max(0.0, self.prev_own_health_sum - own_health_sum)
        enemy_kills = max(0, self.prev_enemy_alive_count - enemy_alive_count)
        own_deaths = max(0, self.prev_own_alive_count - own_alive_count)

        config = self.config
        reward = (
            self.enemy_scale
            * (
                config.damage_enemy_coef * enemy_damage_done
                + config.enemy_kill * enemy_kills
            )
            - self.own_scale
            * (
                config.damage_own_coef * own_damage_taken
                + config.own_death * own_deaths
            )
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
        return clipped_reward

    # ------------------------------------------------------------------
    # Potential-based reward
    # ------------------------------------------------------------------

    def _potential_state(
        self,
        stats: Dict[str, Any],
        won: bool,
    ) -> tuple[float, float, float]:
        """
        Return (phi, enemy_dead, enemy_hp_lost) for the current state.

        Enemies that were never seen count as alive with full health, so the
        potential does not move just because units come into view. When the
        engine reports a win, every enemy is dead by definition.
        """
        config = self.config
        own_size = float(self.own_team_size)
        enemy_size = float(self.enemy_team_size)

        own_alive_frac = min(1.0, stats["own_alive_count"] / own_size)
        own_hp_frac = min(1.0, stats["own_health_sum"] / own_size)

        if won:
            enemy_dead = enemy_size
            enemy_hp_lost = enemy_size
        else:
            enemy_dead = min(enemy_size, float(stats["enemy_dead_count"]))
            damage_on_survivors = max(
                0.0,
                float(stats["enemy_seen_alive_count"])
                - float(stats["enemy_health_sum"]),
            )
            enemy_hp_lost = min(enemy_size, enemy_dead + damage_on_survivors)

        enemy_alive_frac = 1.0 - enemy_dead / enemy_size
        enemy_hp_frac = 1.0 - enemy_hp_lost / enemy_size

        count_weight = float(config.potential_count_weight)
        hp_weight = float(config.potential_hp_weight)
        total_weight = count_weight + hp_weight

        phi = (
            count_weight * (own_alive_frac - enemy_alive_frac)
            + hp_weight * (own_hp_frac - enemy_hp_frac)
        ) / total_weight

        return float(phi), float(enemy_dead), float(enemy_hp_lost)

    def _store_potential_baseline(self, stats: Dict[str, Any]) -> None:
        phi, enemy_dead, enemy_hp_lost = self._potential_state(stats, False)
        self.prev_potential = phi
        self.prev_enemy_dead = enemy_dead
        self.prev_enemy_hp_lost = enemy_hp_lost

    def _with_estimated_enemy_alive(
        self,
        stats: Dict[str, Any],
        enemy_dead: float,
        won: bool,
    ) -> Dict[str, Any]:
        """
        Report ``enemy_alive_count`` as team size minus known dead, never
        below 1 unless ``won``, so a wrong inference can never be mistaken for
        a victory by the training loop.
        """
        estimate = int(round(float(self.enemy_team_size) - enemy_dead))

        if not won:
            estimate = max(1, estimate)

        reported = dict(stats)
        reported["enemy_alive_count"] = max(0, estimate)
        return reported

    def _calculate_potential(
        self,
        stats: Dict[str, Any],
        terminated: bool,
        truncated: bool,
        outcome: Optional[EpisodeOutcome],
    ) -> float:
        config = self.config
        done = bool(terminated or truncated)
        won = done and outcome == EpisodeOutcome.WON
        lost = done and outcome == EpisodeOutcome.LOST

        phi, enemy_dead, enemy_hp_lost = self._potential_state(stats, won)

        shaping = config.potential_scale * (
            config.gamma * phi - self.prev_potential
        )
        win_bonus = config.win if won else 0.0
        loss_penalty = config.loss if lost else 0.0

        raw_reward = float(
            shaping + win_bonus - loss_penalty - config.time_penalty
        )
        clipped_reward = float(
            np.clip(raw_reward, config.clip_min, config.clip_max)
        )

        own_damage_taken = max(
            0.0, self.prev_own_health_sum - stats["own_health_sum"]
        )
        own_deaths = max(
            0, self.prev_own_alive_count - stats["own_alive_count"]
        )
        enemy_damage_done = max(0.0, enemy_hp_lost - self.prev_enemy_hp_lost)
        enemy_kills = max(0, int(round(enemy_dead - self.prev_enemy_dead)))

        self.prev_own_health_sum = stats["own_health_sum"]
        self.prev_enemy_health_sum = stats["enemy_health_sum"]
        self.prev_own_alive_count = stats["own_alive_count"]
        self.prev_enemy_alive_count = stats["enemy_alive_count"]
        self.prev_potential = phi
        self.prev_enemy_dead = enemy_dead
        self.prev_enemy_hp_lost = enemy_hp_lost

        # Report what the tracker really knows (not the forced "all dead" of a
        # win), so the logged final_enemy_alive shows how well kills are seen.
        observed_dead = min(
            float(self.enemy_team_size), float(stats["enemy_dead_count"])
        )
        reported = self._with_estimated_enemy_alive(stats, observed_dead, False)
        self.last_info = self._make_info(
            reported,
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
        self.last_info["potential"] = float(phi)
        self.last_info["shaping_reward"] = float(shaping)
        self.last_info["enemy_dead_count"] = float(enemy_dead)
        self.last_info["inferred_enemy_deaths"] = int(
            self.unit_memory.inferred_death_count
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
                "enemy_dead_count": self.unit_memory.dead_count,
                "enemy_seen_alive_count": len(remembered_enemy_alive),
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
