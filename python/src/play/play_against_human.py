from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
import argparse
import torch
import os
import tempfile
import uuid

from datetime import datetime, timezone

from src.environment.bar_environment import BAR_Environment
from src.environment.episode_outcome import EpisodeOutcome
from src.train.mappo.obs_r_mappo import (
    RMAPPOObservationAdapter,
)
from src.train.mappo.policy_runner import (
    MAPPOPolicyRunner,
)
from src.environment.startscript_builder import (
    EngineMode,
)
from src.train.training import (
    resolve_experiment_paths,
)

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Play against a trained UnBARableAI model."
        )
    )

    parser.add_argument(
        "run_name",
        help=(
            "Experiment folder name below "
            "'experiments', for example '3v3Test'."
        ),
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=10_000,
        help="Maximum number of AI steps.",
    )

    return parser.parse_args()

def calculate_human_score(
    *,
    human_won: bool,
    truncated: bool,
    initial_ai_units: int,
    initial_human_units: int,
    final_ai_units: int,
    final_human_units: int,
    human_damage_dealt: float,
    human_damage_taken: float,
    steps: int,
    max_steps: int = 10000,
) -> tuple[int, dict[str, float]]:
    if initial_ai_units <= 0:
        raise ValueError(
            "initial_ai_units must be greater than 0."
        )

    if initial_human_units <= 0:
        raise ValueError(
            "initial_human_units must be greater than 0."
        )

    destroyed_ai_units = max(
        0,
        initial_ai_units
        - final_ai_units,
    )

    ai_destroyed_fraction = min(
        1.0,
        destroyed_ai_units
        / initial_ai_units,
    )

    human_survival_fraction = min(
        1.0,
        max(
            0,
            final_human_units,
        )
        / initial_human_units,
    )

    total_combat_damage = (
        human_damage_dealt
        + human_damage_taken
    )

    if total_combat_damage > 0.0:
        damage_efficiency = (
            human_damage_dealt
            / total_combat_damage
        )
    else:
        damage_efficiency = 0.0

    if human_won and max_steps > 0:
        speed_fraction = max(
            0.0,
            min(
                1.0,
                1.0
                - steps / max_steps,
            ),
        )
    else:
        speed_fraction = 0.0

    outcome_points = (
        5_000
        if human_won
        else 2_500
        if truncated
        else 0
    )

    destruction_points = round(
        2_000
        * ai_destroyed_fraction
    )

    survival_points = round(
        1_500
        * human_survival_fraction
    )

    efficiency_points = round(
        1_000
        * damage_efficiency
    )

    speed_points = round(
        500
        * speed_fraction
    )

    score = int(
        outcome_points
        + destruction_points
        + survival_points
        + efficiency_points
        + speed_points
    )

    components = {
        "outcome_points": float(
            outcome_points
        ),
        "destruction_points": float(
            destruction_points
        ),
        "survival_points": float(
            survival_points
        ),
        "efficiency_points": float(
            efficiency_points
        ),
        "speed_points": float(
            speed_points
        ),
        "ai_destroyed_fraction": float(
            ai_destroyed_fraction
        ),
        "human_survival_fraction": float(
            human_survival_fraction
        ),
        "damage_efficiency": float(
            damage_efficiency
        ),
    }

    return score, components


def write_leaderboard_entry(
    *,
    leaderboard_path: Path,
    entry: dict[str, Any],
    maximum_entries: int = 100,
) -> int:
    leaderboard_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if leaderboard_path.is_file():
        try:
            with leaderboard_path.open(
                "r",
                encoding="utf-8",
            ) as leaderboard_file:
                leaderboard = json.load(
                    leaderboard_file
                )
        except (
            json.JSONDecodeError,
            OSError,
        ) as exc:
            raise RuntimeError(
                "Cannot read existing leaderboard: "
                f"{leaderboard_path}"
            ) from exc
    else:
        leaderboard = {
            "version": 1,
            "entries": [],
        }

    if not isinstance(
        leaderboard,
        dict,
    ):
        raise ValueError(
            "Leaderboard must contain "
            "a JSON object."
        )

    entries = leaderboard.get(
        "entries",
        [],
    )

    if not isinstance(
        entries,
        list,
    ):
        raise ValueError(
            "'leaderboard.entries' must "
            "be a JSON array."
        )

    entries.append(
        entry
    )

    entries.sort(
        key=lambda item: (
            -int(
                item.get(
                    "score",
                    0,
                )
            ),
            int(
                item.get(
                    "steps",
                    0,
                )
            ),
            str(
                item.get(
                    "timestamp",
                    "",
                )
            ),
        )
    )

    entries = entries[
        :maximum_entries
    ]

    leaderboard["entries"] = entries

    temporary_fd, temporary_name = (
        tempfile.mkstemp(
            prefix=(
                f".{leaderboard_path.name}."
            ),
            suffix=".tmp",
            dir=leaderboard_path.parent,
            text=True,
        )
    )

    try:
        with os.fdopen(
            temporary_fd,
            "w",
            encoding="utf-8",
        ) as temporary_file:
            json.dump(
                leaderboard,
                temporary_file,
                indent=4,
            )

            temporary_file.write(
                "\n"
            )

            temporary_file.flush()
            os.fsync(
                temporary_file.fileno()
            )

        os.replace(
            temporary_name,
            leaderboard_path,
        )

    except Exception:
        try:
            os.unlink(
                temporary_name
            )
        except FileNotFoundError:
            pass

        raise

    for rank, stored_entry in enumerate(
        entries,
        start=1,
    ):
        if (
            stored_entry.get(
                "entry_id"
            )
            == entry.get(
                "entry_id"
            )
        ):
            return rank

    return len(entries)

def load_config(
    path: Path,
) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as config_file:
        config = json.load(config_file)

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration must be a JSON object."
        )

    return config


def select_device(
    config: dict[str, Any],
) -> torch.device:
    configured_device = config["device"]

    if configured_device == "auto":
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(configured_device)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA was configured, but CUDA is unavailable."
        )

    return device


def main(run_name: str) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s - %(levelname)s - "
            "%(name)s - %(message)s"
        ),
    )

    paths = resolve_experiment_paths(
        run_name
    )

    config = load_config(
        paths.config_path
    )
    checkpoint_path = (
        paths.run_directory
        / config["model_name"]
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Checkpoint not found: "
            f"{checkpoint_path}"
        )

    adapter_config = config.get("adapter")
    if not isinstance(adapter_config, dict):
        raise ValueError(
            "Configuration must contain an 'adapter' object."
        )
    if not adapter_config.get("unit_def_ids", []):
        adapter_config["unit_def_ids"] = list(
            MAPPOPolicyRunner.read_unit_def_ids(
                checkpoint_path
            )
        )

    device = select_device(
        config
    )

    # -----------------------------------------------------------
    # Environment
    # -----------------------------------------------------------

    environment = (
        BAR_Environment.from_config(
            paths.config_path,
            mode=(
                EngineMode.PLAY_AGAINST_HUMAN
            ),
            environment_id=0,
            max_episode_steps=10000
        )
    )

    if len(
        environment.unbarable_ai_team_ids
    ) != 1:
        environment.close()

        raise ValueError(
            "play_against_human requires exactly one "
            "UnBARableAI team, but the environment "
            f"configured these teams: "
            f"{environment.unbarable_ai_team_ids}"
        )

    controlled_team_id = (
        environment.unbarable_ai_team_ids[0]
    )

    number_of_agents = (
        environment.startscript_config.number_of_agents
    )
    number_of_enemies = (
        environment.startscript_config.number_of_enemies
    )

    # Muss mit dem Training und den Checkpoint-
    # Dimensionen übereinstimmen.
    max_enemy_slots = max(
        number_of_agents,
        number_of_enemies,
    )

    # -----------------------------------------------------------
    # Observation adapter and policy
    # -----------------------------------------------------------

    adapter = (
        RMAPPOObservationAdapter.from_config(
            config,
            team_id=controlled_team_id,
            num_agents=number_of_agents,
            max_enemy_slots=max_enemy_slots,
            max_ally_slots=max_enemy_slots - 1,
        )
    )

    runner = MAPPOPolicyRunner.from_config(
        config,
        device,
        obs_dim=adapter.obs_dim,
        share_obs_dim=adapter.share_obs_dim,
        target_feature_dim=(
            adapter.target_feature_dim
        ),
    )

    loaded_episode = (
        runner.load_checkpoint(
            checkpoint_path,
            load_optimizers=False,
        )
    )

    runner.set_evaluation_mode()

    logging.info(
        "Loaded checkpoint from episode %d",
        loaded_episode,
    )

    logging.info(
        "Playing with UnBARableAI team %d: "
        "num_agents=%d max_enemy_slots=%d "
        "obs_dim=%d device=%s",
        controlled_team_id,
        adapter.num_agents,
        adapter.max_enemy_slots,
        adapter.obs_dim,
        device,
    )

    try:
        logging.info(
            "Starting human-vs-AI match"
        )

        (
            obs_raw,
            reset_info,
        ) = environment.reset()

        current_team_id = int(
            reset_info["current_team_id"]
        )

        if (
            current_team_id
            != controlled_team_id
        ):
            raise RuntimeError(
                "Environment returned the wrong "
                "UnBARableAI team at reset: "
                f"expected={controlled_team_id}, "
                f"received={current_team_id}."
            )

        adapter.reset_episode(
            obs_raw
        )

        prepared = adapter.prepare(
            obs_raw=obs_raw,
        )

        terminated = False
        truncated = False
        step_count = 0

        final_info: dict[
            str,
            Any,
        ] = reset_info


        human_damage_dealt = 0.0
        human_damage_taken = 0.0

        while not (
            terminated or truncated
        ):
            policy_step = runner.act(
                prepared
            )

            bar_actions = (
                runner.create_bar_actions(
                    policy_step,
                    prepared,
                    team_id=current_team_id,
                )
            )

            (
                next_obs_raw,
                reward,
                terminated,
                truncated,
                step_info,
            ) = environment.step(
                bar_actions
            )

            reward_info = step_info.get(
                "reward_info",
                {},
            )

            if isinstance(
                reward_info,
                dict,
            ):
                # reward_info ist aus Sicht der KI:
                # own_damage_taken = Schaden des Menschen an der KI
                human_damage_dealt += float(
                    reward_info.get(
                        "own_damage_taken",
                        0.0,
                    )
                )

                # enemy_damage_done = Schaden der KI am Menschen
                human_damage_taken += float(
                    reward_info.get(
                        "enemy_damage_done",
                        0.0,
                    )
                )

            step_count += 1
            final_info = step_info

            logging.debug(
                "step=%d team_id=%d reward=%s "
                "terminated=%s truncated=%s",
                step_count,
                current_team_id,
                reward,
                terminated,
                truncated,
            )

            if (
                terminated
                or truncated
            ):
                break

            if not isinstance(
                next_obs_raw,
                dict,
            ):
                raise RuntimeError(
                    "Environment returned no valid "
                    "observation while the match "
                    "is still running."
                )

            current_team_id = int(
                step_info[
                    "current_team_id"
                ]
            )

            if (
                current_team_id
                != controlled_team_id
            ):
                raise RuntimeError(
                    "Environment switched to an "
                    "unexpected UnBARableAI team: "
                    f"expected="
                    f"{controlled_team_id}, "
                    f"received="
                    f"{current_team_id}."
                )

            prepared = adapter.prepare(
                obs_raw=next_obs_raw,
            )

        logging.info(
            "Match finished: steps=%d "
            "terminated=%s truncated=%s "
            "outcome=%s",
            step_count,
            terminated,
            truncated,
            final_info.get(
                "episode_outcome"
            ),
        )

        outcome = final_info.get(
            "episode_outcome"
        )

        final_reward_info = final_info.get(
            "reward_info",
            {},
        )

        human_won = False
        ai_won = False

        if (
            terminated
            and outcome
            == EpisodeOutcome.WON.value
        ):
            print(
                "You lost the match against "
                "the AI. Better luck next time!"
            )

            ai_won = True

        elif (
            terminated
            and outcome
            == EpisodeOutcome.LOST.value
        ):
            print(
                "Congratulations! You won "
                "the match against the AI!"
            )

            human_won = True

        elif truncated:
            print(
                "The match was truncated."
            )

        else:
            print(
                "The match ended without a "
                "recognized outcome."
            )

        if not isinstance(
            final_reward_info,
            dict,
        ):
            final_reward_info = {}

        final_ai_units = int(
            final_reward_info.get(
                "own_alive_count",
                0 if human_won else number_of_agents,
            )
        )

        final_human_units = int(
            final_reward_info.get(
                "enemy_alive_count",
                0 if ai_won else number_of_enemies,
            )
        )

        score, score_components = (
            calculate_human_score(
                human_won=human_won,
                truncated=truncated,
                initial_ai_units=(
                    number_of_agents
                ),
                initial_human_units=(
                    number_of_enemies
                ),
                final_ai_units=(
                    final_ai_units
                ),
                final_human_units=(
                    final_human_units
                ),
                human_damage_dealt=(
                    human_damage_dealt
                ),
                human_damage_taken=(
                    human_damage_taken
                ),
                steps=step_count,
            )
        )

        if human_won:
            human_result = "won"
        elif ai_won:
            human_result = "lost"
        elif truncated:
            human_result = "truncated"
        else:
            human_result = "unknown"

        leaderboard_entry = {
            "entry_id": uuid.uuid4().hex,
            "player_name": config["engine"]["human_player"].get("name", "human"),
            "score": score,
            "result": human_result,
            "steps": step_count,
            "human_units_initial": (
                number_of_enemies
            ),
            "human_units_alive": (
                final_human_units
            ),
            "ai_units_initial": (
                number_of_agents
            ),
            "ai_units_alive": (
                final_ai_units
            ),
            "ai_units_destroyed": max(
                0,
                number_of_agents
                - final_ai_units,
            ),
            "human_damage_dealt": round(
                human_damage_dealt,
                3,
            ),
            "human_damage_taken": round(
                human_damage_taken,
                3,
            ),
            "score_components": (
                score_components
            ),
            "model_name": config[
                "model_name"
            ],
            "model_episode": (
                loaded_episode
            ),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        leaderboard_path = (
            paths.experiment_directory
            / "leaderboard.json"
        )

        rank = write_leaderboard_entry(
            leaderboard_path=(
                leaderboard_path
            ),
            entry=leaderboard_entry,
        )

        print(
            f"Score: {score} points"
        )

        print(
            f"Leaderboard rank: {rank}"
        )

        print(
            "AI units destroyed: "
            f"{leaderboard_entry['ai_units_destroyed']}"
            f"/{number_of_agents}"
        )

        print(
            "Human units remaining: "
            f"{final_human_units}"
            f"/{number_of_enemies}"
        )

        print(
            "Human damage dealt/taken: "
            f"{human_damage_dealt:.1f}/"
            f"{human_damage_taken:.1f}"
        )

    except KeyboardInterrupt:
        logging.info(
            "Human-vs-AI match interrupted "
            "by user."
        )

    finally:
        environment.close()


if __name__ == "__main__":
    arguments = parse_arguments()

    main(
        run_name=arguments.run_name,
    )