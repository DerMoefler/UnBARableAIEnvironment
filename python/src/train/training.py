from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
import argparse
from dataclasses import dataclass

import numpy as np
import torch

from src.environment.environmentpool import EnvironmentPool
from src.train.curriculum import (
    CurriculumManager,
    CurriculumStage,
    write_stage_config,
)
from src.environment.startscript_builder import StartScriptConfig
from src.train.mappo.obs_r_mappo import (
    PreparedStep,
    RMAPPOObservationAdapter,
)
from src.train.mappo.policy_runner import (
    MAPPOPolicyRunner,
)
from src.train.mappo.r_mappo import R_MAPPO
from src.train.mappo.trainerargs import TrainerArgs
from src.train.rollout_buffer import RolloutBuffer


logger = logging.getLogger(__name__)



EXPERIMENTS_DIRECTORY = Path(
    "./experiments"
)

# Derived config used by the environments while a curriculum is active.
# It lives next to config.json so environment logs land in the same folder.
CURRICULUM_STAGE_CONFIG_NAME = "config.curriculum.json"
CURRICULUM_STATE_NAME = "curriculum_state.json"


@dataclass(frozen=True)
class ExperimentPaths:
    run_name: str
    experiment_directory: Path
    config_path: Path
    run_directory: Path

# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an R-MAPPO policy for one "
            "configured BAR experiment."
        )
    )

    parser.add_argument(
        "run_name",
        help=(
            "Name of the experiment folder below "
            "src/train/experiments, for example "
            "'3v3Test'."
        ),
    )

    return parser.parse_args()

def resolve_experiment_paths(
    run_name: str,
) -> ExperimentPaths:
    normalized_run_name = (
        run_name.strip()
    )

    if not normalized_run_name:
        raise ValueError(
            "run_name must not be empty."
        )

    run_name_path = Path(
        normalized_run_name
    )

    if (
        run_name_path.name
        != normalized_run_name
    ):
        raise ValueError(
            "run_name must be a folder name "
            "without path components: "
            f"{run_name!r}."
        )

    if normalized_run_name in {
        ".",
        "..",
    }:
        raise ValueError(
            "run_name must identify an experiment "
            "folder."
        )

    experiment_directory = (
        EXPERIMENTS_DIRECTORY
        / normalized_run_name
    )

    if not experiment_directory.is_dir():
        raise FileNotFoundError(
            "Experiment directory not found: "
            f"{experiment_directory}"
        )

    config_path = (
        experiment_directory
        / "config.json"
    )

    if not config_path.is_file():
        raise FileNotFoundError(
            "Experiment configuration not found: "
            f"{config_path}"
        )

    return ExperimentPaths(
        run_name=normalized_run_name,
        experiment_directory=(
            experiment_directory
        ),
        config_path=config_path,
        run_directory=(
            experiment_directory
            / "run"
        ),
    )

def _make_rnn_state_arrays(
    num_agents: int,
    recurrent_n: int = 1,
    hidden_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create placeholder actor and critic RNN states.

    The current policy is feed-forward. These zero arrays only satisfy
    the replay-buffer and MAPPO interfaces.
    """
    rnn_shape = (
        num_agents,
        recurrent_n,
        hidden_size,
    )

    return (
        np.zeros(
            rnn_shape,
            dtype=np.float32,
        ),
        np.zeros(
            rnn_shape,
            dtype=np.float32,
        ),
    )

def _create_episode_buffers(
    adapters: dict[int, RMAPPOObservationAdapter],
    *,
    buffer_size: int,
    device: torch.device,
) -> dict[int, RolloutBuffer]:
    """
    Create one independent rollout buffer per trainable team for
    a single episode.

    A new set of buffers is required for every episode so that
    rewards, returns, masks and GAE never cross episode boundaries.
    """
    buffers: dict[int, RolloutBuffer] = {}

    for team_id, adapter in adapters.items():
        buffers[team_id] = RolloutBuffer(
            num_agents=adapter.num_agents,
            obs_shape=(adapter.obs_dim,),
            action_shape=(2,),
            buffer_size=buffer_size,
            device=device,
            action_dim=adapter.action_dim,
            share_obs_shape=(
                adapter.share_obs_dim,
            ),
        )

    return buffers


def _episode_metrics(
    info: dict[str, Any],
) -> dict[str, Any]:
    outcome = info.get(
        "episode_outcome"
    )

    reward_info = info.get(
        "reward_info",
        {},
    )

    if not isinstance(
        reward_info,
        dict,
    ):
        reward_info = {}

    return {
        "won": outcome == "won",
        "lost": outcome == "lost",
        "own_alive_count": (
            info.get(
                "own_alive_count"
            )
            if info.get(
                "own_alive_count"
            ) is not None
            else reward_info.get(
                "own_alive_count"
            )
        ),
        "enemy_alive_count": (
            info.get(
                "enemy_alive_count"
            )
            if info.get(
                "enemy_alive_count"
            ) is not None
            else reward_info.get(
                "enemy_alive_count"
            )
        ),
        "own_health_sum": float(
            reward_info.get(
                "own_health_sum",
                0.0,
            )
        ),
        "enemy_health_sum": float(
            reward_info.get(
                "enemy_health_sum",
                0.0,
            )
        ),
        "enemy_damage_done": float(
            reward_info.get(
                "enemy_damage_done",
                0.0,
            )
        ),
        "own_damage_taken": float(
            reward_info.get(
                "own_damage_taken",
                0.0,
            )
        ),
        "enemy_kills": int(
            reward_info.get(
                "enemy_kills",
                0,
            )
        ),
        "own_deaths": int(
            reward_info.get(
                "own_deaths",
                0,
            )
        ),
        "info_keys": sorted(
            info.keys()
        ),
    }

# ---------------------------------------------------------------------------
# Curriculum helpers
# ---------------------------------------------------------------------------


def _verify_stage_environment(
    environment: Any,
    stage: CurriculumStage,
) -> None:
    """
    Fail loudly if the engine did not pick up the stage's unit counts.

    Without this check a mis-wired stage config would silently train on the
    wrong difficulty.
    """
    startscript = environment.startscript_config

    actual = (
        int(startscript.number_of_agents),
        int(startscript.number_of_enemies),
    )
    expected = (
        stage.own_count,
        stage.enemy_count,
    )

    if actual != expected:
        raise RuntimeError(
            "Environment does not match the curriculum stage "
            f"'{stage.name}': (own, enemy) expected={expected}, "
            f"actual={actual}. Check that StartScriptConfig derives its "
            "unit counts from engine.units of the stage config."
        )


def _switch_curriculum_stage(
    *,
    pool: EnvironmentPool,
    config: dict[str, Any],
    stage: CurriculumStage,
    experiment_directory: Path,
) -> EnvironmentPool:
    """Close the running engines and start new ones for ``stage``."""
    logger.info(
        "Curriculum: restarting environments for stage '%s' "
        "(own=%d, enemy=%d)",
        stage.name,
        stage.own_count,
        stage.enemy_count,
    )

    pool.close_environements()

    stage_config_path = write_stage_config(
        config,
        stage,
        experiment_directory / CURRICULUM_STAGE_CONFIG_NAME,
    )

    new_pool = EnvironmentPool(stage_config_path)
    new_pool.initialize_environements()

    if not new_pool.environments:
        raise RuntimeError(
            "EnvironmentPool contains no environments after "
            "switching the curriculum stage."
        )

    _verify_stage_environment(
        new_pool.environments[0],
        stage,
    )

    return new_pool


# ---------------------------------------------------------------------------
# Configuration and logging
# ---------------------------------------------------------------------------


def load_training_config(
    path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as config_file:
        config = json.load(config_file)

    if not isinstance(config, dict):
        raise ValueError(
            "Training configuration must be a JSON object."
        )

    training_config = config.get("training")

    if not isinstance(training_config, dict):
        raise ValueError(
            "Training configuration must contain a "
            "'training' JSON object."
        )

    mappo_config = training_config.get("mappo")

    if not isinstance(mappo_config, dict):
        raise ValueError(
            "'training.mappo' must be a JSON object."
        )

    return config, training_config, mappo_config


def configure_logging(
    config: dict[str, Any],
    timestamp: str,
    *,
    experiment_directory: Path,
) -> None:
    logging_config = config.get(
        "logging",
        {},
    )

    if not isinstance(
        logging_config,
        dict,
    ):
        raise ValueError(
            "'logging' must be a JSON object."
        )

    level_name = str(
        logging_config.get(
            "level",
            "INFO",
        )
    ).upper()

    level = getattr(
        logging,
        level_name,
        None,
    )

    if not isinstance(level, int):
        raise ValueError(
            f"Invalid logging level: "
            f"{level_name!r}"
        )

    experiment_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        experiment_directory
        / f"Training_{timestamp}.log"
    )

    logging.basicConfig(
        filename=log_path,
        filemode="w",
        encoding="utf-8",
        format=(
            "%(asctime)s - %(levelname)s - "
            "%(name)s - %(filename)s:%(lineno)d - "
            "%(funcName)s - %(message)s"
        ),
        level=level,
        force=True,
    )

    module_levels = logging_config.get(
        "modules",
        {},
    )

    if not isinstance(
        module_levels,
        dict,
    ):
        raise ValueError(
            "'logging.modules' must be "
            "a JSON object."
        )

    for (
        module_name,
        module_level_name,
    ) in module_levels.items():
        normalized_level_name = str(
            module_level_name
        ).upper()

        module_level = getattr(
            logging,
            normalized_level_name,
            None,
        )

        if not isinstance(
            module_level,
            int,
        ):
            raise ValueError(
                "Invalid logging level "
                f"{module_level_name!r} for "
                f"module {module_name!r}."
            )

        logging.getLogger(
            module_name
        ).setLevel(
            module_level
        )


def _select_device(
    config: dict[str, Any],
) -> torch.device:
    device_config = config["device"]

    if device_config == "auto":
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = torch.device(
            device_config
        )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA was configured, but CUDA "
            "is unavailable."
        )

    return device


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def _save_checkpoint(
    policy: Any,
    adapter: RMAPPOObservationAdapter,
    episode: int,
    model_dir: Path,
    *,
    model_name: str,
) -> Path:
    """
    Save policy, target scorer, critic, optimizers and reconstruction
    metadata atomically.
    """
    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "format_version": 2,
        "episode": int(episode),
        "obs_dim": int(adapter.obs_dim),
        "share_obs_dim": int(adapter.share_obs_dim),
        "unit_def_ids": list(adapter.unit_def_ids),
        "health_scale": float(adapter.health_scale),
        "action_dim": int(
            adapter.action_dim
        ),
        "max_enemy_slots": int(
            adapter.max_enemy_slots
        ),
        "target_feature_dim": int(
            adapter.target_feature_dim
        ),
        "position_scale": float(
            adapter.position_scale
        ),
        "actor_state_dict": (
            policy.actor.state_dict()
        ),
        "target_scorer_state_dict": (
            policy.target_scorer.state_dict()
        ),
        "critic_state_dict": (
            policy.critic.state_dict()
        ),
        "actor_optimizer_state_dict": (
            policy.actor_optimizer.state_dict()
            if hasattr(
                policy,
                "actor_optimizer",
            )
            else None
        ),
        "critic_optimizer_state_dict": (
            policy.critic_optimizer.state_dict()
            if hasattr(
                policy,
                "critic_optimizer",
            )
            else None
        ),
    }

    model_path = Path(
        model_name
    )

    if model_path.name != model_name:
        raise ValueError(
            "model_name must be a file name without "
            f"directories, got {model_name!r}."
        )

    if not model_path.suffix:
        raise ValueError(
            "model_name must have a file extension, "
            f"got {model_name!r}."
        )

    latest_path = (
        model_dir
        / model_path.name
    )

    episode_path = (
        model_dir
        / (
            f"{model_path.stem}"
            f"_episode_{episode:04d}"
            f"{model_path.suffix}"
        )
    )

    temporary_episode_path = (
        episode_path.with_suffix(
            episode_path.suffix + ".tmp"
        )
    )

    torch.save(
        checkpoint,
        temporary_episode_path,
    )

    temporary_episode_path.replace(
        episode_path
    )

    temporary_latest_path = (
        latest_path.with_suffix(
            latest_path.suffix + ".tmp"
        )
    )

    torch.save(
        checkpoint,
        temporary_latest_path,
    )

    temporary_latest_path.replace(
        latest_path
    )

    return episode_path



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(
    run_name: str,
) -> None:
    paths = resolve_experiment_paths(
        run_name
    )

    (
        config,
        training_config,
        mappo_config,
    ) = load_training_config(
        paths.config_path
    )


    config, training_config, mappo_config = load_training_config(
        paths.config_path
    )

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    configure_logging(
        config=config,
        timestamp=timestamp,
        experiment_directory=(
            paths.experiment_directory
        ),
    )

    logger.info("Starting training")

    device = _select_device(config)

    device_description = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU"
    )

    logger.info(
        "Using device: %s",
        device_description,
    )

    run_directory = (
        paths.run_directory
    )

    run_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_name = config.get(
        "model_name"
    )

    if (
        not isinstance(model_name, str)
        or not model_name.strip()
    ):
        raise ValueError(
            "'model_name' must be a non-empty string."
        )

    model_name = model_name.strip()

    if Path(model_name).name != model_name:
        raise ValueError(
            "'model_name' must contain only a file name, "
            f"not a directory: {model_name!r}."
        )

    logger.info(
        "run_name=%s",
        paths.run_name,
    )

    logger.info(
        "config_path=%s",
        paths.config_path,
    )
    logger.info(
        "run_directory=%s",
        paths.run_directory,
    )

    success = False

    curriculum = CurriculumManager.from_config(config)
    curriculum_state_path = run_directory / CURRICULUM_STATE_NAME
    environment_config_path = paths.config_path

    if curriculum is not None:
        if bool(training_config.get("continue_training", False)):
            curriculum.load_state(curriculum_state_path)

        logger.info(
            "Curriculum enabled with stages %s",
            [stage.name for stage in curriculum.stages],
        )
        logger.info(
            "Curriculum: %s",
            curriculum.describe(),
        )

        environment_config_path = write_stage_config(
            config,
            curriculum.current_stage,
            paths.experiment_directory
            / CURRICULUM_STAGE_CONFIG_NAME,
        )

    pool = EnvironmentPool(
        environment_config_path
    )

    try:

        # ---------------------------------------------------------------
        # Environment pool
        # ---------------------------------------------------------------

        logger.info(
            "Creating EnvironmentPool"
        )

        pool.initialize_environements()

        if not pool.environments:
            raise RuntimeError(
                "EnvironmentPool contains "
                "no environments."
            )

        logger.info(
            "EnvironmentPool created with "
            "%d environment(s)",
            len(pool.environments),
        )

        # Aktuell wird nur die erste Umgebung verwendet.
        environment = pool.environments[0]

        if curriculum is not None:
            _verify_stage_environment(
                environment,
                curriculum.current_stage,
            )

        unbarable_ai_team_ids = (
            environment.unbarable_ai_team_ids
        )

        if not unbarable_ai_team_ids:
            raise RuntimeError(
                "Environment contains no "
                "UnBARableAI team IDs."
            )

        # ---------------------------------------------------------------
        # Observation adapters and policy
        # ---------------------------------------------------------------

        reference_team_id = unbarable_ai_team_ids[0]

        number_of_agents = (
            environment.startscript_config.number_of_agents
        )

        number_of_enemies = (
            environment.startscript_config.number_of_enemies
        )

        if curriculum is not None:
            # Network input sizes must not depend on the current stage.
            number_of_agents = curriculum.target_stage.own_count
            number_of_enemies = curriculum.target_stage.enemy_count

        initial_episode: tuple[
            dict[str, Any],
            dict[str, Any],
        ] | None = None
        adapter_config = config.get("adapter")
        if not isinstance(adapter_config, dict):
            raise ValueError(
                "Configuration must contain an 'adapter' object."
            )

        if not adapter_config.get("unit_def_ids", []):
            initial_observation, initial_step_info = (
                environment.reset()
            )
            if not isinstance(initial_observation, dict):
                raise TypeError(
                    "BAR_Environment.reset() must return the observation "
                    "as a dictionary, got "
                    f"{type(initial_observation).__name__}."
                )
            if not isinstance(initial_step_info, dict):
                raise TypeError(
                    "BAR_Environment.reset() must return info as a dictionary, "
                    f"got {type(initial_step_info).__name__}."
                )

            engine_unit_def_ids = initial_step_info.get(
                "unit_def_ids"
            )
            if (
                not isinstance(engine_unit_def_ids, (list, tuple))
                or not engine_unit_def_ids
            ):
                raise ValueError(
                    "The initial engine info must include the configured "
                    "unit_def_ids for both teams."
                )

            detected_unit_def_ids = tuple(
                sorted(
                    set(
                        RMAPPOObservationAdapter.discover_unit_def_ids(
                            initial_observation
                        )
                    )
                    | {
                        int(unit_def_id)
                        for unit_def_id in engine_unit_def_ids
                    }
                )
            )
            adapter_config["unit_def_ids"] = list(
                detected_unit_def_ids
            )
            initial_episode = (
                initial_observation,
                initial_step_info,
            )
            logger.info(
                "Auto-discovered unit_def_ids from configured rosters and "
                "initial observation: %s",
                detected_unit_def_ids,
            )

        shared_max_enemy_slots = max(
            number_of_agents,
            number_of_enemies,
        )
        shared_max_ally_slots = (
            shared_max_enemy_slots - 1
        )

        adapters: dict[
            int,
            RMAPPOObservationAdapter,
        ] = {}

        for team_id in unbarable_ai_team_ids:
            if team_id == reference_team_id:
                num_agents = number_of_agents
            else:
                num_agents = number_of_enemies

            adapters[team_id] = (
                RMAPPOObservationAdapter.from_config(
                    config,
                    team_id=team_id,
                    num_agents=num_agents,
                    max_enemy_slots=shared_max_enemy_slots,
                    max_ally_slots=shared_max_ally_slots,
                )
            )


        reference_adapter = adapters[
            reference_team_id
        ]

        for team_id, adapter in adapters.items():

            if (
                adapter.obs_dim
                != reference_adapter.obs_dim
            ):
                raise ValueError(
                    "All UnBARableAI teams must use "
                    "the same observation dimension: "
                    f"team_id={team_id}, "
                    f"obs_dim={adapter.obs_dim}, "
                    f"expected="
                    f"{reference_adapter.obs_dim}."
                )

            if (
                adapter.action_dim
                != reference_adapter.action_dim
            ):
                raise ValueError(
                    "All UnBARableAI teams must use "
                    "the same action dimension: "
                    f"team_id={team_id}, "
                    f"action_dim={adapter.action_dim}, "
                    f"expected="
                    f"{reference_adapter.action_dim}."
                )

            if (
                adapter.target_feature_dim
                != reference_adapter.target_feature_dim
            ):
                raise ValueError(
                    "All UnBARableAI teams must use "
                    "the same target feature dimension: "
                    f"team_id={team_id}, "
                    f"target_feature_dim="
                    f"{adapter.target_feature_dim}, "
                    f"expected="
                    f"{reference_adapter.target_feature_dim}."
                )
            if (
                adapter.share_obs_dim
                != reference_adapter.share_obs_dim
            ):
                raise ValueError(
                    "All UnBARableAI teams must use "
                    "the same shared observation dimension: "
                    f"team_id={team_id}, "
                    f"share_obs_dim={adapter.share_obs_dim}, "
                    f"expected="
                    f"{reference_adapter.share_obs_dim}."
                )

        runner = MAPPOPolicyRunner.from_config(
            config,
            device,
            obs_dim=reference_adapter.obs_dim,
            target_feature_dim=reference_adapter.target_feature_dim,
            share_obs_dim=reference_adapter.share_obs_dim,
        )

        policy = runner.policy

        for team_id, adapter in adapters.items():
            logger.info(
                "Created observation adapter: "
                "team_id=%d obs_dim=%d "
                "target_feature_dim=%d "
                "max_enemy_slots=%d "
                "max_ally_slots=%d",
                team_id,
                adapter.obs_dim,
                adapter.target_feature_dim,
                adapter.max_enemy_slots,
                adapter.max_ally_slots,
            )

        logger.info(
            "Created policy runner: "
            "obs_dim=%d actions=%d",
            reference_adapter.obs_dim,
            reference_adapter.action_dim,
        )

        logger.info(
            "Critic input: share_obs_dim=%d",
            reference_adapter.share_obs_dim,
        )

        # ---------------------------------------------------------------
        # Configuration validation
        # ---------------------------------------------------------------

        maximum_steps = int(
            training_config["maximum_steps"]
        )
        buffer_size = int(
            training_config["buffer_size"]
        )

        episodes_per_update = int(
            training_config.get(
                "episodes_per_update",
                1,
            )
        )

        if episodes_per_update <= 0:
            raise ValueError(
                "episodes_per_update must be greater than 0: "
                f"episodes_per_update={episodes_per_update}."
            )

        logger.info(
            "PPO rollout configuration: "
            "episodes_per_update=%d",
            episodes_per_update,
        )

        if maximum_steps <= 0:
            raise ValueError(
                "maximum_steps must be greater "
                "than 0."
            )

        if buffer_size < maximum_steps:
            raise ValueError(
                "buffer_size must be at least as "
                "large as maximum_steps: "
                f"buffer_size={buffer_size}, "
                f"maximum_steps={maximum_steps}."
            )

        continue_training = training_config.get(
            "continue_training"
        )

        if not isinstance(
            continue_training,
            bool,
        ):
            raise ValueError(
                "'continue_training' must be "
                "a boolean."
            )

        # ---------------------------------------------------------------
        # Optional checkpoint loading
        # ---------------------------------------------------------------

        start_episode = 0

        if continue_training:
            checkpoint_path = (
                run_directory
                / model_name
            )

            start_episode = (
                runner.load_checkpoint(
                    checkpoint_path,
                    load_optimizers=True,
                )
            )

            logger.info(
                "Resumed training from %s "
                "at episode %d",
                checkpoint_path,
                start_episode,
            )

        legacy_learning_rate = float(
            mappo_config.get(
                "learning_rate",
                1e-4,
            )
        )
        actor_learning_rate = float(
            mappo_config.get(
                "actor_lr",
                legacy_learning_rate,
            )
        )
        critic_learning_rate = float(
            mappo_config.get(
                "critic_lr",
                legacy_learning_rate,
            )
        )

        for optimizer, learning_rate in (
            (
                policy.actor_optimizer,
                actor_learning_rate,
            ),
            (
                policy.critic_optimizer,
                critic_learning_rate,
            ),
        ):
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate

        logger.info(
            "Learning rate: actor=%g, critic=%g",
            actor_learning_rate,
            critic_learning_rate,
        )

        # ---------------------------------------------------------------
        # Buffers and trainer
        # ---------------------------------------------------------------

        pending_update_buffers: list[
            RolloutBuffer
        ] = []

        episodes_in_current_update = 0

        logger.info(
            "Configured episode rollout buffers: "
            "capacity=%d episodes_per_update=%d",
            buffer_size,
            episodes_per_update,
        )

        trainer_args = TrainerArgs()
        trainer_args.num_mini_batch = int(
            training_config["mini_batch"]
        )
        trainer_args.ppo_epoch = int(
            training_config.get(
                "ppo_epoch",
                5,
            )
        )

        trainer = R_MAPPO(
            trainer_args,
            policy,
            device=device,
        )

        recurrent_n = 1
        hidden_size = 1

        final_episode = (
            start_episode
            + int(training_config["episodes"])
        )

        # ---------------------------------------------------------------
        # Episode loop
        # ---------------------------------------------------------------

        for episode in range(
            start_episode,
            final_episode,
        ):
            episode_number = episode + 1

            buffers = _create_episode_buffers(
                adapters,
                buffer_size=buffer_size,
                device=device,
            )

            logger.info(
                "Starting episode %d of %d",
                episode_number,
                final_episode,
            )

            # -----------------------------------------------------------
            # Reset
            # -----------------------------------------------------------

            if initial_episode is None:
                obs_raw, step_info = environment.reset()
            else:
                obs_raw, step_info = initial_episode
                initial_episode = None

            if not isinstance(obs_raw, dict):
                raise TypeError(
                    "BAR_Environment.reset() must return the observation "
                    f"as a dictionary, got {type(obs_raw).__name__}."
                )

            if not isinstance(step_info, dict):
                raise TypeError(
                    "BAR_Environment.reset() must return info as a dictionary, "
                    f"got {type(step_info).__name__}."
                )

            if "current_team_id" not in step_info:
                raise KeyError(
                    "BAR_Environment.reset() info does not contain "
                    "'current_team_id'."
                )

            current_team_id = int(
                step_info["current_team_id"]
            )

            if current_team_id not in adapters:
                raise ValueError(
                    "Environment returned an unknown team ID: "
                    f"current_team_id={current_team_id}, "
                    f"available_team_ids={sorted(adapters)}."
                )

            current_adapter = adapters[current_team_id]
            current_adapter.reset_episode(obs_raw)

            prepared_by_team: dict[int, PreparedStep] = {
                current_team_id: current_adapter.prepare(
                    obs_raw=obs_raw,
                )
            }

            pending_transitions: dict[
                int,
                dict[str, Any] | None,
            ] = {
                team_id: None
                for team_id in unbarable_ai_team_ids
            }

            logger.debug(
                "Episode %d initial team=%d stable unit slots=%s",
                episode_number,
                current_team_id,
                current_adapter.agent_unit_ids,
            )

            episode_reward = 0.0

            episode_rewards_by_team = {
                team_id: 0.0
                for team_id in environment.unbarable_ai_team_ids
            }

            done = False
            terminated = False
            truncated = False
            step_count = 0

            action_counts_by_team = {
                team_id: np.zeros(
                    adapters[team_id].action_dim,
                    dtype=np.int64,
                )
                for team_id in environment.unbarable_ai_team_ids
            }

            action_trace_by_team: dict[
                int,
                list[list[int]],
            ] = {
                team_id: []
                for team_id in environment.unbarable_ai_team_ids
            }

            episode_won_by_team = {
                team_id: False
                for team_id in environment.unbarable_ai_team_ids
            }

            episode_lost_by_team = {
                team_id: False
                for team_id in environment.unbarable_ai_team_ids
            }

            final_ally_alive_by_team: dict[
                int,
                int | None,
            ] = {
                team_id: None
                for team_id in environment.unbarable_ai_team_ids
            }

            final_enemy_alive_by_team: dict[
                int,
                int | None,
            ] = {
                team_id: None
                for team_id in environment.unbarable_ai_team_ids
            }

            enemy_damage_done_by_team = {
                team_id: 0.0
                for team_id in environment.unbarable_ai_team_ids
            }

            own_damage_taken_by_team = {
                team_id: 0.0
                for team_id in environment.unbarable_ai_team_ids
            }

            last_info_keys: list[str] = []

            final_step_info: dict[
                str,
                Any,
            ] = {}

            rnn_states_by_team: dict[
                int,
                np.ndarray,
            ] = {}

            rnn_states_critic_by_team: dict[
                int,
                np.ndarray,
            ] = {}

            for team_id in environment.unbarable_ai_team_ids:
                (
                    rnn_states_by_team[team_id],
                    rnn_states_critic_by_team[team_id],
                ) = _make_rnn_state_arrays(
                    adapters[team_id].num_agents,
                    recurrent_n=recurrent_n,
                    hidden_size=hidden_size,
                )

            trainer.prep_rollout()
            runner.set_evaluation_mode()

            # -----------------------------------------------------------
            # Step loop
            # -----------------------------------------------------------

            initialized_teams: set[int] = {
                current_team_id
            }

            maximum_turns = (
                maximum_steps
                * len(unbarable_ai_team_ids)
            )

            while not done:
                if step_count > maximum_turns + 1:
                    raise RuntimeError(
                        "Environment exceeded the expected number "
                        "of player turns without terminating or truncating: "
                        f"episode={episode_number}, "
                        f"player_turns={step_count}, "
                        f"maximum_turns={maximum_turns}, "
                        f"maximum_episode_steps={maximum_steps}."
                    )

                if "current_team_id" not in step_info:
                    raise KeyError(
                        "Environment info does not contain "
                        "'current_team_id'."
                    )

                acting_team_id = int(
                    step_info["current_team_id"]
                )

                if acting_team_id not in adapters:
                    raise ValueError(
                        "Environment selected an unknown acting team: "
                        f"acting_team_id={acting_team_id}, "
                        f"available_team_ids={sorted(adapters)}."
                    )

                if acting_team_id not in prepared_by_team:
                    raise RuntimeError(
                        "No prepared observation exists for the current team: "
                        f"acting_team_id={acting_team_id}."
                    )

                adapter = adapters[acting_team_id]

                prepared = prepared_by_team[
                    acting_team_id
                ]

                rnn_states = rnn_states_by_team[
                    acting_team_id
                ]

                rnn_states_critic = (
                    rnn_states_critic_by_team[
                        acting_team_id
                    ]
                )

                action_counts = action_counts_by_team[
                    acting_team_id
                ]

                # -------------------------------------------------------
                # Policy inference
                # -------------------------------------------------------

                policy_step = runner.act(
                    prepared
                )

                if device.type == "cuda":
                    torch.cuda.synchronize(
                        device
                    )

                action_types = [
                    int(action)
                    for action
                    in policy_step.actions[:, 0]
                ]

                action_trace_by_team[
                    acting_team_id
                ].append(
                    action_types
                )

                for row, action_type in enumerate(
                    action_types
                ):
                    if (
                        prepared.active_mask[
                            row,
                            0,
                        ]
                        <= 0.0
                    ):
                        continue

                    if (
                        0
                        <= action_type
                        < adapter.action_dim
                    ):
                        action_counts[action_type] += 1
                    else:
                        logger.warning(
                            "Sampled invalid action %d for team %d; "
                            "expected range [0, %d]",
                            action_type,
                            acting_team_id,
                            adapter.action_dim - 1,
                        )

                if (
                    pending_transitions[
                        acting_team_id
                    ]
                    is not None
                ):
                    raise RuntimeError(
                        "A pending transition already exists "
                        "for the acting team: "
                        f"team_id={acting_team_id}."
                    )

                pending_transitions[
                    acting_team_id
                ] = {
                    "prepared": prepared,
                    "policy_step": policy_step,
                    "rnn_states": (
                        rnn_states.copy()
                    ),
                    "rnn_states_critic": (
                        rnn_states_critic.copy()
                    ),
                }

                # -------------------------------------------------------
                # Convert policy output to BAR actions
                # -------------------------------------------------------

                bar_actions = runner.create_bar_actions(
                    policy_step,
                    prepared,
                    team_id=acting_team_id,
                )

                # -------------------------------------------------------
                # Environment step
                # -------------------------------------------------------

                (
                    next_obs_raw,
                    reward,
                    terminated,
                    truncated,
                    next_step_info,
                ) = environment.step(
                    bar_actions
                )

                if not isinstance(terminated, bool):
                    raise TypeError(
                        "BAR_Environment.step() must return terminated as bool, "
                        f"got {type(terminated).__name__}."
                    )

                if not isinstance(truncated, bool):
                    raise TypeError(
                        "BAR_Environment.step() must return truncated as bool, "
                        f"got {type(truncated).__name__}."
                    )

                if terminated and truncated:
                    raise RuntimeError(
                        "BAR_Environment.step() returned terminated=True and "
                        "truncated=True simultaneously."
                    )

                if not isinstance(next_step_info, dict):
                    raise TypeError(
                        "BAR_Environment.step() must return info as a dictionary, "
                        f"got {type(next_step_info).__name__}."
                    )

                if not isinstance(next_obs_raw, dict):
                    raise TypeError(
                        "BAR_Environment.step() must return the observation "
                        f"as a dictionary, got {type(next_obs_raw).__name__}."
                    )

                if (
                    "acting_team_id" in next_step_info
                    and int(
                        next_step_info["acting_team_id"]
                    ) != acting_team_id
                ):
                    raise RuntimeError(
                        "Environment returned information for the wrong "
                        "acting team: "
                        f"expected={acting_team_id}, "
                        f"received={next_step_info['acting_team_id']}."
                    )

                reward_team_id = int(
                    next_step_info["reward_team_id"]
                )

                if reward_team_id not in adapters:
                    raise RuntimeError(
                        "Environment returned a reward for an unknown team: "
                        f"reward_team_id={reward_team_id}, "
                        f"available_team_ids={sorted(adapters)}."
                    )

                reward_adapter = adapters[
                    reward_team_id
                ]

                if reward_team_id not in initialized_teams:
                    reward_adapter.reset_episode(
                        next_obs_raw
                    )

                    initialized_teams.add(
                        reward_team_id
                    )

                    logger.debug(
                        "Episode %d initialized team=%d "
                        "stable unit slots=%s",
                        episode_number,
                        reward_team_id,
                        reward_adapter.agent_unit_ids,
                    )

                next_prepared = reward_adapter.prepare(
                    obs_raw=next_obs_raw,
                )

                if terminated:
                    continuation_masks = np.zeros(
                        (
                            reward_adapter.num_agents,
                            1,
                        ),
                        dtype=np.float32,
                    )
                else:
                    continuation_masks = np.asarray(
                        next_prepared.active_mask,
                        dtype=np.float32,
                    ).copy()

                prepared_by_team[
                    reward_team_id
                ] = next_prepared

                returned_current_team_id = int(
                    next_step_info["current_team_id"]
                )

                if returned_current_team_id != reward_team_id:
                    raise RuntimeError(
                        "Environment returned inconsistent team IDs: "
                        f"current_team_id={returned_current_team_id}, "
                        f"reward_team_id={reward_team_id}."
                    )


                pending = pending_transitions[
                    reward_team_id
                ]

                if pending is not None:
                    reward_array = (
                        reward_adapter.prepare_reward(
                            reward
                        )
                    )

                    masks = np.ones(
                        (
                            reward_adapter.num_agents,
                            1,
                        ),
                        dtype=np.float32,
                    )

                    if terminated:
                        masks[:] = 0.0

                    buffers[
                        reward_team_id
                    ].insert(
                        share_obs=(
                            pending["prepared"].share_obs
                        ),
                        obs=(
                            pending["prepared"].obs
                        ),
                        rnn_states=(
                            pending["rnn_states"]
                        ),
                        rnn_states_critic=(
                            pending["rnn_states_critic"]
                        ),
                        actions=(
                            pending["policy_step"].actions
                        ),
                        action_log_probs=(
                            pending[
                                "policy_step"
                            ].action_log_probs
                        ),
                        value_preds=(
                            pending[
                                "policy_step"
                            ].value_predictions
                        ),
                        rewards=reward_array,
                        masks=continuation_masks,
                        active_masks=(
                            pending[
                                "prepared"
                            ].active_mask.copy()
                        ),
                        available_actions=(
                            pending[
                                "prepared"
                            ].available_actions
                        ),
                        candidate_target_features=(
                            pending[
                                "prepared"
                            ].target_features
                        ),
                        candidate_target_mask=(
                            pending[
                                "prepared"
                            ].target_mask
                        ),
                    )

                    step_reward = float(
                        reward_array.mean()
                    )

                    episode_reward += step_reward

                    episode_rewards_by_team[
                        reward_team_id
                    ] += step_reward

                    pending_transitions[
                        reward_team_id
                    ] = None

                done = bool(
                    terminated or truncated
                )

                final_step_info = next_step_info

                # -------------------------------------------------------
                # Episode metrics for the reward/current team
                # -------------------------------------------------------

                metrics = _episode_metrics(
                    next_step_info
                )

                episode_won_by_team[reward_team_id] = (
                    episode_won_by_team[reward_team_id]
                    or metrics["won"]
                )

                episode_lost_by_team[reward_team_id] = (
                    episode_lost_by_team[reward_team_id]
                    or metrics["lost"]
                )

                if metrics["own_alive_count"] is not None:
                    final_ally_alive_by_team[
                        reward_team_id
                    ] = metrics["own_alive_count"]

                if metrics["enemy_alive_count"] is not None:
                    final_enemy_alive_by_team[
                        reward_team_id
                    ] = metrics["enemy_alive_count"]

                enemy_damage_done_by_team[
                    reward_team_id
                ] += metrics["enemy_damage_done"]

                own_damage_taken_by_team[
                    reward_team_id
                ] += metrics["own_damage_taken"]

                last_info_keys = metrics[
                    "info_keys"
                ]

                step_count += 1

                # -------------------------------------------------------
                # Episode end
                # -------------------------------------------------------

                if done:
                    for team_id in environment.unbarable_ai_team_ids:
                        rnn_states_by_team[
                            team_id
                        ][:] = 0.0

                        rnn_states_critic_by_team[
                            team_id
                        ][:] = 0.0

                    step_info = next_step_info
                    break

                # -------------------------------------------------------
                # Continue with the next acting team
                # -------------------------------------------------------

                step_info = next_step_info



            non_empty_team_ids = [
                team_id
                for team_id in unbarable_ai_team_ids
                if buffers[team_id].step > 0
            ]

            if not non_empty_team_ids:
                raise RuntimeError(
                    f"Episode {episode_number} produced "
                    "no complete transitions."
                )

            unresolved_team_ids = [
                team_id
                for team_id, pending
                in pending_transitions.items()
                if pending is not None
            ]

            if unresolved_team_ids:
                logger.warning(
                    "Episode %d ended with unresolved pending "
                    "transitions for teams %s. These transitions "
                    "will not be added to the rollout buffers.",
                    episode_number,
                    unresolved_team_ids,
                )

            # -----------------------------------------------------------
            # Validate episode end
            # -----------------------------------------------------------

            if step_count <= 0:
                raise RuntimeError(
                    f"Episode {episode_number} "
                    "ended without executing a step."
                )

            for team_id in unbarable_ai_team_ids:
                final_enemy_alive = (
                    final_enemy_alive_by_team[
                        team_id
                    ]
                )

                final_ally_alive = (
                    final_ally_alive_by_team[
                        team_id
                    ]
                )

                if (
                    final_enemy_alive is not None
                    and int(final_enemy_alive) <= 0
                ):
                    episode_won_by_team[
                        team_id
                    ] = True

                if (
                    final_ally_alive is not None
                    and int(final_ally_alive) <= 0
                ):
                    episode_lost_by_team[
                        team_id
                    ] = True

            # -----------------------------------------------------------
            # Curriculum bookkeeping
            # -----------------------------------------------------------

            stage_advanced = False
            played_stage: CurriculumStage | None = None

            if curriculum is not None:
                played_stage = curriculum.current_stage
                stage_advanced = curriculum.record_game(
                    won=bool(
                        episode_won_by_team[
                            reference_team_id
                        ]
                    )
                )

            # -----------------------------------------------------------
            # Bootstrap and returns
            # -----------------------------------------------------------

            for team_id in non_empty_team_ids:
                adapter = adapters[team_id]
                buffer = buffers[team_id]

                if terminated:
                    next_value = np.zeros(
                        (
                            adapter.num_agents,
                            1,
                        ),
                        dtype=np.float32,
                    )
                else:
                    # Truncated Episode:
                    # Bootstrap aus der letzten verfügbaren
                    # Observation des jeweiligen Teams.
                    if team_id not in prepared_by_team:
                        raise RuntimeError(
                            "No prepared observation is available "
                            "for truncated-episode bootstrapping: "
                            f"team_id={team_id}."
                        )

                    next_value = (
                        runner.predict_values(
                            prepared_by_team[
                                team_id
                            ].share_obs,
                            num_agents=adapter.num_agents,
                        )
                    )

                buffer.compute_returns(
                    next_value,
                    gamma=float(
                        mappo_config["gamma"]
                    ),
                    gae_lambda=float(
                        mappo_config.get(
                            "gae_lambda",
                            0.95,
                        )
                    ),
                )

            # -----------------------------------------------------------
            # Store completed episode buffers for the next PPO update
            # -----------------------------------------------------------
            episode_training_buffers = [
                buffers[team_id]
                for team_id in non_empty_team_ids
            ]

            pending_update_buffers.extend(
                episode_training_buffers
            )

            episodes_in_current_update += 1

            is_last_episode = (
                episode_number == final_episode
            )

            update_due = (
                episodes_in_current_update
                >= episodes_per_update
                or is_last_episode
                or stage_advanced
            )

            train_info: dict[str, float] | None = None

            if update_due:
                trainer.prep_training()
                runner.set_training_mode()

                train_info = trainer.train_multiple(
                    buffers=pending_update_buffers,
                    update_actor=True,
                )

                if device.type == "cuda":
                    torch.cuda.synchronize(
                        device
                    )

                logger.info(
                    "Completed PPO update: "
                    "episodes=%d buffers=%d "
                    "ending_episode=%d",
                    episodes_in_current_update,
                    len(pending_update_buffers),
                    episode_number,
                )

                # Do not call reset() on the accumulated buffers.
                # They are no longer needed and can simply be released.
                pending_update_buffers.clear()
                episodes_in_current_update = 0
            else:
                logger.info(
                    "Collected episode for PPO update: "
                    "%d/%d",
                    episodes_in_current_update,
                    episodes_per_update,
                )

            # Ein gemeinsamer Logging-Wert als Mittelwert
            # über alle trainierten Teams.
            if train_info is not None:
                value_loss = float(
                    train_info.get(
                        "value_loss",
                        0.0,
                    )
                )
                policy_loss = float(
                    train_info.get(
                        "policy_loss",
                        0.0,
                    )
                )
                entropy = float(
                    train_info.get(
                        "dist_entropy",
                        0.0,
                    )
                )
                action_entropy = float(
                    train_info.get(
                        "action_entropy",
                        0.0,
                    )
                )
                target_entropy = float(
                    train_info.get(
                        "target_entropy",
                        0.0,
                    )
                )
                target_entropy_on_attack = float(
                    train_info.get(
                        "target_entropy_on_attack",
                        0.0,
                    )
                )
                attack_fraction = float(
                    train_info.get(
                        "attack_fraction",
                        0.0,
                    )
                )

            # -----------------------------------------------------------
            # Episode logging
            # -----------------------------------------------------------

            average_reward_per_step = (
                episode_reward / step_count
            )

            logger.info(
                "Episode %d of %d completed",
                episode_number,
                final_episode,
            )
            logger.info(
                "Average Reward per Turn: %.4f",
                average_reward_per_step,
            )
            logger.info(
                "Total Episode Reward: %.4f",
                episode_reward,
            )
            logger.info(
                "Player Turns: %d",
                step_count,
            )
            logger.info(
                "Episode end: outcome=%s "
                "terminated=%s truncated=%s",
                final_step_info.get(
                    "episode_outcome"
                ),
                terminated,
                truncated,
            )
            if curriculum is not None and played_stage is not None:
                logger.info(
                    "Curriculum: played_stage=%s own=%d enemy=%d "
                    "stage_advanced=%s | %s",
                    played_stage.name,
                    played_stage.own_count,
                    played_stage.enemy_count,
                    stage_advanced,
                    curriculum.describe(),
                )

            for team_id in unbarable_ai_team_ids:
                logger.info(
                    "Team %d Episode Reward: %.4f",
                    team_id,
                    episode_rewards_by_team[
                        team_id
                    ],
                )
                logger.info(
                    "Team %d Won: %s",
                    team_id,
                    episode_won_by_team[
                        team_id
                    ],
                )
                logger.info(
                    "Team %d Lost: %s",
                    team_id,
                    episode_lost_by_team[
                        team_id
                    ],
                )
                logger.info(
                    "Team %d Final Ally Alive: %s",
                    team_id,
                    final_ally_alive_by_team[
                        team_id
                    ],
                )
                logger.info(
                    "Team %d Final Enemy Alive: %s",
                    team_id,
                    final_enemy_alive_by_team[
                        team_id
                    ],
                )
                logger.info(
                    "Team %d Enemy Damage Done: %.4f",
                    team_id,
                    enemy_damage_done_by_team[
                        team_id
                    ],
                )
                logger.info(
                    "Team %d Own Damage Taken: %.4f",
                    team_id,
                    own_damage_taken_by_team[
                        team_id
                    ],
                )
                logger.info(
                    "Team %d Action Counts: %s",
                    team_id,
                    action_counts_by_team[
                        team_id
                    ].tolist(),
                )
                logger.debug(
                    "Team %d Action Trace: %s",
                    team_id,
                    action_trace_by_team[
                        team_id
                    ],
                )
            logger.debug(
                "Last Info Keys: %s",
                last_info_keys,
            )
            logger.debug(
                "Final Step Info: %s",
                final_step_info,
            )
            if train_info is not None:
                logger.info(
                    "PPO: value_loss=%.6f "
                    "policy_loss=%.6f "
                    "entropy=%.6f "
                    "action_entropy=%.6f "
                    "target_entropy=%.6f "
                    "target_entropy_attack=%.6f "
                    "attack_fraction=%.4f "
                    "actor_grad=%.3f "
                    "critic_grad=%.3f "
                    "ratio=%.4f",
                    value_loss,
                    policy_loss,
                    entropy,
                    action_entropy,
                    target_entropy,
                    target_entropy_on_attack,
                    attack_fraction,
                    float(
                        train_info.get(
                            "actor_grad_norm",
                            0.0,
                        )
                    ),
                    float(
                        train_info.get(
                            "critic_grad_norm",
                            0.0,
                        )
                    ),
                    float(
                        train_info.get(
                            "ratio",
                            0.0,
                        )
                    ),
                )

            # -----------------------------------------------------------
            # Periodic checkpoint
            # -----------------------------------------------------------

            save_interval = int(
                training_config[
                    "save_every_x_episode"
                ]
            )

            if (
                (
                    save_interval > 0
                    and episode_number
                    % save_interval == 0
                )
                or stage_advanced
            ):
                checkpoint_path = (
                    _save_checkpoint(
                        policy,
                        reference_adapter,
                        episode_number,
                        run_directory,
                        model_name=model_name,
                    )
                )

                logger.info(
                    "Saved checkpoint: %s",
                    checkpoint_path,
                )

            if curriculum is not None:
                curriculum.save_state(
                    curriculum_state_path
                )

            if stage_advanced and not is_last_episode:
                pool = _switch_curriculum_stage(
                    pool=pool,
                    config=config,
                    stage=curriculum.current_stage,
                    experiment_directory=(
                        paths.experiment_directory
                    ),
                )
                environment = pool.environments[0]

        # ---------------------------------------------------------------
        # Final checkpoint
        # ---------------------------------------------------------------

        final_checkpoint = _save_checkpoint(
            policy,
            reference_adapter,
            final_episode,
            run_directory,
            model_name=model_name,
        )

        logger.info(
            "Final episode checkpoint saved to: %s",
            final_checkpoint,
        )
        logger.info(
            "Latest model saved to: %s",
            run_directory
            / model_name,
        )

        success = True

    except Exception:
        logger.exception(
            "Exception occurred during "
            "%s training.",
            paths.run_name,
        )
        raise

    finally:
        try:
            pool.close_environements()
        except Exception:
            logger.exception(
                "Closing EnvironmentPool failed."
            )

        if success:
            print(
                "Simulated %s training "
                "complete!"
                % paths.run_name,
                flush=True,
            )
        else:
            print(
                "Simulated %s training "
                "aborted due to an error."
                % paths.run_name,
                flush=True,
            )


if __name__ == "__main__":
    arguments = parse_arguments()

    main(
        run_name=arguments.run_name,
    )
