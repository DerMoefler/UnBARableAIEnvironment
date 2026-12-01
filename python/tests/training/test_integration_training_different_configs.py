from __future__ import annotations

import shutil
import uuid

from pathlib import Path
from typing import Any
from unittest.mock import patch
import numpy as np

import pytest
import torch

from src.train import training
from tests.src.helpers import (
    create_scenario_config,
    load_base_config,
    write_config,
    IntegrationScenario,
)


SCENARIOS = (
    IntegrationScenario(
        name="normal_3v3",
        self_play=False,
        number_of_agents=3,
        number_of_enemies=3,
        maximum_steps=2,
    ),
    IntegrationScenario(
        name="normal_3v5",
        self_play=False,
        number_of_agents=3,
        number_of_enemies=5,
        maximum_steps=2,
    ),
    IntegrationScenario(
        name="selfplay_3v3",
        self_play=True,
        number_of_agents=3,
        number_of_enemies=3,
        maximum_steps=2,
    ),
    IntegrationScenario(
        name="selfplay_3v5",
        self_play=True,
        number_of_agents=3,
        number_of_enemies=5,
        maximum_steps=2,
    ),
)





@pytest.mark.integration
@pytest.mark.parametrize(
    "scenario",
    SCENARIOS,
    ids=lambda scenario: scenario.name,
)
def test_real_bar_training_scenarios(
    scenario: IntegrationScenario,
):
    """
    Full integration test.

    This test starts the real BAR/Recoil engine and uses:

    - the real EnvironmentPool,
    - the real BAR_Environment,
    - real gRPC servers,
    - real shared-memory segments,
    - the real observation adapters,
    - the real shared MAPPO policy,
    - real RolloutBuffers,
    - a real combined PPO update,
    - real checkpoint serialization.

    No environment or engine component is simulated.
    """
    torch.set_num_threads(1)

    unique_suffix = uuid.uuid4().hex[:8]

    run_name = (
        f"integration_{scenario.name}_"
        f"{unique_suffix}"
    )

    experiment_directory = (
        Path("./experiments")
        / run_name
    )

    config_path = (
        experiment_directory
        / "config.json"
    )

    base_config = load_base_config()

    scenario_config = (
        create_scenario_config(
            base_config=base_config,
            scenario=scenario,
        )
    )

    write_config(
        config=scenario_config,
        destination=config_path,
    )

    train_multiple_calls: list[
        dict[str, Any]
    ] = []

    train_results: list[
        dict[str, float]
    ] = []

    original_train_multiple = (
        training.R_MAPPO.train_multiple
    )

    def tracked_train_multiple(
        trainer,
        buffers,
        update_actor=True,
    ):
        buffer_list = list(
            buffers
        )

        train_multiple_calls.append(
            {
                "buffer_count": len(
                    buffer_list
                ),
                "buffer_steps": [
                    int(buffer.step)
                    for buffer in buffer_list
                ],
                "buffer_agent_counts": [
                    int(buffer.num_agents)
                    for buffer in buffer_list
                ],
                "update_actor": bool(
                    update_actor
                ),
            }
        )

        train_info = original_train_multiple(
            trainer,
            buffer_list,
            update_actor=update_actor,
        )

        train_results.append(
            {
                key: float(value)
                for key, value in train_info.items()
            }
        )

        return train_info

    try:
        with patch.object(
            training.R_MAPPO,
            "train_multiple",
            tracked_train_multiple,
        ):
            training.main(
                run_name=run_name
            )

        # --------------------------------------------------------
        # Combined PPO assertions
        # --------------------------------------------------------

        assert len(
            train_multiple_calls
        ) == 1, (
            "Expected exactly one combined PPO update "
            "for the episode, received "
            f"{len(train_multiple_calls)}."
        )

        training_call = (
            train_multiple_calls[0]
        )

        assert (
            training_call["update_actor"]
            is True
        )

        assert (
            training_call["buffer_count"]
            == scenario.expected_team_count
        ), (
            f"Scenario {scenario.name}: expected "
            f"{scenario.expected_team_count} non-empty "
            f"team buffer(s), received "
            f"{training_call['buffer_count']}. "
            f"Buffer steps: "
            f"{training_call['buffer_steps']}"
        )

        assert all(
            step_count > 0
            for step_count
            in training_call["buffer_steps"]
        ), (
            "Every buffer passed to train_multiple() "
            "must contain at least one complete "
            "transition."
        )

        # --------------------------------------------------------
        # PPO metric assertions
        # --------------------------------------------------------

        assert len(train_results) == 1, (
            "Expected exactly one PPO result for the "
            f"episode, received {len(train_results)}."
        )

        train_info = train_results[0]

        required_metrics = {
            "value_loss",
            "policy_loss",
            "dist_entropy",
            "action_entropy",
            "target_entropy",
            "target_entropy_on_attack",
            "attack_fraction",
            "actor_grad_norm",
            "critic_grad_norm",
            "ratio",
        }

        missing_metrics = (
            required_metrics
            - train_info.keys()
        )

        assert not missing_metrics, (
            "Combined PPO result is missing metrics: "
            f"{sorted(missing_metrics)}"
        )

        for key in required_metrics:
            value = float(train_info[key])

            assert np.isfinite(value), (
                f"PPO metric {key!r} is not finite: "
                f"{value}"
            )

        assert train_info["action_entropy"] >= 0.0
        assert train_info["target_entropy"] >= 0.0
        assert train_info["target_entropy_on_attack"] >= 0.0

        assert 0.0 <= train_info["attack_fraction"] <= 1.0

        np.testing.assert_allclose(
            train_info["dist_entropy"],
            (
                train_info["action_entropy"]
                + train_info["target_entropy"]
            ),
            rtol=1e-5,
            atol=1e-6,
            err_msg=(
                "Joint entropy must equal action entropy "
                "plus target entropy."
            ),
        )

        # --------------------------------------------------------
        # Agent-count assertions
        # --------------------------------------------------------

        if scenario.self_play:
            expected_agent_counts = sorted(
                [
                    scenario.number_of_agents,
                    scenario.number_of_enemies,
                ]
            )
        else:
            expected_agent_counts = [
                scenario.number_of_agents
            ]

        actual_agent_counts = sorted(
            training_call[
                "buffer_agent_counts"
            ]
        )

        assert (
            actual_agent_counts
            == expected_agent_counts
        ), (
            f"Scenario {scenario.name}: expected "
            f"buffer agent counts "
            f"{expected_agent_counts}, received "
            f"{actual_agent_counts}."
        )

        # --------------------------------------------------------
        # Checkpoint assertions
        # --------------------------------------------------------

        run_directory = (
            experiment_directory
            / "run"
        )

        model_name = scenario_config[
            "model_name"
        ]

        configured_model_path = Path(
            model_name
        )

        latest_checkpoint = (
            run_directory
            / model_name
        )

        assert latest_checkpoint.is_file(), (
            "Latest checkpoint was not created: "
            f"{latest_checkpoint}"
        )

        episode_checkpoints = sorted(
            run_directory.glob(
                f"{configured_model_path.stem}"
                "_episode_*"
                f"{configured_model_path.suffix}"
            )
        )

        assert episode_checkpoints, (
            "No episode checkpoint matching "
            f"{configured_model_path.stem}"
            "_episode_*"
            f"{configured_model_path.suffix} "
            f"was created in {run_directory}. "
            f"Existing files: "
            f"{sorted(path.name for path in run_directory.iterdir())}"
        )

        checkpoint = torch.load(
            latest_checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        assert isinstance(
            checkpoint,
            dict,
        )

        assert (
            checkpoint["episode"]
            == 1
        )

        assert (
            checkpoint["action_dim"]
            == scenario_config[
                "action_dimension"
            ]
        )

        assert (
            checkpoint["max_enemy_slots"]
            == max(
                scenario.number_of_agents,
                scenario.number_of_enemies,
            )
        )

        required_checkpoint_states = {
            "actor_state_dict",
            "target_scorer_state_dict",
            "critic_state_dict",
            "actor_optimizer_state_dict",
            "critic_optimizer_state_dict",
        }

        missing_checkpoint_states = (
            required_checkpoint_states
            - checkpoint.keys()
        )

        assert not missing_checkpoint_states, (
            "Checkpoint is missing states: "
            f"{sorted(missing_checkpoint_states)}"
        )

    finally:
        # training.main() also closes the EnvironmentPool
        # in its finally block. This cleanup only removes
        # files written by the integration scenario.
        if experiment_directory.exists():
            shutil.rmtree(
                experiment_directory
            )