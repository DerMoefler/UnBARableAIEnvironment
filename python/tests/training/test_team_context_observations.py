from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.train.mappo.obs_r_mappo import RMAPPOObservationAdapter
from src.train.mappo.obs_r_mappo import NO_COMMAND_TARGET_UNIT_ID
from src.train.mappo.policy_runner import MAPPOPolicyRunner


def _unit(
    unit_id: int,
    team_id: int,
    pos_x: float,
    unit_def_id: int = 101,
    command_target_unit_id: int = NO_COMMAND_TARGET_UNIT_ID,
) -> SimpleNamespace:
    return SimpleNamespace(
        unit_id=unit_id,
        team_id=team_id,
        ally_team_id=team_id,
        unit_def_id=unit_def_id,
        max_health=100.0,
        health=75.0,
        pos_x=pos_x,
        pos_y=0.0,
        pos_z=0.0,
        los_radius=350.0,
        is_dead=False,
        being_built=False,
        command_target_unit_id=command_target_unit_id,
    )


def _observation(
    *,
    include_middle_ally: bool = True,
    command_targets: dict[int, int] | None = None,
) -> dict[str, np.ndarray]:
    command_targets = command_targets or {}
    units = [
        _unit(
            5,
            0,
            100.0,
            command_target_unit_id=command_targets.get(
                5,
                NO_COMMAND_TARGET_UNIT_ID,
            ),
        ),
        _unit(
            7,
            0,
            200.0,
            command_target_unit_id=command_targets.get(
                7,
                NO_COMMAND_TARGET_UNIT_ID,
            ),
        ),
        _unit(
            9,
            0,
            300.0,
            command_target_unit_id=command_targets.get(
                9,
                NO_COMMAND_TARGET_UNIT_ID,
            ),
        ),
        _unit(20, 1, 600.0, unit_def_id=202),
    ]
    if not include_middle_ally:
        units = [
            unit
            for unit in units
            if unit.unit_id != 7
        ]
    return {
        f"unit_{unit.unit_id}": np.asarray(unit)
        for unit in units
    }


def _adapter() -> RMAPPOObservationAdapter:
    return RMAPPOObservationAdapter.from_config(
        {
            "action_dimension": 5,
            "adapter": {
                "position_scale": 1000.0,
                "unit_def_ids": [101, 202],
            },
        },
        team_id=0,
        num_agents=3,
        max_enemy_slots=3,
        max_ally_slots=2,
    )


def _ally_features(
    adapter: RMAPPOObservationAdapter,
    prepared,
) -> np.ndarray:
    start = (
        adapter.self_feature_dim
        + adapter.max_enemy_slots
        * adapter.target_feature_dim
    )
    end = start + adapter.max_ally_slots * adapter.target_feature_dim
    return prepared.obs[:, start:end].reshape(
        adapter.num_agents,
        adapter.max_ally_slots,
        adapter.target_feature_dim,
    )


def test_actor_observation_contains_stable_relative_ally_slots() -> None:
    adapter = _adapter()
    observation = _observation()
    adapter.reset_episode(observation)

    prepared = adapter.prepare(observation)
    allies = _ally_features(adapter, prepared)

    assert adapter.agent_unit_ids == (5, 7, 9)
    assert adapter.obs_dim == (
        adapter.self_feature_dim
        + adapter.max_enemy_slots * adapter.target_feature_dim
        + adapter.max_ally_slots * adapter.target_feature_dim
        + (adapter.max_ally_slots + 1)
        * adapter.command_target_feature_dim
    )
    np.testing.assert_allclose(
        allies[0, :, 3],
        [0.1, 0.2],
    )
    np.testing.assert_allclose(
        allies[1, :, 3],
        [-0.1, 0.1],
    )
    np.testing.assert_array_equal(
        allies[:, :, 0],
        np.ones((3, 2), dtype=np.float32),
    )


def test_missing_ally_keeps_its_stable_zero_filled_slot() -> None:
    adapter = _adapter()
    initial_observation = _observation()
    adapter.reset_episode(initial_observation)

    next_observation = _observation(
        include_middle_ally=False,
    )
    prepared = adapter.prepare(next_observation)
    allies = _ally_features(adapter, prepared)

    np.testing.assert_array_equal(
        allies[0, 0],
        np.zeros(adapter.target_feature_dim, dtype=np.float32),
    )
    assert allies[0, 1, 0] == 1.0
    assert allies[2, 0, 0] == 1.0
    np.testing.assert_array_equal(
        allies[2, 1],
        np.zeros(adapter.target_feature_dim, dtype=np.float32),
    )


def test_command_target_is_encoded_for_self_allies_and_central_critic() -> None:
    adapter = _adapter()
    observation = _observation(command_targets={5: 20, 7: 20})
    adapter.reset_episode(observation)

    prepared = adapter.prepare(observation)

    intent_dim = adapter.command_target_feature_dim
    intent_start = (
        adapter.self_feature_dim
        + adapter.max_enemy_slots * adapter.target_feature_dim
        + adapter.max_ally_slots * adapter.target_feature_dim
    )
    own_intent = prepared.obs[0, intent_start:intent_start + intent_dim]
    ally_intents = prepared.obs[
        0,
        intent_start + intent_dim:intent_start + 3 * intent_dim,
    ].reshape(2, intent_dim)

    np.testing.assert_array_equal(own_intent, [1.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        ally_intents,
        [[1.0, 1.0, 0.0, 0.0], np.zeros(intent_dim)],
    )

    central_intents = prepared.share_obs[-3 * intent_dim:].reshape(
        3,
        intent_dim,
    )
    np.testing.assert_array_equal(
        central_intents,
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            np.zeros(intent_dim),
        ],
    )


def test_command_target_outside_visible_slots_is_not_mapped_to_an_enemy() -> None:
    adapter = _adapter()
    observation = _observation(command_targets={5: 999})
    adapter.reset_episode(observation)

    prepared = adapter.prepare(observation)
    intent_start = (
        adapter.self_feature_dim
        + adapter.max_enemy_slots * adapter.target_feature_dim
        + adapter.max_ally_slots * adapter.target_feature_dim
    )

    np.testing.assert_array_equal(
        prepared.obs[0, intent_start:intent_start + adapter.command_target_feature_dim],
        [1.0, 0.0, 0.0, 0.0],
    )


def test_actor_and_target_scorer_accept_team_context_observations() -> None:
    adapter = _adapter()
    observation = _observation()
    adapter.reset_episode(observation)
    prepared = adapter.prepare(observation)

    runner = MAPPOPolicyRunner.from_config(
        {
            "action_dimension": 5,
            "adapter": {
                "unit_def_ids": [101, 202],
            },
        },
        torch.device("cpu"),
        obs_dim=adapter.obs_dim,
        target_feature_dim=adapter.target_feature_dim,
        share_obs_dim=adapter.share_obs_dim,
    )

    step = runner.act(prepared)

    assert step.actions.shape == (3, 2)
    assert step.value_predictions.shape == (3, 1)


def test_checkpoint_without_ally_features_is_rejected() -> None:
    adapter = _adapter()
    old_obs_dim = (
        adapter.self_feature_dim
        + adapter.max_enemy_slots
        * adapter.target_feature_dim
    )
    runner = MAPPOPolicyRunner.from_config(
        {
            "action_dimension": 5,
            "adapter": {
                "unit_def_ids": [101, 202],
            },
        },
        torch.device("cpu"),
        obs_dim=adapter.obs_dim,
        target_feature_dim=adapter.target_feature_dim,
        share_obs_dim=adapter.share_obs_dim,
    )

    with pytest.raises(ValueError, match="obs_dim"):
        runner._validate_checkpoint(
            {
                "obs_dim": old_obs_dim,
                "action_dim": adapter.action_dim,
                "share_obs_dim": adapter.share_obs_dim,
                "unit_def_ids": [101, 202],
            },
            checkpoint_path=Path("legacy.pt"),
        )


def test_team_context_requires_a_slot_for_each_teammate() -> None:
    with pytest.raises(ValueError, match="max_ally_slots"):
        RMAPPOObservationAdapter(
            num_agents=3,
            action_dim=5,
            training_team_id=0,
            max_enemy_slots=3,
            max_ally_slots=1,
            position_scale=1000.0,
        )
