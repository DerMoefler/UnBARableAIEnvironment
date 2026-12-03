from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.train.mappo.obs_r_mappo import RMAPPOObservationAdapter
from src.train.mappo.obs_r_mappo import NO_COMMAND_TARGET_UNIT_ID
from src.train.mappo.policy_runner import MAPPOPolicyRunner


def _adapter(unit_def_ids: tuple[int, ...]) -> RMAPPOObservationAdapter:
    return RMAPPOObservationAdapter.from_config(
        {
            "action_dimension": 5,
            "adapter": {
                "position_scale": 1000.0,
                "unit_def_ids": unit_def_ids,
            },
        },
        team_id=0,
        num_agents=1,
        max_enemy_slots=1,
    )


def _unit(unit_def_id: int) -> SimpleNamespace:
    return SimpleNamespace(
        unit_def_id=unit_def_id,
        max_health=100.0,
        health=75.0,
        pos_x=10.0,
        pos_y=20.0,
        pos_z=0.0,
        los_radius=350.0,
        is_dead=False,
        being_built=False,
        command_target_unit_id=NO_COMMAND_TARGET_UNIT_ID,
    )


def test_unit_types_are_encoded_in_self_and_target_features() -> None:
    adapter = _adapter((101, 202))

    first_type = adapter._encode_self(_unit(101))
    second_type = adapter._encode_self(_unit(202))
    target_type = adapter._encode_target(
        _unit(202),
        _unit(101),
    )
    unknown_type = adapter._unit_type_one_hot(
        SimpleNamespace(unit_def_id=303)
    )

    assert adapter.self_feature_dim == 11
    assert adapter.target_feature_dim == 12
    np.testing.assert_array_equal(first_type[-3:], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(second_type[-3:], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(target_type[-3:], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(unknown_type, [0.0, 0.0, 1.0])


def test_empty_id_list_encodes_all_types_as_unknown() -> None:
    adapter = _adapter(())

    first_type = adapter._unit_type_one_hot(
        SimpleNamespace(unit_def_id=101)
    )
    second_type = adapter._unit_type_one_hot(
        SimpleNamespace(unit_def_id=202)
    )

    np.testing.assert_array_equal(first_type, [1.0])
    np.testing.assert_array_equal(second_type, [1.0])


def test_discovers_sorted_unit_definition_ids_from_observation() -> None:
    observation = {
        "unit_1": np.asarray(SimpleNamespace(unit_def_id=202)),
        "unit_2": np.asarray(SimpleNamespace(unit_def_id=101)),
        "unit_3": np.asarray(SimpleNamespace(unit_def_id=202)),
    }

    assert RMAPPOObservationAdapter.discover_unit_def_ids(
        observation
    ) == (101, 202)


def test_checkpoint_rejects_different_unit_def_id_order() -> None:
    runner = MAPPOPolicyRunner.from_config(
        {
            "action_dimension": 5,
            "adapter": {
                "unit_def_ids": [101, 202],
            },
        },
        torch.device("cpu"),
        obs_dim=12,
        target_feature_dim=12,
        share_obs_dim=24,
    )
    checkpoint = {
        "obs_dim": 12,
        "action_dim": 5,
        "share_obs_dim": 24,
        "unit_def_ids": [202, 101],
    }

    with pytest.raises(ValueError, match="unit_def_ids"):
        runner._validate_checkpoint(
            checkpoint,
            Path("checkpoint.pt"),
        )


def test_reads_unit_def_ids_from_checkpoint(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {"unit_def_ids": [101, 202]},
        checkpoint_path,
    )

    assert MAPPOPolicyRunner.read_unit_def_ids(
        checkpoint_path
    ) == (101, 202)
