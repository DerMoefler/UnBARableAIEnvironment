from __future__ import annotations

import math
import json
from numbers import Real
from pathlib import Path
from pprint import pprint
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import MagicMock

import pytest

import bar_ai
from src.environment.bar_environment import BAR_Environment
from src.environment.engine_pool import EngineSessionPool


EPISODES = 5
MAX_STEPS_PER_EPISODE = 10_000


def test_step_truncates_when_maximum_steps_is_reached() -> None:
    env = BAR_Environment.__new__(BAR_Environment)
    env.session = MagicMock()
    env.current_team_id = 0
    env.current_team_index = 0
    env.episode_step = 999
    env.max_episode_steps = 1000
    env.terminated = False
    env.truncated = False
    env.reward_initialized_teams = {0}
    env.reward_calculators = {
        0: MagicMock(
            calculate=MagicMock(return_value=0.25),
        )
    }
    env.logger = MagicMock()
    env._update_actions = MagicMock()
    env._next_team_id = MagicMock(return_value=0)
    env._read_engine_snapshot = MagicMock(
        return_value=SimpleNamespace(
            units=[],
            status=bar_ai.EngineStatus.RUNNING,
        )
    )
    env._evaluate_engine_status = MagicMock(return_value=None)
    env._create_observation_dictionary = MagicMock(
        return_value={"observation": "test"}
    )
    env._release_session = MagicMock()

    _, reward, terminated, truncated, info = env.step([])

    assert env.episode_step == 1000
    assert reward == 0.25
    assert terminated is False
    assert truncated is True
    assert info["truncated"] is True
    assert info["episode_step"] == 1000
    env._release_session.assert_called_once_with()


def create_actions(
    unit_ids: List[int],
    target_unit_id: Optional[int],
) -> List[bar_ai.Action]:
    """Erstellt gültige Testaktionen für alle lebenden eigenen Units."""
    actions: List[bar_ai.Action] = []

    for unit_id in unit_ids:
        action = bar_ai.Action()
        action.unit_id = unit_id
        action.team_id = 0
        action.ally_team_id = 0

        if target_unit_id is None:
            action.action_id = bar_ai.ActionId.MoveRight
            action.target_unit_id = 0
        else:
            action.action_id = bar_ai.ActionId.Attack
            action.target_unit_id = target_unit_id

        actions.append(action)

    return actions


@pytest.fixture
def env():
    """
    Erstellt eine Environment-Instanz mit dem konfigurierten Engine-Pool.
    """
    config_path = (
        Path(__file__).resolve().parents[2]
        / "experiments"
        / "3v3Test"
        / "config.json"
    )
    with config_path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    engine_pool = EngineSessionPool.from_config(config)
    environment = None

    try:
        engine_pool.start()
        environment = BAR_Environment.from_config(
            config_path,
            engine_pool,
        )
        yield environment
    finally:
        if environment is not None:
            environment.close()
        engine_pool.close()


def test_multiple_episodes_reuse_environment_after_episode_end(env):
    """
    Prüft, dass mehrere Episoden mit derselben Environment-Instanz
    bis zu einem fachlichen oder konfigurierten terminalen Zustand durchlaufen.

    Der Test schlägt insbesondere fehl, wenn:

    - reset() den Episodenzustand nicht zurücksetzt,
    - eine Episode keinen einzigen Step ausführt,
    - eine Episode das Step-Limit überschreitet,
    - terminated und truncated gleichzeitig True sind,
    - eine Episode technisch abgebrochen wird,
    - bei einem fachlichen Spielende kein EpisodeOutcome vorhanden ist,
    - info und Rückgabewerte widersprüchlich sind,
    - Observation oder Reward während der Episode ungültig sind,
    - nach einer Episode keine weitere Episode gestartet werden kann.
    """
    environment_id = id(env)
    completed_episodes = []

    for episode_index in range(EPISODES):
        episode_number = episode_index + 1

        print(
            f"\n=== EPISODE "
            f"{episode_number}/{EPISODES}: RESET ==="
        )

        try:
            obs, reset_info = env.reset()
        except Exception as exc:
            pytest.fail(
                f"Episode {episode_number}: reset() ist "
                f"fehlgeschlagen: {type(exc).__name__}: {exc}"
            )

        # Es muss über alle Episoden dieselbe Instanz verwendet werden.
        assert id(env) == environment_id, (
            f"Episode {episode_number}: Die Environment-Instanz "
            "wurde unerwartet ausgetauscht."
        )

        assert obs is not None, (
            f"Episode {episode_number}: reset() hat keine "
            "Observation zurückgegeben."
        )

        assert isinstance(obs, dict), (
            f"Episode {episode_number}: Die Observation aus reset() "
            "muss ein Dictionary sein, erhalten wurde "
            f"{type(obs).__name__}."
        )

        assert obs, (
            f"Episode {episode_number}: Die Observation aus reset() "
            "ist leer."
        )

        assert isinstance(reset_info, dict), (
            f"Episode {episode_number}: reset() muss info als "
            "Dictionary zurückgeben, erhalten wurde "
            f"{type(reset_info).__name__}."
        )

        assert reset_info.get("episode_step") == 0, (
            f"Episode {episode_number}: episode_step wurde durch "
            "reset() nicht auf 0 zurückgesetzt. Erhalten wurde "
            f"{reset_info.get('episode_step')!r}."
        )

        # Prüft auch die internen Episode-Flags auf alten Zustand.
        assert env.terminated is False, (
            f"Episode {episode_number}: terminated ist direkt nach "
            "reset() noch True. Vermutlich wurde der Zustand der "
            "vorherigen Episode nicht zurückgesetzt."
        )

        assert env.truncated is False, (
            f"Episode {episode_number}: truncated ist direkt nach "
            "reset() noch True. Vermutlich wurde der Zustand der "
            "vorherigen Episode nicht zurückgesetzt."
        )

        print("environment id:", id(env))
        print("n_obs:", len(obs))
        print("reset info:")
        pprint(reset_info, sort_dicts=False)

        terminated = False
        truncated = False
        step_count = 0
        reward: Real = 0
        info = reset_info

        while not (terminated or truncated):
            assert step_count < MAX_STEPS_PER_EPISODE, (
                f"Episode {episode_number} wurde nach "
                f"{MAX_STEPS_PER_EPISODE} Schritten weder natürlich "
                "beendet noch technisch abgeschnitten."
            )

            assert isinstance(obs, dict), (
                f"Episode {episode_number}, Schritt {step_count}: "
                "Observation muss ein Dictionary sein."
            )

            assert obs, (
                f"Episode {episode_number}, Schritt {step_count}: "
                "Observation ist während der laufenden Episode leer."
            )

            try:
                units = [
                    agent_array.item()
                    for agent_array in obs.values()
                ]
            except Exception as exc:
                pytest.fail(
                    f"Episode {episode_number}, Schritt {step_count}: "
                    "Die Observation konnte nicht in UnitData-Objekte "
                    f"umgewandelt werden: {type(exc).__name__}: {exc}"
                )

            own_alive_unit_ids = [
                int(unit.unit_id)
                for unit in units
                if int(unit.team_id) == 0
                and not bool(unit.is_dead)
                and float(unit.health) > 0.0
            ]

            enemy_alive_units = [
                unit
                for unit in units
                if int(unit.team_id) != 0
                and not bool(unit.is_dead)
                and float(unit.health) > 0.0
            ]

            target_unit_id = (
                int(enemy_alive_units[0].unit_id)
                if enemy_alive_units
                else None
            )

            actions = create_actions(
                own_alive_unit_ids,
                target_unit_id,
            )

            try:
                result = env.step(actions)
            except Exception as exc:
                pytest.fail(
                    f"Episode {episode_number}, "
                    f"Schritt {step_count + 1}: env.step() ist "
                    f"fehlgeschlagen: {type(exc).__name__}: {exc}"
                )

            assert isinstance(result, tuple), (
                f"Episode {episode_number}, Schritt {step_count + 1}: "
                "env.step() muss ein Tupel zurückgeben, erhalten "
                f"wurde {type(result).__name__}."
            )

            assert len(result) == 5, (
                f"Episode {episode_number}, Schritt {step_count + 1}: "
                "env.step() muss genau fünf Werte zurückgeben, "
                f"erhalten wurden {len(result)}."
            )

            obs, reward, terminated, truncated, info = result
            step_count += 1

            assert isinstance(terminated, bool), (
                f"Episode {episode_number}, Schritt {step_count}: "
                "terminated muss bool sein, erhalten wurde "
                f"{type(terminated).__name__}."
            )

            assert isinstance(truncated, bool), (
                f"Episode {episode_number}, Schritt {step_count}: "
                "truncated muss bool sein, erhalten wurde "
                f"{type(truncated).__name__}."
            )

            assert not (terminated and truncated), (
                f"Episode {episode_number}, Schritt {step_count}: "
                "terminated und truncated dürfen nicht gleichzeitig "
                "True sein."
            )

            assert isinstance(reward, Real) and not isinstance(
                reward,
                bool,
            ), (
                f"Episode {episode_number}, Schritt {step_count}: "
                "Reward muss numerisch sein, erhalten wurde "
                f"{type(reward).__name__}."
            )

            assert math.isfinite(float(reward)), (
                f"Episode {episode_number}, Schritt {step_count}: "
                f"Reward ist nicht endlich: {reward!r}."
            )

            assert isinstance(info, dict), (
                f"Episode {episode_number}, Schritt {step_count}: "
                "info muss ein Dictionary sein, erhalten wurde "
                f"{type(info).__name__}."
            )

            assert info.get("episode_step") == step_count, (
                f"Episode {episode_number}, Schritt {step_count}: "
                "info['episode_step'] stimmt nicht mit der Anzahl "
                "ausgeführter Steps überein. Erhalten wurde "
                f"{info.get('episode_step')!r}."
            )

            assert info.get("terminated") is terminated, (
                f"Episode {episode_number}, Schritt {step_count}: "
                "Der terminated-Wert in info widerspricht dem "
                "Rückgabewert."
            )

            assert info.get("truncated") is truncated, (
                f"Episode {episode_number}, Schritt {step_count}: "
                "Der truncated-Wert in info widerspricht dem "
                "Rückgabewert."
            )

            assert info.get("reward") == reward, (
                f"Episode {episode_number}, Schritt {step_count}: "
                "Der Reward in info widerspricht dem Rückgabewert."
            )

            if not (terminated or truncated):
                assert obs is not None, (
                    f"Episode {episode_number}, Schritt {step_count}: "
                    "Observation ist während der laufenden Episode "
                    "None."
                )

                assert isinstance(obs, dict) and obs, (
                    f"Episode {episode_number}, Schritt {step_count}: "
                    "Observation ist während der laufenden Episode "
                    "kein nicht-leeres Dictionary."
                )

                assert info.get("episode_outcome") is None, (
                    f"Episode {episode_number}, Schritt {step_count}: "
                    "Während die Episode läuft, darf noch kein "
                    "episode_outcome gesetzt sein. Erhalten wurde "
                    f"{info.get('episode_outcome')!r}."
                )

        print(
            f"\n=== EPISODE "
            f"{episode_number}/{EPISODES}: BEENDET ==="
        )
        print("environment id:", id(env))
        print("Schritte:", step_count)
        print("terminated:", terminated)
        print("truncated:", truncated)
        print("final reward:", reward)
        print("final info:")
        pprint(info, sort_dicts=False)

        # Eine Episode darf nicht direkt beim Reset bzw. ohne Step enden.
        assert step_count > 0, (
            f"Episode {episode_number} wurde beendet, ohne dass "
            "ein Step ausgeführt wurde."
        )

        assert terminated or truncated, (
            f"Episode {episode_number} wurde ohne Terminal- oder "
            "Truncation-Status beendet."
        )

        assert info.get("terminated") is terminated
        assert info.get("truncated") is truncated
        assert info.get("episode_step") == step_count

        if terminated:
            assert info.get("episode_outcome") is not None, (
                f"Episode {episode_number} wurde als terminated markiert, "
                "aber info enthält kein episode_outcome."
            )
        else:
            assert step_count == env.max_episode_steps, (
                f"Episode {episode_number} wurde vor dem konfigurierten "
                "Step-Limit abgeschnitten."
            )
            assert info.get("episode_outcome") is None

        completed_episodes.append(
            {
                "episode": episode_number,
                "steps": step_count,
                "outcome": info["episode_outcome"],
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
            }
        )

    # Der Test ist erst erfolgreich, wenn wirklich alle Episoden
    # vollständig durchlaufen wurden.
    assert len(completed_episodes) == EPISODES, (
        f"Es wurden nur {len(completed_episodes)} von "
        f"{EPISODES} Episoden vollständig durchlaufen."
    )

    assert all(
        episode["steps"] > 0
        for episode in completed_episodes
    )

    assert all(
        episode["terminated"] or episode["truncated"]
        for episode in completed_episodes
    )

    print("\n=== ZUSAMMENFASSUNG ===")
    pprint(completed_episodes, sort_dicts=False)