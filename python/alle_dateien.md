# Datei: ./src/environment/grpc_server.py
```py
import logging
import sys
from concurrent import futures
from pathlib import Path
import threading
from typing import Optional

import grpc
from google.protobuf import empty_pb2

sys.path.append(str(Path(__file__).parent / "generated"))
import generated.UnBARableAI_pb2_grpc as unbarable_ai_pb2_grpc


class UnBARableAIService(unbarable_ai_pb2_grpc.UnBARableAIServiceServicer):
    def __init__(self):
        self._condition = threading.Condition()

        # Anzahl empfangener handleEventUpdate()-RPCs
        self.arrived_update_count = 0

        # Höchste Update-ID, die von env.step() freigegeben wurde
        self.acked_update_count = 0
        self._stopping = False

    def handleEventUpdate(self, _request, _context):
        """
        Wird von dem UnBARableAIClient aufgerufen wenn die Observation ins shared memory geschrieben wurde.

        1. weckt reset()/step() auf
        2. blockiert selbst, bis reset()/step() ack_update() aufgerufen hat

        Parameters
        ----------
        request : google.protobuf.empty_pb2.Empty
            Leere, von gRPC deserialisierte Protocol-Buffer-Nachricht des UnBARableAIClient. 
            Wird von der API benötigt aber nicht verwendet.
        
        context : grpc.ServicerContext
            Serverseitiger Kontext des aktuellen gRPC-Aufrufs.
            Wird von der API benötigt aber nicht verwendet.
        
        Returns
        -------
        google.protobuf.empty_pb2.Empty
            Leere Protocol-Buffer-Antwort an den UnBARableAIClient.
            Wird von der API benötigt aber nicht verwendet.

        """
        logging.debug("Received handleEventUpdate call")

        with self._condition:

            # Neues Update registrieren
            self.arrived_update_count += 1
            my_update_id = self.arrived_update_count

            logging.debug(
                "handleEventUpdate arrived: update_id=%s (acked=%s)",
                my_update_id,
                self.acked_update_count,
            )

            # reset()/step() wecken
            self._condition.notify_all()

            # Jetzt selbst blockieren
            ok =self._condition.wait_for(
                lambda: self._stopping or self.acked_update_count >= my_update_id,
                timeout=60
            )

            if not ok:
                logging.warning(
                    "Timeout while waiting for ack: update_id=%s (acked=%s)",
                    my_update_id,
                    self.acked_update_count,
                )
            elif self._stopping:
                logging.info(
                    "Stopping while waiting for ack: update_id=%s (acked=%s)",
                    my_update_id,
                    self.acked_update_count,
                )         

            logging.debug(
                "handleEventUpdate returning: update_id=%s (acked=%s)",
                my_update_id,
                self.acked_update_count,
            )

        return empty_pb2.Empty()

    # ------------------------------------------------------------
    # API für BAR_Environment
    # ------------------------------------------------------------


    def wait_for_next_update(
        self,
        timeout: Optional[float] = None,
    ) -> str:
        """
        Wartet bis ein neues handleEventUpdate angekommen ist oder der Grpc Server gestoppt wurde.

        Parameters
        ----------
        timeout : float | None
            Zeit in Sekunden, die maximal gewartet werden soll.
            None bedeutet unendlich lang warten.

        Returns
        -------
        status : str
            "update" wenn ein neues Update kam,
            "timeout" wenn die Wartezeit abgelaufen ist,
            "stopped" wenn der Grpc Server gestoppt wurde.
        """
        with self._condition:
            previous_count = self.acked_update_count
            ok = self._condition.wait_for(
                lambda: self._stopping or self.arrived_update_count > previous_count,
                timeout=timeout,
            )

            if not ok:
                return "timeout"
            if self._stopping:
                return "stopped"

            return "update"

    def ack_update(self) -> None:
        """
        Gibt ein bestimmtes Update frei.

        Wird von step() aufgerufen, nachdem die action ins shared memory geschrieben wurde. Nach dem Aufruf von ack_update() darf der handleEventUpdate()-Call zurückkehren, sodass die Engine weiterlaufen kann.
        """
        with self._condition:
            if self.arrived_update_count <= self.acked_update_count:
                raise RuntimeError(
                    "No unacknowledged update available"
                )
            logging.debug(
                    "Acked update_id=%s (arrived=%s)",
                    self.acked_update_count,
                    self.arrived_update_count,
                )
            self.acked_update_count = self.arrived_update_count
            self._condition.notify_all()

    def stop_waiters(self) -> None:
        """
        Weckt alle wartenden Threads auf, sodass sie erkennen, dass der Grpc Server gestoppt wurde.
        """
        with self._condition:
            self._stopping = True
            self._condition.notify_all()


class UnBARableAIGRPCServer:
    def __init__(self):
        self.server = None
        self.port: int | None = None
        self._service = UnBARableAIService()

    def start(self):
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        unbarable_ai_pb2_grpc.add_UnBARableAIServiceServicer_to_server(
            self._service,
            self.server,
        )

        self.port = self.server.add_insecure_port(f"localhost:0")
        self.server.start()

        logging.info(f"Python gRPC server listening on localhost:{self.port}")

    def wait_for_next_update(self, timeout: Optional[float] = None) -> str:
        return self._service.wait_for_next_update(
            timeout=timeout
        )

    def ack_update(self) -> None:
        self._service.ack_update()

    def stop(self, grace: float = 0.1) -> None:
        """
        Stoppt den gRPC-Server und weckt alle wartenden Threads auf.

        Parameters
        ----------
        grace : float
            Zeit in Sekunden, die der Server nach dem Aufruf von stop() noch wartet, bevor er die laufenden RPCs abbricht.
        """
        self._service.stop_waiters()

        if self.server:
            logging.info("Stopping gRPC server...")
            self.server.stop(grace)

```

# Datei: ./src/environment/episode_outcome.py
```py
from enum import Enum
import bar_ai

class EpisodeOutcome(Enum):
    WON = "won"
    LOST = "lost"

RUNNING_STATUSES = {
    bar_ai.EngineStatus.STARTING,
    bar_ai.EngineStatus.READY,
    bar_ai.EngineStatus.RUNNING,
}

TERMINATED_STATUSES = {
    bar_ai.EngineStatus.GAME_WON,
    bar_ai.EngineStatus.GAME_LOST,
}

TRUNCATED_STATUSES = {
    bar_ai.EngineStatus.TRUNCATED
}

```

# Datei: ./src/environment/bar_environment.py
```py
from collections.abc import Mapping
import logging
from typing import Any, Dict, Optional, Tuple, List
from src.environment.engine_session import EngineSession, EngineSessionConfig
from src.environment.episode_outcome import EpisodeOutcome, RUNNING_STATUSES, TERMINATED_STATUSES, TRUNCATED_STATUSES
from src.environment.reward import RewardCalculator, RewardConfig
from src.utils.logger_factory import get_file_logger, get_null_logger
from src.environment.startscript_builder import StartScriptConfig
from src.environment.startscript_builder import (
    EngineMode,
)

import json
import numpy as np
import time
import bar_ai

from pathlib import Path
from datetime import datetime

from dataclasses import dataclass

@dataclass(frozen=True)
class EngineSnapshot:
    units: List[bar_ai.UnitData]
    status: bar_ai.EngineStatus
    unit_def_ids: List[int]

class BAR_Environment:
    def __init__(
        self,
        *,
        max_episode_steps: int = 512,
        reward_config: Optional[RewardConfig] = None,
        startscript_config: Optional[StartScriptConfig] = None,
        experiment_directory: Path | None = None,
        environment_id: int = 0,
        environment_log_level: int = logging.INFO,
    ):
        if max_episode_steps <= 0:
            raise ValueError(
                "max_episode_steps must be greater than 0."
            )

        self.session: Optional[EngineSession] = None

        logger_name = (
            f"environment{environment_id}"
        )

        if experiment_directory is not None:
            timestamp = datetime.now().strftime(
                "%Y-%m-%d_%H-%M-%S"
            )

            self.logger = get_file_logger(
                logger_name,
                experiment_directory
                / (
                    f"environment_id_"
                    f"{environment_id}_{timestamp}.log"
                ),
                level=environment_log_level,
            )
        else:
            self.logger = get_null_logger(
                logger_name
            )

        if reward_config is None:
            reward_config = RewardConfig()

        if startscript_config is None:
            startscript_config = (
                StartScriptConfig() #TODO: later handled by engine pool
            )

        self.startscript_config = startscript_config

        self.logger.info(
            "[REWARD CONFIG] Environment %s | "
            "Loaded values: %s",
            environment_id,
            reward_config,
        )

        if startscript_config.self_play: #TODO: later handled by engine pool
            self.unbarable_ai_team_ids = (
                startscript_config.training_team_id,
                startscript_config.opponent_team_id,
            )
        else:
            self.unbarable_ai_team_ids = (
                startscript_config.training_team_id,
            )

        self.session_cfg = EngineSessionConfig(engine_id=0, startscript_config=(startscript_config), unbarable_ai_team_ids=self.unbarable_ai_team_ids) #TODO: later handled by engine pool

        self.max_episode_steps = max_episode_steps

        self.episode_step = 0

        self.current_team_id = self.unbarable_ai_team_ids[0]
        self.current_team_index = 0

        match_team_ids = (              #TODO: later handled by engine pool
            startscript_config.training_team_id,
            startscript_config.opponent_team_id,
        )

        self.reward_calculators = {
            team_id: RewardCalculator(
                training_team_id=team_id,
                enemy_team_ids=tuple(
                    other_team_id
                    for other_team_id
                    in match_team_ids
                    if other_team_id != team_id
                ),
                config=reward_config,
            )
            for team_id
            in self.unbarable_ai_team_ids
        }

        self.reward_initialized_teams: set[int] = set()

        self.terminated = False
        self.truncated = False

    @classmethod
    def from_config(
        cls,
        config_path: Path,
        *,
        mode: EngineMode = EngineMode.TRAINING,
        environment_id: int = 0,
        max_episode_steps: int | None = None,
    ) -> "BAR_Environment":
        """
        Create a BAR environment from the central JSON configuration.

        An explicitly supplied max_episode_steps overrides
        training.maximum_steps from the configuration.
        """
        config_path = Path(
            config_path
        ).expanduser().resolve()

        experiment_directory = (
            config_path.parent
        )

        if not config_path.is_file():
            raise FileNotFoundError(
                "Environment configuration not found: "
                f"{config_path}"
            )

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as config_file:
            config = json.load(
                config_file
            )

        if not isinstance(
            mode,
            EngineMode,
        ):
            raise TypeError(
                "mode must be an EngineMode."
            )

        if not isinstance(
            config,
            Mapping,
        ):
            raise ValueError(
                "Environment configuration must "
                "be a JSON object."
            )

        

        if max_episode_steps is None:
            training_config = config.get(
                "training"
            )
    
            if not isinstance(
                training_config,
                Mapping,
            ):
                raise ValueError(
                    "Configuration must contain a "
                    "'training' JSON object."
                )
            
            if (
                "maximum_steps"
                not in training_config
            ):
                raise ValueError(
                    "Missing configuration key: "
                    "'training.maximum_steps'."
                )

            try:
                resolved_max_episode_steps = int(
                    training_config[
                        "maximum_steps"
                    ]
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "'training.maximum_steps' must "
                    "be an integer."
                ) from exc
        else:
            if (
                not isinstance(
                    max_episode_steps,
                    int,
                )
                or isinstance(
                    max_episode_steps,
                    bool,
                )
            ):
                raise ValueError(
                    "max_episode_steps must be an integer."
                )

            resolved_max_episode_steps = (
                max_episode_steps
            )

        if resolved_max_episode_steps <= 0:
            raise ValueError(
                "max_episode_steps must be greater than 0."
            )

        reward_data = config.get(
            "reward"
        )

        if reward_data is None:
            reward_config = RewardConfig()

        elif not isinstance(
            reward_data,
            Mapping,
        ):
            raise ValueError(
                "'reward' must be a JSON object."
            )

        else:
            try:
                reward_config = RewardConfig(
                    **dict(reward_data)
                )
            except TypeError as exc:
                raise ValueError(
                    "Invalid reward configuration: "
                    f"{exc}"
                ) from exc

        startscript_config = (
            StartScriptConfig.from_config(
                config,
                mode=mode,
            )
        )

        logging_config = config.get(
            "logging",
            {},
        )

        if not isinstance(
            logging_config,
            Mapping,
        ):
            raise ValueError(
                "'logging' must be a JSON object."
            )

        default_log_level_name = str(
            logging_config.get(
                "level",
                "INFO",
            )
        ).upper()

        module_levels = logging_config.get(
            "modules",
            {},
        )

        if not isinstance(
            module_levels,
            Mapping,
        ):
            raise ValueError(
                "'logging.modules' must be a JSON object."
            )

        environment_log_level_name = str(
            module_levels.get(
                __name__,
                default_log_level_name,
            )
        ).upper()

        environment_log_level = getattr(
            logging,
            environment_log_level_name,
            None,
        )

        if not isinstance(
            environment_log_level,
            int,
        ):
            raise ValueError(
                "Invalid logging level for "
                f"{__name__!r}: "
                f"{environment_log_level_name!r}."
            )

        return cls(
            max_episode_steps=(
                resolved_max_episode_steps
            ),
            reward_config=reward_config,
            startscript_config=(
                startscript_config
            ),
            experiment_directory=experiment_directory,
            environment_id=environment_id,
            environment_log_level=environment_log_level
        )


    def reset(
        self,
    ) -> Tuple[Any, Dict[str, Any]]:
        self.terminated = False
        self.truncated = False
        self.episode_step = 0

        self.current_team_index = 0
        self.current_team_id = (
            self.unbarable_ai_team_ids[0]
        )

        self.reward_initialized_teams.clear()
        # TODO replace with pool
        if self.session is None:
            self.session = EngineSession(
                self.session_cfg,
                self.end_of_session,
            )
            self.session.start()

        self.logger.info(
            "Engine session started. Waiting for first "
            "handleEventUpdate from team %d...",
            self.current_team_id,
        )

        self.session.wait_for_next_update(
            team_id=self.current_team_id,
            timeout=60.0,
        )

        snapshot = self._read_engine_snapshot(
            team_id=self.current_team_id,
        )

        outcome = self._evaluate_engine_status(
            snapshot.status
        )

        reward_calculator = (
            self.reward_calculators[
                self.current_team_id
            ]
        )

        reward_calculator.reset(
            snapshot.units
        )

        self.reward_initialized_teams.add(
            self.current_team_id
        )

        observation = (
            self._create_observation_dictionary(
                snapshot.units
            )
        )

        info = {
            "current_team_id": self.current_team_id,
            "acting_team_id": None,
            "reward_team_id": None,
            "episode_step": self.episode_step,
            "max_episode_steps": (
                self.max_episode_steps
            ),
            "reward_state_initialized": (
                reward_calculator.initialized
            ),
            "episode_outcome": (
                outcome.value
                if outcome is not None
                else None
            ),
            "unit_def_ids": snapshot.unit_def_ids,
        }

        return observation, info

    def step(
        self,
        actions: List[bar_ai.Action],
    ):
        assert self.session is not None

        acting_team_id = self.current_team_id

        # Actions in das Shared Memory des aktuell
        # blockierenden Teams schreiben.
        self._update_actions(
            actions=actions,
            team_id=acting_team_id,
        )

        # Aktuellen Player freigeben.
        self.session.ack_update(
            team_id=acting_team_id
        )

        # Danach erreicht die Engine den nächsten
        # UnBARableAI-Callback.
        next_team_id = self._next_team_id()

        self.session.wait_for_next_update(
            team_id=next_team_id,
            timeout=60.0,
        )

        self.current_team_id = next_team_id

        # Eine vollständige Match-Runde ist abgeschlossen,
        # sobald wieder das erste Team an der Reihe ist.
        if (
            self.current_team_index == 0
        ):
            self.episode_step += 1

        snapshot = self._read_engine_snapshot(
            team_id=self.current_team_id,
        )

        outcome = self._evaluate_engine_status(
            snapshot.status
        )

        terminated = self.terminated
        truncated = (
            False
            if terminated
            else self.truncated
        )


        reward_calculator = (
            self.reward_calculators[
                self.current_team_id
            ]
        )

        if (
            self.current_team_id
            not in self.reward_initialized_teams
        ):
            reward_calculator.reset(
                snapshot.units
            )

            self.reward_initialized_teams.add(
                self.current_team_id
            )

            # Beim ersten Update dieses Teams existiert
            # noch kein vorheriger Zustand für eine
            # Reward-Differenz.
            reward = 0.0
        else:
            reward = reward_calculator.calculate(
                units=snapshot.units,
                terminated=terminated,
                truncated=truncated,
                outcome=outcome,
            )

        observation = (
            self._create_observation_dictionary(
                snapshot.units
            )
        )

        info = {
            "acting_team_id": acting_team_id,
            "current_team_id": self.current_team_id,

            "reward_team_id": self.current_team_id,

            "episode_step": self.episode_step,
            "terminated": terminated,
            "truncated": truncated,
            "episode_outcome": (
                outcome.value
                if outcome is not None
                else None
            ),
            "reward": reward,
            "reward_info": (
                reward_calculator.last_info
            ),
        }

        if terminated or truncated:
            terminal_snapshots = self._collect_terminal_updates(
                first_team_id=self.current_team_id,
                timeout=30.0,
            )
        if truncated:
            self.logger.warning("Episode truncated")

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    def close(self):
        """
        Closes the engine session and assigns none to the session member

        Parameters
        ----------
        self : BAR_Environment

        Returns
        -------
        """
        if self.session is not None:
            self.session.stop()
            self.session = None

    def __del__(self):
        """
        Closes the engine session if possible using close()

        Parameters
        ----------
        self : BAR_Environment

        Returns
        -------
        """
        try:
            self.close()
        except Exception:
            pass

    def end_of_session(self, return_code: int):
        """
        is called when the engine session ends

        Parameters
        ----------
        return_code : int
            The exit code of the engine process.
        """
        if return_code == 0:
            self.terminated = True
        else:
            self.truncated = True

    def _create_observation_dictionary(self, unit_list: List[bar_ai.UnitData]):
        """
        A dictionary with numpy arrays with all info is being created. The np arrays 

        Parameters
        ----------
        unit_list: List[bar_ai.UnitData]
            the units in read from the shared memory
        
        Return
        ------
        dictionary : dict
            a dict where every agent is a key and the data is a numpy array with the infos from the UniData
        """
        self.logger.debug(unit_list)

        dictionary = {f"agent_{n}": np.asarray(agent) for n, agent in enumerate(unit_list)}
        return dictionary

    def _update_actions(
        self,
        actions: List[bar_ai.Action],
        team_id: int,
    ) -> None:
        """
        Update the actions in the shared memory belonging
        to one UnBARableAI team.
        """
        assert self.session is not None

        shared_memory = (
            self.session.get_shared_memory(
                team_id=team_id
            )
        )

        action_serializable_ids = shared_memory.get_action_ids()

        num_ids = len(
            action_serializable_ids
        )
        num_actions = len(actions)

        if num_actions > num_ids:
            self.logger.error(
                "Received %d actions for team %d but "
                "only %d slots are available. "
                "The last %d actions will be discarded.",
                num_actions,
                team_id,
                num_ids,
                num_actions - num_ids,
            )

        for action_id, action in zip(
            action_serializable_ids,
            actions,
        ):
            action_team_id = int(
                getattr(
                    action,
                    "team_id",
                    getattr(
                        action,
                        "teamId",
                        team_id,
                    ),
                )
            )

            if action_team_id != team_id:
                raise ValueError(
                    "Action belongs to the wrong team: "
                    f"expected={team_id}, "
                    f"received={action_team_id}."
                )

            shared_memory.update_action(
                action_id,
                action,
            )

        for action_id in (
            action_serializable_ids[
                num_actions:
            ]
        ):
            shared_memory.update_action(
                action_id,
                None,
            )

    def _read_engine_snapshot(
        self,
        team_id: int,
    ) -> EngineSnapshot:
        assert self.session is not None

        shared_memory = (
            self.session.get_shared_memory(
                team_id=team_id
            )
        )

        units =  shared_memory.read_all_units()
        status = shared_memory.get_engine_status()
        unit_def_ids = shared_memory.get_unit_def_ids()

        return EngineSnapshot(
            units=units,
            status=status,
            unit_def_ids=unit_def_ids,
        )

    def _evaluate_engine_status(
        self,
        status: bar_ai.EngineStatus,
    ) -> Optional[EpisodeOutcome]:
        """Evaluate one engine status and update the episode state."""
        if status in TRUNCATED_STATUSES:
            self.truncated = True

            self.logger.info(
                "episode_outcome=%s engine_status=%s",
                None,
                getattr(status, "name", str(status)),
            )

            return None

        if status == bar_ai.EngineStatus.GAME_WON:
            self.terminated = True
            outcome = EpisodeOutcome.WON

            self.logger.info(
                "episode_outcome=%s engine_status=%s",
                outcome.value,
                status.name,
            )

            return outcome

        if status == bar_ai.EngineStatus.GAME_LOST:
            self.terminated = True
            outcome = EpisodeOutcome.LOST

            self.logger.info(
                "episode_outcome=%s engine_status=%s",
                outcome.value,
                status.name,
            )

            return outcome

        if status in RUNNING_STATUSES:
            self.logger.debug(
                "episode_outcome=%s engine_status=%s",
                None,
                status.name,
            )

            return None

        self.truncated = True

        self.logger.error(
            "episode_outcome=%s engine_status=%s reason=unhandled_status",
            None,
            getattr(status, "name", str(status)),
        )

        return

    def _next_team_id(self) -> int:
        self.current_team_index = (
            self.current_team_index + 1
        ) % len(self.unbarable_ai_team_ids)

        return self.unbarable_ai_team_ids[
            self.current_team_index
        ]

    def _collect_terminal_updates(self, *, first_team_id: int, timeout: float = 5.0) -> dict[int, EngineSnapshot]:
        """
        Collect and acknowledge the terminal update from every UnBARableAI.

        Lua sends terminal message synchronously. Each AI's terminal gRPC request blocks until Python acknowledges it.
        Consequently, every update must be acknowledged before Lua can send the next one and eventually call Spring.GameOver().
        """
        assert self.session is not None
        deadline = time.monotonic() + timeout

        terminal_snapshots: dict[int, EngineSnapshot] = {}

        # The update belonging to first_team_id has already been received by step()
        first_snapshot = self._read_engine_snapshot(team_id=first_team_id)
        if first_snapshot.status not in TERMINATED_STATUSES | TRUNCATED_STATUSES:
            raise RuntimeError(
                "Terminal-update collection started with a non-terminal status:"
                f"team_id={first_team_id}, status={first_snapshot.status.name}"
            )
        terminal_snapshots[first_team_id] = first_snapshot

        self.session.ack_update(team_id=first_team_id)

        remaining_team_ids = [team_id for team_id in self.unbarable_ai_team_ids if team_id != first_team_id]

        for team_id in remaining_team_ids:
            while True:
                remaining_timeout = deadline - time.monotonic()

                if remaining_timeout <= 0:
                    raise TimeoutError("Time out while collecting terminal updates from all AIs")

                self.session.wait_for_next_update(team_id=team_id, timeout=remaining_timeout)
                snapshot = self._read_engine_snapshot(team_id=team_id)

                if snapshot.status in TERMINATED_STATUSES | TRUNCATED_STATUSES:
                    terminal_snapshots[team_id] = snapshot
                    self.session.ack_update(team_id=team_id)
                    break
                else:
                    self.logger.warning("Received non-terminal update in one of the AIs")
                    self.session.ack_update(team_id=team_id)

        return terminal_snapshots

```

# Datei: ./src/environment/unit_data_memory.py
```py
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


class UnitMemory:
    """
    Remembers copies of UnitData objects across LOS changes.

    If an enemy disappears from the current observation, its latest UnitData
    remains stored. Disappearance is interpreted as LOS loss, not death.
    """
    def __init__(
        self,
        training_team_id: int,
        enemy_team_ids: Iterable[int],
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

    def reset(
        self,
        visible_units: Iterable[bar_ai.UnitData],
        step: int = 0,
    ) -> None:
        """Reset memory at the start of an episode."""
        self._enemies.clear()
        self._current_step = int(step)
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
        if step is None:
            self._current_step += 1
        else:
            self._current_step = int(step)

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

        logger.debug(
            "UnitMemory step=%d: visible=%d, hidden=%d, remembered=%d",
            self._current_step,
            self.visible_enemy_count,
            self.hidden_enemy_count,
            self.remembered_enemy_count,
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
```

# Datei: ./src/environment/engine_session.py
```py
import logging
import os
import signal
import subprocess
import threading
import time
import uuid

from dataclasses import dataclass, field
from pathlib import Path
from pprint import pformat
from typing import Optional, Dict, Any, List, Callable

import bar_ai
from src.environment.grpc_server import UnBARableAIGRPCServer
from bar_ai import SharedMemory
from src.environment.startscript_builder import StartScriptConfig, EngineMode, StartScriptBuilder

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineSessionConfig:
    """
    All configuration parameters for an EngineSession,
    stdout is output stream for the engine's output, can be None (Terminal output), a file path, or subprocess.PIPE
    stderr is output stream for the engine's error output, can be None (Terminal output), a file path, or subprocess.PIPE
    """
    engine_id: int
    unbarable_ai_team_ids: tuple[int, ...]
    startscript_config: StartScriptConfig

    repo_root: Path = Path(__file__).resolve().parents[3]
    engine_root: Path = repo_root / "RecoilEngine"
    isolation_dir: Path = Path("~/bar-data/").expanduser()

    write_dir: Path = field(init=False)

    engine_exe: Path = field(init=False)
    config_file: Path = engine_root / "config" / "test_fast.cfg"
    startscript: Path = field(init=False)

    # TODO change to write_dir/engine_stdout/err.log
    default_stdout: int | str | Path = field(init=False)
    default_stderr: int | str | Path = field(init=False)

    merge_stderr_to_stdout: bool = False

    def __post_init__(self) -> None:
        write_dir = (
            self.isolation_dir
            / "instances"
            / f"engine-{self.engine_id:03d}"
        )

        object.__setattr__(
            self,
            "write_dir",
            write_dir,
        )

        default_stdout = (write_dir / "stdout.log")
        default_stderr = (write_dir / "stdout.log")

        object.__setattr__(
            self,
            "default_stdout",
            default_stdout,
        )

        object.__setattr__(
            self,
            "default_stderr",
            default_stderr,
        )

        executable_name = self._get_executable_name()

        object.__setattr__(
            self,
            "engine_exe",
            self.engine_root
            / "build-amd64-linux"
            / "install"
            / executable_name,
        )

        object.__setattr__(
            self,
            "startscript",
            write_dir / "startscript.txt",
        )

        self.validate()
        self.ensure_write_dir()

    def validate(self) -> None:
        if not self.repo_root.is_dir():
            raise ValueError(f"Repository root does not exist: {self.repo_root}")
        if not self.isolation_dir.is_dir():
            raise ValueError(f"Isolation directory does not exist: {self.isolation_dir}")
        if not self.engine_exe.is_file():
            raise ValueError(f"Engine executable does not exist: {self.engine_exe}")
        if not os.access(self.engine_exe, os.X_OK):
            raise PermissionError(f"Engine is not executable: {self.engine_exe}")

    def ensure_write_dir(self) -> None:
        """
        Checks that a directory isolation_dir / "instances" / "engine-{self.engine_id}" exists        
        Creates if it doesn't exist yet.
        """
        instances_dir = self.write_dir.resolve().parents[0]
        if not instances_dir.is_dir():
            Path.mkdir(instances_dir)

        if not self.write_dir.is_dir():
            Path.mkdir(self.write_dir)

    def _get_executable_name(self) -> str:
        mode = self.startscript_config.mode

        if mode is EngineMode.TRAINING:
            return "spring-headless"

        if mode is EngineMode.PLAY_AGAINST_HUMAN:
            return "spring"

        raise ValueError(
            f"Unsupported engine mode: {mode!r}"
        )


class EngineSession:
    def __init__(
        self,
        cfg: EngineSessionConfig,
        on_exit: Optional[Callable[[int], None]] = None,
    ):
        self.cfg: EngineSessionConfig = cfg

        self.on_exit = on_exit

        self.proc: subprocess.Popen | None = None

        self.stdout = self.cfg.default_stdout
        self.stderr = self.cfg.default_stderr
        self._stdout_handle: Optional[Any] = None
        self._stderr_handle: Optional[Any] = None

        self._monitor_thread: Optional[threading.Thread] = None

        self.shared_memories: Dict[int, SharedMemory] = {}
        self.grpc_servers: Dict[int, UnBARableAIGRPCServer] = {}

        for team_id in cfg.unbarable_ai_team_ids:
            grpc_server = UnBARableAIGRPCServer()
            grpc_server.start()
            self.grpc_servers[team_id] = grpc_server

    def wait_for_next_update(
        self,
        team_id: int,
        timeout: Optional[float] = None,
    ) -> None:
        if team_id not in self.grpc_servers:
            raise ValueError(
                f"No gRPC server configured for team_id={team_id}"
            )

        wait_status = self.grpc_servers[
            team_id
        ].wait_for_next_update(
            timeout=timeout,
        )

        if wait_status == "timeout":
            raise TimeoutError(
                f"No handleEventUpdate for team_id={team_id}. Timeout."
            )

        if wait_status == "stopped":
            raise RuntimeError(
                f"gRPC server for team_id={team_id} stopped unexpectedly."
            )


    def ack_update(self, team_id: int) -> None:
        if team_id not in self.grpc_servers:
            raise ValueError(
                f"No gRPC server configured for team_id={team_id}"
            )

        self.grpc_servers[
            team_id
        ].ack_update()

    def start(self):
        """
        Starts the engine process if it is not already running.

        After creating the engine process, it starts the gRPC-Server and creates the shared-memory.
        See _initialize_shms for an explanation on the shared-memory creation.

        Returns
        -------
        info : Dict[str, Any]
            Information about the engine process, including PID, command line, working directory, write directory,
            running status, and exit code.
        """
        if self.is_running():
            return self.info()

        self._create_startscript()

        cmd = self._get_build_cmd()

        stdout = self._resolve_stream(self.stdout)
        stderr = self._resolve_stream(self.stderr)

        self._stdout_handle = stdout if hasattr(stdout, "close") else None
        self._stderr_handle = stderr if hasattr(stderr, "close") else None

        if self.cfg.merge_stderr_to_stdout:
            stderr = subprocess.STDOUT

        self._initialize_shms()

        # Create environment for engine
        env = os.environ.copy()

        for team_id, shared_memory in self.shared_memories.items():
            env[
                f"UNBARABLEAI_SHM_NAME_{team_id}"
            ] = shared_memory.get_name()

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.cfg.engine_root),
            stdout=stdout,
            stderr=stderr,
            env=env,
            start_new_session=True,
            text=True if (stdout == subprocess.PIPE or stderr == subprocess.PIPE) else False,
            bufsize=1,
        )

        self._monitor_thread = threading.Thread(
            target=self._monitor_process,
            args=(self.proc,),
            name="engine-process-monitor",
            daemon=True,
        )

        self._monitor_thread.start()

        logger.info("Engine process started: %s", pformat(self.info()))
        return self.info()

    def _create_startscript(self) -> None:
        builder = StartScriptBuilder(
            self.cfg.startscript_config
        )

        startscript_path = builder.write(
            self.cfg.startscript
        )

        logger.info(
            "Created %s startscript for engine %03d: %s",
            self.cfg.startscript_config.mode.value,
            self.cfg.engine_id,
            startscript_path,
        )

    def stop(self) -> None:
        """
        Beendet die Engine und schließt ihre Ausgabestreams.
        """

        try:
            if self.proc is None:
                return

            if self.proc.poll() is not None:
                self.proc.wait()
                logger.info("Engine process already exited ")
                return

            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

            try:
                self.proc.wait(timeout=5)
                logger.info("Engine process terminated gracefully (in EngineSession.stop())")
            except subprocess.TimeoutExpired:
                logger.warning("Engine process did not terminate gracefully, forcing termination...")
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass

                self.proc.wait()

        finally:
            self.proc = None
            self._close_streams()

            for grpc_server in self.grpc_servers.values():
                grpc_server.stop()

            for shared_memory in self.shared_memories.values():
                SharedMemory.remove(
                    shared_memory.get_name()
                )

            self.shared_memories.clear()
            logger.info("Engine Session stop called, process terminated and streams closed.")

    def wait_for_engine_status(
        self,
        expected_status: bar_ai.EngineStatus,
        timeout: float,
        poll_interval: float = 0.05,
    ) -> bool:
        """
        Wait until every UnBARableAI shared memory has reached
        the expected engine status.
        """
        if not self.is_running():
            raise RuntimeError(
                "Cannot wait for engine status if the "
                "engine is not running."
            )

        if not self.shared_memories:
            raise RuntimeError(
                "Cannot wait for engine status because "
                "no shared memories are initialized."
            )

        deadline = time.monotonic() + timeout

        last_statuses: Dict[
            int,
            bar_ai.EngineStatus,
        ] = {}

        while time.monotonic() < deadline:
            if not self.is_running():
                raise RuntimeError(
                    "Engine exited while waiting for "
                    f"{expected_status}; "
                    f"exit code: {self.exit_code()}"
                )

            last_statuses = {
                team_id: shared_memory.get_engine_status()
                for team_id, shared_memory
                in self.shared_memories.items()
            }

            if all(
                status == expected_status
                for status in last_statuses.values()
            ):
                return True

            time.sleep(
                poll_interval
            )

        logger.error(
            "Engine %03d did not reach status %s "
            "for all UnBARableAI teams within %.2f seconds. "
            "Last statuses: %s",
            self.cfg.engine_id,
            getattr(
                expected_status,
                "name",
                str(expected_status),
            ),
            timeout,
            {
                team_id: getattr(
                    status,
                    "name",
                    str(status),
                )
                for team_id, status
                in last_statuses.items()
            },
        )

        return False


    def is_running(self) -> bool:
        """
        Checks if the engine process is currently running.

        Returns
        -------
        bool:
            True if the engine process is running, False otherwise.
        """
        return self.proc is not None and self.proc.poll() is None

    def get_engine_id(self) -> int:
        return self.cfg.engine_id

    @property
    def process_id(self) -> int | None:
        return None if self.proc is None else self.proc.pid

    def exit_code(self) -> Optional[int]:
        """
        Returns the exit code of the engine process if it has terminated, or None if it is still running.

        Returns
        -------
        Optional[int]:
            The exit code of the engine process, or None if it is still running.
        """
        if self.proc is None:
            return None
        return self.proc.poll()

    def info(self) -> Dict[str, Any]:
        """
        Returns information about the engine process
        
        Returns
        -------
        Dict[str, Any]:
            Information about the engine process, including PID, command line, working directory, write directory,
            running status, and exit code.
        """
        return {
            "pid": None if self.proc is None else self.proc.pid,
            "cmd": self._get_build_cmd(),
            "cwd": str(self.cfg.engine_root),
            "isolation_dir": str(self.cfg.isolation_dir),
            "write_dir": str(self.cfg.write_dir),
            "log_file": self.stdout,
            "running": self.is_running(),
            "exit_code": self.exit_code(),
        }

    def get_shared_memory(
        self,
        team_id: int,
    ) -> SharedMemory:
        if team_id not in self.shared_memories:
            raise ValueError(
                "No shared memory configured for "
                f"team_id={team_id}"
            )

        return self.shared_memories[
            team_id
        ]
    
    def _initialize_shms(self) -> None:
        for team_id in self.cfg.unbarable_ai_team_ids:
            grpc_server = self.grpc_servers[team_id]

            assert grpc_server.port is not None

            shared_memory_name = f"/bar_ai_{uuid.uuid4().hex}"
            
            training_team_id = (
                self.cfg.startscript_config.training_team_id
            )

            if team_id == training_team_id:
                num_ally_units = (
                    self.cfg.startscript_config.number_of_agents
                )
                num_enemy_units = (
                    self.cfg.startscript_config.number_of_enemies
                )
            else:
                num_ally_units = (
                    self.cfg.startscript_config.number_of_enemies
                )
                num_enemy_units = (
                    self.cfg.startscript_config.number_of_agents
                )

            self.shared_memories[team_id] = (
                SharedMemory.create(
                    name=shared_memory_name,
                    status=bar_ai.EngineStatus.STARTING,
                    connection=bar_ai.GrpcConnection(
                        grpc_server.port
                    ),
                    initial_num_ally_units= num_ally_units,
                    initial_num_enemy_units= num_enemy_units,
                )
            )


    def _monitor_process(self, proc: subprocess.Popen) -> None:
        """
        Wartet auf das Engine-Ende und ruft den Exit-Handler auf.

        Parameters
        ----------
        proc : subprocess.Popen
            The engine process to monitor.
        """
        return_code = proc.wait()

        logger.info("Engine process exited with return code: %s" " (0 = regular exit, -15 = SIGTERM, -9 = SIGKILL)", return_code)

        if self.on_exit is not None:
            self.on_exit(return_code)

    def _get_build_cmd(self) -> List[str]:
        """
        builds the command line to start the engine process, based on the configuration parameters.

        Parameters
        ----------
        None

        Returns
        -------
        List[str]:
            the command line as a list of strings, suitable for passing to subprocess.Popen
        """
        # TODO: The config seems to be opened as writeable but is shared across engine's when used within a pool.
        # Maybe required to copy to instance_dir or something.
        return [
            str(self.cfg.engine_exe),
            "--isolation-dir", str(self.cfg.isolation_dir),
            "--write-dir", str(self.cfg.write_dir),
            "--config", str(self.cfg.config_file),
            str(self.cfg.startscript),
        ]


    def _resolve_stream(self, stream_spec: int | str | Path):
        """
        Resolves a stream specification to an actual stream object or None.

        Parameters
        ----------
        stream_spec : None | int | str | Path
            The stream specification. Can be:
            - None: Use the default stream (Terminal output).
            - int: Use the specified file descriptor (e.g., subprocess.PIPE).
            - str or Path: Use the specified file path. The file will be created if it does not exist.

        Returns
        -------
        None | int | BinaryIO
        The resolved stream that can be passed to subprocess.Popen.
        """
        if stream_spec == subprocess.PIPE:
            return subprocess.PIPE
        if isinstance(stream_spec, (str, Path)):
            p = Path(stream_spec).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            return open(p, "wb")
        return stream_spec

    def _close_streams(self):
        """
        closes the stdout and stderr streams if they were opened by this session.
        """
        try:
            if self._stdout_handle:
                self._stdout_handle.close()
        finally:
            self._stdout_handle = None

        try:
            if self._stderr_handle and self._stderr_handle is not self._stdout_handle:
                self._stderr_handle.close()
        finally:
            self._stderr_handle = None


@dataclass(frozen=True)
class EngineSessionFactory:
    startscript_config: StartScriptConfig
    unbarable_ai_team_ids: tuple[int, ...]

    def __call__(self, engine_id: int) -> EngineSession:
        session_config = EngineSessionConfig(
            engine_id=engine_id,
            startscript_config=self.startscript_config,
            unbarable_ai_team_ids=self.unbarable_ai_team_ids,
        )

        return EngineSession(cfg=session_config)

```

# Datei: ./src/environment/reward.py
```py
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
        reward = (
            config.damage_enemy_coef * enemy_damage_done
            - config.damage_own_coef * own_damage_taken
            + config.enemy_kill * enemy_kills
            - config.own_death * own_deaths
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
```

# Datei: ./src/environment/environmentpool.py
```py
import json
import logging
from pathlib import Path
from typing import Any

from src.environment.bar_environment import BAR_Environment


class EnvironmentPool:
    def __init__(self, config_path: Path):
        with open(config_path,"r") as config_data:
            self.data = json.load(config_data)
        self.path = config_path
        self.environments: list[BAR_Environment] = []
        self.logger = logging.getLogger(__name__)
        self.logger.info("Created Environmentpool")

    def initialize_environements(self):
        logging.info("Initializing Environments")
        self.environments = []
        for i in range(self.data["training"]["number_of_environments"]):
            self.environments.append(BAR_Environment.from_config(self.path, environment_id=i))

    def close_environements(self):
        while self.environments:
            environment = self.environments[-1]
            try:
                environment.close()
                self.logger.debug("env.close() done")
            except Exception as close_err:
                self.logger.warning("env.close(), error: %s", close_err)
            finally:
                self.environments.pop()
                self.logger.debug("removed environment from list")

    def step_through(self):
        return 0



```

# Datei: ./src/environment/engine_pool.py
```py
import logging
import queue
import threading
import time

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Mapping, Any

import bar_ai
from src.environment.engine_session import EngineSession, EngineSessionFactory
from src.environment.startscript_builder import (
    EngineMode,
    StartScriptConfig,
)

class SessionState(Enum):
    """
    The state of an engine session within the pool.

    Only sessions in READY should be in the ready queue.
    """
    STARTING = auto()
    READY = auto()
    AVAILABLE = auto()
    LEASED = auto()
    RECYCLING = auto()
    FAILED = auto()
    STOPPED = auto()

@dataclass
class PoolSlot:
    """
    A slot within the pool, essentially used to associate a SessionState with an EngineSession.
    """
    session: EngineSession
    state: SessionState

class EngineSessionPool:
    def __init__(self, pool_size: int, session_factory: Callable[[int], EngineSession], unbarable_ai_team_ids: tuple[int, ...]):
        self.pool_size: int = pool_size
        if self.pool_size <= 0:
            raise ValueError("Pool size must be greater than zero.")

        self._session_factory: Callable[[int], EngineSession] = session_factory
        self._unbarable_ai_team_ids: tuple[int, ...] = unbarable_ai_team_ids

        self._is_running: bool = False
        # TODO Currently only possible to close once, after start won't work
        self._closing: bool = False
        self._lock: threading.RLock = threading.RLock()

        self._engine_slots: dict[int, PoolSlot] = {}

        self._available_engines: queue.Queue[int] = queue.Queue(maxsize=self.pool_size)

        self._maintenance_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=pool_size,
            thread_name_prefix="engine-maintenance",
        )
        self._maintenance_futures: set[Future[None]] = set()


    def start(self) -> None:
        """
        Create all EngineSessions objects and start them asynchronously.

        This method returns after scheduling startup, meaning it does not wait for the actual
        initialization (loading the startscript etc).
        """
        with self._lock:
            if self._is_running:
                raise RuntimeError("Pool is already running")
            if self._closing:
                raise RuntimeError("Pool is currently closing and cannot be started.")

            self._is_running = True

            for slot_id in range(self.pool_size):
                session: EngineSession = self._session_factory(slot_id)

                engine_slot = PoolSlot(
                    session=session,
                    state=SessionState.STOPPED
                )
                self._engine_slots[slot_id] = engine_slot

                self._submit_maintenance(self._start_slot, slot_id)

    def close(self) -> None:
        """
        Stop accepting maintenance operations and wait for exisitng operations to finish.

        Calling close multiple times is allowed.
        """
        with self._lock:
            if self._closing:
                return
            self._closing = True
            self._is_running = False

        self._maintenance_executor.shutdown(wait=True, cancel_futures=True)

        # Copy the slots so we do not hold the pool lock while stopping potentially
        # slow external processes.
        with self._lock:
            slots = tuple(self._engine_slots.items())

        for slot_id, slot in slots:
            try:
                slot.session.stop()
            except Exception:
                logging.exception(f"Failed to close Engine at slot {slot_id}")
            finally:
                with self._lock:
                    slot.state = SessionState.STOPPED

    def acquire(self, timeout: float | None) -> EngineSession:
        with self._lock:
            if not self._is_running:
                raise RuntimeError("Pool has not yet been started")
            if self._closing:
                raise RuntimeError("Pool is closing")

        deadline = None if timeout is None else time.monotonic() + timeout

        while True:
            queue_timeout = None
            if deadline is not None:
                queue_timeout = deadline - time.monotonic()

                if queue_timeout <= 0:
                    raise TimeoutError(f"No engine session became available while waiting for {timeout} seconds.")

            try:
                slot_id: int = self._available_engines.get(timeout=queue_timeout)
            except queue.Empty as exception:
                raise TimeoutError("No engine session became available")

            with self._lock:
                if self._closing:
                    raise RuntimeError("Pool is closing")
                slot: PoolSlot = self._engine_slots[slot_id]

                assert slot.state == SessionState.AVAILABLE
                assert slot.session.is_running()
                assert slot.session.shared_memories

                for team_id in self._unbarable_ai_team_ids:
                    shared_memory = (
                        slot.session.get_shared_memory(
                            team_id=team_id
                        )
                    )

                    assert (
                        shared_memory.get_engine_status()
                        == bar_ai.EngineStatus.READY
                    )


                slot.state = SessionState.LEASED
                logging.info(f"Engine slot {slot_id} has been acquired")

                return slot.session

    def release(self, session: EngineSession) -> None:
        """
        Releases a previously acquired engine.

        This method obviously requires the session to actually have been LEASED. If so,
        it will put the slot state to RECYCLING and only after that asynchronously call
        "_recycle_slot" which will wait for the engine to become bar_ai.EngineStatus.READY.
        This is done to avoid race conditions, because otherwise the engine could be reacquired
        without having been recycled.
        """
        with self._lock:
            if not self._is_running or self._closing:
                raise RuntimeError("Pool is not running")

            slot_id = session.get_engine_id()
            try:
                slot = self._engine_slots[slot_id]
            except KeyError:
                raise ValueError("Session does not belong to this pool") from None

            if slot.session is not session:
                raise ValueError(
                    "Session does not belong to this pool"
                    "or mismatch between EngineSession id and slot id"
                )

            if slot.state is not SessionState.LEASED:
                raise RuntimeError(f"Cannot release session in state {slot.state.name}")

            if not session.is_running():
                slot.state = SessionState.FAILED
                logging.error(f"Released session at slot {slot_id} is no longer running")
                return

            slot.state = SessionState.RECYCLING
            self._submit_maintenance(self._recycle_slot, slot_id)

    def is_running(self) -> bool:
        with self._lock:
            return self._is_running

    def _start_slot(self, slot_id: int) -> None:
        """
        Maintenance-thread operator for starting the EngineSession at slot_id.

        Requires the engine to be in state STOPPED.
        """
        engine_slot = self._get_slot(slot_id)

        if engine_slot.state is not SessionState.STOPPED:
            raise RuntimeError(f"Engine at slot {slot_id} attempted to start while in state {engine_slot.state.name}")

        try:
            engine_slot.state = SessionState.STARTING
            _ = engine_slot.session.start()
        except BaseException as exception:
            engine_slot.state = SessionState.FAILED
            logging.exception(f"Engine at slot {slot_id} failed during startup.", exc_info=exception)
            return


        self._wait_for_ready(slot_id, timeout=20.0)

        if engine_slot.state is SessionState.FAILED:
            return

        self._publish_slot(slot_id)

    def _recycle_slot(self, slot_id: int) -> None:
        """
        Maintenance-thread operator for recycling an EngineSession at slot_id.

        Requires the engine to be in state RECYCLING before calling to avoid race conditions.
        """
        with self._lock:
            engine_slot = self._get_slot(slot_id)

            if engine_slot.state != SessionState.RECYCLING:
                raise RuntimeError(
                    "Can only recycle engines already in state RECYLING. "
                    f"Actual state: {engine_slot.state.name}"
                )

        self._wait_for_ready(slot_id, timeout=20.0)

        with self._lock:
            if engine_slot.state == SessionState.FAILED:
                return

        self._publish_slot(slot_id)


    def _get_slot(self, slot_id: int) -> PoolSlot:
        """
        Thread safe access to engine at slot_id
        """
        with self._lock:
            return self._engine_slots[slot_id]

    def _wait_for_ready(self, slot_id: int, timeout: float) -> None:
        """
        Maintenance-thread operator for waiting until the EngineSession is ready.

        Requires the engine to be either in STARTING or RECYCLING.
        """
        engine_slot = self._get_slot(slot_id)

        if engine_slot.state not in {SessionState.STARTING, SessionState.RECYCLING}:
            raise RuntimeError("Can only switch to ready from STARTING or RECYCLING state. "
                               f"Actual state: {engine_slot.state.name}")

        success: bool = engine_slot.session.wait_for_engine_status(
            bar_ai.EngineStatus.READY,
            timeout=timeout
        )

        if not success:
            logging.error(f"Engine at slot {slot_id} did not become ready in {timeout} seconds")
            engine_slot.state = SessionState.FAILED
            return

        engine_slot.state = SessionState.READY

    def _publish_slot(self, slot_id: int) -> None:
        """
        Put the Engine at slot_id into the Queue, making it available to acquire().

        This is the only method putting entries into the Queue.
        """
        with self._lock:
            engine_slot = self._get_slot(slot_id)

            if engine_slot.state is not SessionState.READY:
                raise RuntimeError(f"Engine at slot {slot_id} cannot be published, as it is not in {SessionState.READY.name}")
            if not engine_slot.session.is_running():
                raise RuntimeError(f"Engine at slot {slot_id} cannot be published, as it is not running.")

            engine_slot.state = SessionState.AVAILABLE
            # State changed before putting into queue as another thread might immediately try acquiring the slot.
            self._available_engines.put_nowait(slot_id)

        logging.info(f"Engine at slot {slot_id} available.")


    def _submit_maintenance(self, function: Callable[[int], None], slot_id: int) -> None :
        """
        Helper to execute functions using the ThreadPoolExecutor, i.e. schedule asynchronous calls.
        """
        future = self._maintenance_executor.submit(function, slot_id)
        with self._lock:
            self._maintenance_futures.add(future)

        def maintenance_completed(future: Future[None]) -> None:
            """
            Helper function used as a callback once the operation has finished.

            Simply discards the future, i.e. removes it from the set of _maintenance_futures
            and catches unhandeled errors.
            """
            with self._lock:
                self._maintenance_futures.discard(future)
            try:
                future.result()
            except BaseException:
                logging.exception(f"Unhandeled maintenaced error for Engine at slot {slot_id}.")

        future.add_done_callback(maintenance_completed)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        mode: EngineMode = EngineMode.TRAINING,
    ) -> "EngineSessionPool":
        startscript_config = (
            StartScriptConfig.from_config(
                config,
                mode=mode,
            )
        )

        if startscript_config.self_play:
            unbarable_ai_team_ids = (
                startscript_config.training_team_id,
                startscript_config.opponent_team_id,
            )
        else:
            unbarable_ai_team_ids = (
                startscript_config.training_team_id,
            )

        training_config = config.get(
            "training"
        )

        if not isinstance(
            training_config,
            Mapping,
        ):
            raise ValueError(
                "Configuration must contain a "
                "'training' object."
            )

        if (
            "number_of_engines"
            not in training_config
        ):
            raise ValueError(
                "Missing configuration key: "
                "'training.number_of_engines'."
            )


        pool_size = int(
            training_config[
                "number_of_engines"
            ]
        )

        if pool_size <= 0:
            raise ValueError(
                "'training.number_of_engines' must "
                "be greater than zero."
            )

        session_factory = EngineSessionFactory(
            startscript_config=startscript_config,
            unbarable_ai_team_ids=unbarable_ai_team_ids,
        )

        return cls(
            pool_size=pool_size,
            session_factory=session_factory,
            unbarable_ai_team_ids=unbarable_ai_team_ids
        )


```

# Datei: ./src/environment/startscript_builder.py
```py
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import os
import tempfile
from typing import Any, Mapping

class EngineMode(str, Enum):
    TRAINING = "training"
    PLAY_AGAINST_HUMAN = "play_against_human"

def _parse_unit_composition(
    value: Any,
    *,
    config_path: str,
) -> tuple[tuple[str, int], ...]:
    """
    Parse a JSON object such as:

        {
            "armpw": 4,
            "armrock": 2
        }

    The tuple representation is immutable and preserves
    the order from the JSON configuration.
    """
    if not isinstance(
        value,
        Mapping,
    ):
        raise ValueError(
            f"{config_path} must be a JSON object "
            "mapping unit names to counts."
        )

    if not value:
        raise ValueError(
            f"{config_path} must contain at least "
            "one unit type."
        )

    composition: list[
        tuple[str, int]
    ] = []

    for raw_unit_name, raw_count in (
        value.items()
    ):
        if not isinstance(
            raw_unit_name,
            str,
        ):
            raise ValueError(
                f"{config_path} contains a non-string "
                f"unit name: {raw_unit_name!r}."
            )

        unit_name = raw_unit_name.strip()

        if not unit_name:
            raise ValueError(
                f"{config_path} contains an empty "
                "unit name."
            )

        if any(
            character in unit_name
            for character in "\n\r;:{}|,"
        ):
            raise ValueError(
                "Invalid unit name in "
                f"{config_path}: {unit_name!r}."
            )

        if (
            not isinstance(raw_count, int)
            or isinstance(raw_count, bool)
        ):
            raise ValueError(
                f"{config_path}.{unit_name} must "
                "be an integer."
            )

        if raw_count <= 0:
            raise ValueError(
                f"{config_path}.{unit_name} must "
                "be greater than zero."
            )

        composition.append(
            (
                unit_name,
                raw_count,
            )
        )

    return tuple(
        composition
    )

@dataclass(frozen=True)
class StartScriptConfig:
    mode: EngineMode = EngineMode.TRAINING
    own_units: tuple[
        tuple[str, int],
        ...
    ] = (
        (
            "armpw",
            3,
        ),
    )

    enemy_units: tuple[
        tuple[str, int],
        ...
    ] = (
        (
            "armpw",
            3,
        ),
    )
    spawn_spacing: int = 80

    training_team_id: int = 0
    opponent_team_id: int = 1
    self_play: bool = False

    update_interval_frames: int = 2
    move_step_size: float = 100.0
    first_update_frame: int = 2
    max_steps: int = 1024

    human_player_name: str = "Human"

    @property
    def number_of_agents(
        self,
    ) -> int:
        return sum(
            count
            for _, count
            in self.own_units
        )


    @property
    def number_of_enemies(
        self,
    ) -> int:
        return sum(
            count
            for _, count
            in self.enemy_units
        )

    @property
    def unit_def_names(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    unit_name
                    for unit_name, _ in (
                        self.own_units + self.enemy_units
                    )
                }
            )
        )


    @property
    def own_unit_names(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            unit_name
            for unit_name, _
            in self.own_units
        )


    @property
    def enemy_unit_names(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            unit_name
            for unit_name, _
            in self.enemy_units
        )


    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        mode: EngineMode,
    ) -> "StartScriptConfig":
        if not isinstance(
            mode,
            EngineMode,
        ):
            raise TypeError(
                "mode must be an EngineMode."
            )

        engine_config = config.get(
            "engine",
            {},
        )

        if not isinstance(
            engine_config,
            Mapping,
        ):
            raise ValueError(
                "'engine' must be a JSON object."
            )

        ai_config = engine_config.get(
            "ai_options",
            {},
        )

        if not isinstance(
            ai_config,
            Mapping,
        ):
            raise ValueError(
                "'engine.ai_options' must be "
                "a JSON object."
            )

        human_config = engine_config.get(
            "human_player",
            {},
        )

        if not isinstance(
            human_config,
            Mapping,
        ):
            raise ValueError(
                "'engine.human_player' must be "
                "a JSON object."
            )

        units_config = engine_config.get(
            "units"
        )

        if not isinstance(
            units_config,
            Mapping,
        ):
            raise ValueError(
                "'engine.units' must be a JSON object "
                "containing 'own' and 'enemy'."
            )

        own_units = _parse_unit_composition(
            units_config.get(
                "own"
            ),
            config_path="engine.units.own",
        )

        enemy_units = _parse_unit_composition(
            units_config.get(
                "enemy"
            ),
            config_path="engine.units.enemy",
        )

        training_config = config.get("training", {})


        startscript_config = cls(
            mode=mode,
            own_units=own_units,
            enemy_units=enemy_units,
            spawn_spacing=int(
                engine_config.get(
                    "spawn_spacing",
                    80,
                )
            ),
            training_team_id=int(
                engine_config.get(
                    "training_team_id",
                    0,
                )
            ),
            opponent_team_id=int(
                engine_config.get(
                    "opponent_team_id",
                    1,
                )
            ),
            self_play=config.get(
                "self_play",
                False,
            ),
            update_interval_frames=int(
                ai_config.get(
                    "update_interval_frames",
                    2,
                )
            ),
            move_step_size=float(
                ai_config.get(
                    "move_step_size",
                    100.0,
                )
            ),
            first_update_frame=int(
                ai_config.get(
                    "first_update_frame",
                    2,
                )
            ),
            max_steps=int(
                training_config.get("maximum_steps", 1024)
            ),
            human_player_name=human_config.get(
                "name",
                "Human",
            ),
        )

        startscript_config.validate()

        return startscript_config

    def validate(self) -> None:
        if not isinstance(self.self_play, bool):
            raise TypeError(
                "self_play must be a boolean value"
            )

        if not self.own_units:
            raise ValueError(
                "own_units must contain at least "
                "one unit type."
            )

        if not self.enemy_units:
            raise ValueError(
                "enemy_units must contain at least "
                "one unit type."
            )

        if self.number_of_agents < 1:
            raise ValueError(
                "The own-unit composition must spawn "
                "at least one unit."
            )

        if self.number_of_enemies < 1:
            raise ValueError(
                "The enemy-unit composition must spawn "
                "at least one unit."
            )

        for composition_name, composition in (
            (
                "own_units",
                self.own_units,
            ),
            (
                "enemy_units",
                self.enemy_units,
            ),
        ):
            seen_unit_names: set[str] = set()

            for unit_name, count in composition:
                if (
                    not isinstance(unit_name, str)
                    or not unit_name.strip()
                ):
                    raise ValueError(
                        f"{composition_name} contains "
                        "an invalid unit name."
                    )

                if any(
                    character in unit_name
                    for character in "\n\r;:{}|,"
                ):
                    raise ValueError(
                        f"Invalid unit name in "
                        f"{composition_name}: "
                        f"{unit_name!r}."
                    )

                if unit_name in seen_unit_names:
                    raise ValueError(
                        f"Duplicate unit name in "
                        f"{composition_name}: "
                        f"{unit_name!r}."
                    )

                seen_unit_names.add(
                    unit_name
                )

                if (
                    not isinstance(count, int)
                    or isinstance(count, bool)
                    or count <= 0
                ):
                    raise ValueError(
                        f"Invalid count for "
                        f"{composition_name}.{unit_name}: "
                        f"{count!r}."
                    ) 

        if self.spawn_spacing <= 0:
            raise ValueError(
                "spawn_spacing must be greater than 0"
            )

        if self.update_interval_frames < 1:
            raise ValueError(
                "update_interval_frames must be at least 1"
            )

        if self.first_update_frame < 0:
            raise ValueError(
                "first_update_frame must not be negative"
            )

        if self.move_step_size <= 0:
            raise ValueError(
                "move_step_size must be greater than 0"
            )

        if (
            not self.human_player_name
            or any(
                char in self.human_player_name
                for char in '\n\r;{}"'
            )
        ):
            raise ValueError(
                f"Invalid human player name: "
                f"{self.human_player_name!r}"
            )


class StartScriptBuilder:
    """
    Creates a BAR/Recoil startscript for one EngineSession.

    Only selected gameplay values are configurable. Engine-critical values,
    such as the map, speed settings, start positions and team assignments,
    are fixed in the templates below.
    """

    def __init__(self, cfg: StartScriptConfig):
        cfg.validate()
        self.cfg = cfg

    def build(self) -> str:
        if self.cfg.mode == EngineMode.TRAINING:
            return self._build_training_script()

        if self.cfg.mode == EngineMode.PLAY_AGAINST_HUMAN:
            return self._build_human_script()

        raise ValueError(
            f"Unsupported engine mode: {self.cfg.mode}"
        )

    def write(self, destination: Path) -> Path:
        """
        Writes the startscript atomically.

        Atomic writing prevents the engine from observing a partially written
        startscript if sessions are started concurrently.
        """
        destination = destination.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)

        content = self.build()

        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            text=True,
        )

        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())

            os.replace(tmp_name, destination)
        except Exception:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise

        return destination

    def _format_unit_def_names(self) -> str:
        return "|".join(
            self.cfg.unit_def_names
        ).replace(
            "\\",
            "\\\\",
        ).replace(
            '"',
            '\\"',
        )

    def _common_sections(self) -> str:
        unit_def_names = self._format_unit_def_names()

        return f"""\
    [allyTeam0]
    {{
        startrectright = 0.2;
        startrectbottom = 1;
        startrectleft = 0;
        numallies = 0;
        startrecttop = 0;
    }}

    [allyTeam1]
    {{
        startrectright = 1;
        startrectbottom = 1;
        startrectleft = 0.8;
        numallies = 0;
        startrecttop = 0;
    }}

    [team0]
    {{
        Side = Cortex;
        Handicap = 0;
        RgbColor = 1.0 0.2 0.2;
        AllyTeam = 0;
        TeamLeader = 0;
    }}

    [team1]
    {{
        Side = Cortex;
        Handicap = 0;
        RgbColor = 0.2 0.4 1.0;
        AllyTeam = 1;
        TeamLeader = 0;
    }}

    [ai0]
    {{
        Host = 0;
        IsFromDemo = 0;
        Name = "UnBARableAI";
        ShortName = "UnBARableAI";
        Team = {self.cfg.training_team_id};
        Version = stable;

        [Options]
        {{
            unbarable_update_interval_frames = {self.cfg.update_interval_frames};
            unbarable_move_step_size = {self.cfg.move_step_size};
            unbarable_first_update_frame = {self.cfg.first_update_frame};
            unbarable_unit_def_names = "{unit_def_names}";
        }}
    }}
"""

    def _training_opponent_section(self) -> str:
        """
        Builds the AI section for team 1.

        In self-play mode, team 1 is controlled by another UnBARableAI
        instance. Otherwise, SimpleAI remains the opponent.
        """
        unit_def_names = self._format_unit_def_names()

        if not self.cfg.self_play:
            return f"""\
    [ai1]
    {{
        Host = 0;
        IsFromDemo = 0;
        Name = "SimpleAI";
        ShortName = "SimpleAI";
        Team = {self.cfg.opponent_team_id};
    }}
"""

        return f"""\
    [ai1]
    {{
        Host = 0;
        IsFromDemo = 0;
        Name = "UnBARableAI";
        ShortName = "UnBARableAI";
        Team = {self.cfg.opponent_team_id};
        Version = stable;

        [Options]
        {{
            unbarable_update_interval_frames = {self.cfg.update_interval_frames};
            unbarable_move_step_size = {self.cfg.move_step_size};
            unbarable_first_update_frame = {self.cfg.first_update_frame};
            unbarable_unit_def_names = "{unit_def_names}";
        }}
    }}
"""

    def _modoptions(self, training: bool) -> str:
        if training:
            min_speed = "10000"
            max_speed = "100000"
            start_speed = "10000"
        else:
            min_speed = "0.1"
            max_speed = "20"
            start_speed = "1"

        agent_spawn = self._format_unit_spawn(
            self.cfg.own_units
        )

        enemy_spawn = self._format_unit_spawn(
            self.cfg.enemy_units
        )

        agent_allowed = self._format_allowed_units(
            self.cfg.own_units
        )

        enemy_allowed = self._format_allowed_units(
            self.cfg.enemy_units
        )

        return f"""\
    [modoptions]
    {{
        minSpeed = {min_speed};
        maxSpeed = {max_speed};
        startSpeed = {start_speed};
        deathmode = killall;

        rl_team1_spawn = {agent_spawn};
        rl_team1_allowed = {agent_allowed};

        rl_team2_spawn = {enemy_spawn};
        rl_team2_allowed = {enemy_allowed};

        unbarable_update_interval_frames = {self.cfg.update_interval_frames};
        unbarable_first_update_frame = {self.cfg.first_update_frame};
        unbarable_max_steps = {self.cfg.max_steps};

        rl_spawn_spacing = {self.cfg.spawn_spacing};
        rl_remove_initial = all;
        rl_remove_decorations = 0;
        rl_enforce_allowed = 1;
    }}
"""

    def _build_training_script(self) -> str:
        return (
            "[Game]\n"
            "{\n"
            f"{self._common_sections()}\n"
            f"{self._training_opponent_section()}\n"
            f"{self._modoptions(training=True)}\n"
            """\
    [player0]
    {
        IsFromDemo = 0;
        Name = Trainer;
        Team = 0;
        Spectator = 1;
        rank = 0;
    }

    hostip = 127.0.0.1;
    hostport = 0;
    numplayers = 1;
    numusers = 5;
    startpostype = 2;
    mapname = map;
    gametype = BAR;
    ishost = 1;
    GameStartDelay = 5;
    nohelperais = 0;
    myplayername = Trainer;
    NoLuaUI = 1;
    NoLuaIntro = 1;
}
"""
        )

    def _build_human_script(self) -> str:
        player_name = self.cfg.human_player_name

        return (
            "[Game]\n"
            "{\n"
            f"{self._common_sections()}\n"
            f"""\
    [player0]
    {{
        IsFromDemo = 0;
        Name = "{player_name}";
        Team = 1;
        Spectator = 0;
        rank = 0;
    }}

"""
            f"{self._modoptions(training=False)}\n"
            f"""\
    hostip = 127.0.0.1;
    hostport = 0;
    numplayers = 1;
    numusers = 2;
    startpostype = 2;
    mapname = map;
    gametype = BAR;
    ishost = 1;
    GameStartDelay = 5;
    nohelperais = 0;
    myplayername = "{player_name}";
    NoLuaUI = 0;
    NoLuaIntro = 0;
}}
"""
        )

    @staticmethod
    def _format_unit_spawn(
        composition: tuple[
            tuple[str, int],
            ...
        ],
    ) -> str:
        """
        Convert the composition to the RLStart spawn format.

        Example:
            (("armpw", 4), ("armrock", 2))

        Result:
            armpw:4|armrock:2
        """
        return "|".join(
            f"{unit_name}:{count}"
            for unit_name, count
            in composition
        )


    @staticmethod
    def _format_allowed_units(
        composition: tuple[
            tuple[str, int],
            ...
        ],
    ) -> str:
        """
        Convert the composition to the RLStart allowlist format.

        Example:
            (("armpw", 4), ("armrock", 2))

        Result:
            armpw|armrock
        """
        return "|".join(
            unit_name
            for unit_name, _
            in composition
        )

```

