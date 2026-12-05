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
        self.base_environment_id: int = 0
        self.logger = logging.getLogger(__name__)
        self.logger.info("Created Environmentpool")

    def initialize_environements(self):
        logging.info("Initializing Environments")
        self.environments = []

        number_of_environments = int(self.data["training"]["number_of_environments"])

        if number_of_environments < 1:
            raise ValueError("training.number_of_environments must be at least 1.")

        # training.environment_id is the id of the FIRST environment. Environment i
        # uses base + i. The id selects the engine write directory
        # (~/bar-data/instances/engine-XXX), the environment logger and the log file,
        # so two environments must never share one.
        self.base_environment_id = int(self.data["training"]["environment_id"])

        for i in range(number_of_environments):
            self.environments.append(self._create_environment(i))

    def _create_environment(self, index: int) -> BAR_Environment:
        return BAR_Environment.from_config(
            self.path,
            environment_id=self.base_environment_id + index,
        )

    def restart_environment(self, index: int) -> BAR_Environment:
        """
        Replace the environment at ``index`` with a fresh one (same id).

        The old environment is closed first, which kills its engine process.
        The new environment starts its engine lazily on the next reset().
        """
        old_environment = self.environments[index]

        try:
            old_environment.close()
            self.logger.debug("closed environment %d for restart", index)
        except Exception as close_err:
            self.logger.warning("env.close() before restart failed, error: %s", close_err)

        new_environment = self._create_environment(index)
        self.environments[index] = new_environment
        self.logger.info("Restarted environment %d", index)
        return new_environment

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
