from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch


class RolloutBuffer:
    """
    Feed-forward rollout buffer for MAPPO.

    State arrays use T + 1 entries:

        share_obs[t]
        obs[t]
        value_preds[t]
        returns[t]
        masks[t]
        active_masks[t]
        available_actions[t]

    Transition arrays use T entries:

        actions[t]
        action_log_probs[t]
        rewards[t]

    Mask semantics
    --------------
    active_masks[t]:
        1 if the agent was alive and active when action[t] was selected.

    masks[t + 1]:
        1 if the trajectory of that individual agent continues into
        state t + 1.

        It must be zero when:
        - the entire episode terminated, or
        - the individual agent died during transition t -> t + 1.

    This separation ensures that the last transition of a dying agent is
    trained, but GAE does not propagate through states after the agent died.
    """

    def __init__(
        self,
        num_agents: int,
        obs_shape: Sequence[int],
        action_shape: Sequence[int],
        buffer_size: int,
        device: torch.device = torch.device("cpu"),
        action_dim: int | None = None,
        share_obs_shape: Sequence[int] | None = None,
    ) -> None:
        self.num_agents = (
            self._positive_integer(
                num_agents,
                name="num_agents",
            )
        )

        self.buffer_size = (
            self._positive_integer(
                buffer_size,
                name="buffer_size",
            )
        )

        self.obs_shape = self._normalize_shape(
            obs_shape,
            name="obs_shape",
        )

        self.share_obs_shape = (
            self._normalize_shape(
                share_obs_shape,
                name="share_obs_shape",
            )
            if share_obs_shape is not None
            else self.obs_shape
        )

        self.action_shape = (
            self._normalize_shape(
                action_shape,
                name="action_shape",
            )
        )

        self.device = torch.device(
            device
        )

        if action_dim is None:
            action_dim = (
                self.action_shape[0]
            )

        self.action_dim = (
            self._positive_integer(
                action_dim,
                name="action_dim",
            )
        )

        # -------------------------------------------------------
        # State storage: T + 1
        # -------------------------------------------------------

        self.share_obs = np.zeros(
            (
                self.buffer_size + 1,
                self.num_agents,
                *self.share_obs_shape,
            ),
            dtype=np.float32,
        )

        self.obs = np.zeros(
            (
                self.buffer_size + 1,
                self.num_agents,
                *self.obs_shape,
            ),
            dtype=np.float32,
        )

        self.value_preds = np.zeros(
            (
                self.buffer_size + 1,
                self.num_agents,
                1,
            ),
            dtype=np.float32,
        )

        self.returns = np.zeros(
            (
                self.buffer_size + 1,
                self.num_agents,
                1,
            ),
            dtype=np.float32,
        )

        self.masks = np.ones(
            (
                self.buffer_size + 1,
                self.num_agents,
                1,
            ),
            dtype=np.float32,
        )

        self.active_masks = np.zeros(
            (
                self.buffer_size + 1,
                self.num_agents,
                1,
            ),
            dtype=np.float32,
        )

        self.available_actions = np.ones(
            (
                self.buffer_size + 1,
                self.num_agents,
                self.action_dim,
            ),
            dtype=np.float32,
        )

        # RNN state shapes are discovered during the first insert.
        self.rnn_states: (
            np.ndarray | None
        ) = None

        self.rnn_states_critic: (
            np.ndarray | None
        ) = None

        # -------------------------------------------------------
        # Transition storage: T
        # -------------------------------------------------------

        self.actions = np.zeros(
            (
                self.buffer_size,
                self.num_agents,
                *self.action_shape,
            ),
            dtype=np.int64,
        )

        self.action_log_probs = np.zeros(
            (
                self.buffer_size,
                self.num_agents,
                1,
            ),
            dtype=np.float32,
        )

        self.rewards = np.zeros(
            (
                self.buffer_size,
                self.num_agents,
                1,
            ),
            dtype=np.float32,
        )

        self.candidate_target_features: (
            np.ndarray | None
        ) = None

        self.candidate_target_mask: (
            np.ndarray | None
        ) = None

        self.step = 0

    # -----------------------------------------------------------
    # Validation
    # -----------------------------------------------------------

    @staticmethod
    def _positive_integer(
        value: Any,
        *,
        name: str,
    ) -> int:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(
                f"{name} must be a positive "
                f"integer, got {value!r}."
            )

        return int(value)

    @staticmethod
    def _normalize_shape(
        shape: Sequence[int],
        *,
        name: str,
    ) -> tuple[int, ...]:
        if not isinstance(
            shape,
            Sequence,
        ):
            raise TypeError(
                f"{name} must be a sequence."
            )

        normalized = tuple(
            int(dimension)
            for dimension in shape
        )

        if not normalized:
            raise ValueError(
                f"{name} must not be empty."
            )

        if any(
            dimension <= 0
            for dimension in normalized
        ):
            raise ValueError(
                f"{name} contains invalid "
                f"dimensions: {normalized}."
            )

        return normalized

    @staticmethod
    def _array(
        value: Any,
        *,
        dtype: np.dtype,
        expected_shape: tuple[int, ...],
        name: str,
    ) -> np.ndarray:
        array = np.asarray(
            value,
            dtype=dtype,
        )

        if array.shape != expected_shape:
            raise ValueError(
                f"{name} has an invalid shape: "
                f"expected={expected_shape}, "
                f"actual={array.shape}."
            )

        if (
            np.issubdtype(
                array.dtype,
                np.floating,
            )
            and not np.isfinite(
                array
            ).all()
        ):
            bad_indices = np.argwhere(
                ~np.isfinite(array)
            )

            raise FloatingPointError(
                f"{name} contains non-finite "
                f"values at "
                f"{bad_indices.tolist()}."
            )

        return array

    @staticmethod
    def _validate_binary_mask(
        mask: np.ndarray,
        *,
        name: str,
    ) -> None:
        if np.any(
            (mask != 0.0)
            & (mask != 1.0)
        ):
            raise ValueError(
                f"{name} must contain only "
                "0.0 and 1.0."
            )

    # -----------------------------------------------------------
    # Dynamic storage
    # -----------------------------------------------------------

    def _store_rnn_states(
        self,
        rnn_states: Any,
        rnn_states_critic: Any,
    ) -> None:
        actor_states = np.asarray(
            rnn_states,
            dtype=np.float32,
        )

        critic_states = np.asarray(
            rnn_states_critic,
            dtype=np.float32,
        )

        if (
            actor_states.ndim < 2
            or actor_states.shape[0]
            != self.num_agents
        ):
            raise ValueError(
                "rnn_states must start with "
                "the num_agents dimension: "
                f"expected first dimension "
                f"{self.num_agents}, got "
                f"{actor_states.shape}."
            )

        if (
            critic_states.ndim < 2
            or critic_states.shape[0]
            != self.num_agents
        ):
            raise ValueError(
                "rnn_states_critic must start "
                "with the num_agents dimension: "
                f"expected first dimension "
                f"{self.num_agents}, got "
                f"{critic_states.shape}."
            )

        if not np.isfinite(
            actor_states
        ).all():
            raise FloatingPointError(
                "rnn_states contains non-finite "
                "values."
            )

        if not np.isfinite(
            critic_states
        ).all():
            raise FloatingPointError(
                "rnn_states_critic contains "
                "non-finite values."
            )

        if self.rnn_states is None:
            self.rnn_states = np.zeros(
                (
                    self.buffer_size + 1,
                    *actor_states.shape,
                ),
                dtype=np.float32,
            )

        elif (
            self.rnn_states.shape[1:]
            != actor_states.shape
        ):
            raise ValueError(
                "rnn_states shape changed "
                "during rollout: "
                f"expected="
                f"{self.rnn_states.shape[1:]}, "
                f"actual={actor_states.shape}."
            )

        if (
            self.rnn_states_critic
            is None
        ):
            self.rnn_states_critic = (
                np.zeros(
                    (
                        self.buffer_size + 1,
                        *critic_states.shape,
                    ),
                    dtype=np.float32,
                )
            )

        elif (
            self.rnn_states_critic
            .shape[1:]
            != critic_states.shape
        ):
            raise ValueError(
                "rnn_states_critic shape changed "
                "during rollout: "
                f"expected="
                f"{self.rnn_states_critic.shape[1:]}, "
                f"actual={critic_states.shape}."
            )

        self.rnn_states[
            self.step
        ] = actor_states

        self.rnn_states_critic[
            self.step
        ] = critic_states

    def _store_target_data(
        self,
        candidate_target_features: Any,
        candidate_target_mask: Any,
    ) -> None:
        features = np.asarray(
            candidate_target_features,
            dtype=np.float32,
        )

        target_mask = np.asarray(
            candidate_target_mask,
            dtype=np.bool_,
        )

        if features.ndim != 3:
            raise ValueError(
                "candidate_target_features must "
                "have shape [num_agents, "
                "num_candidates, feature_dim], "
                f"got {features.shape}."
            )

        if features.shape[0] != (
            self.num_agents
        ):
            raise ValueError(
                "candidate_target_features has "
                "the wrong agent count: "
                f"expected={self.num_agents}, "
                f"actual={features.shape[0]}."
            )

        if target_mask.ndim != 2:
            raise ValueError(
                "candidate_target_mask must have "
                "shape [num_agents, "
                "num_candidates], "
                f"got {target_mask.shape}."
            )

        if target_mask.shape[0] != (
            self.num_agents
        ):
            raise ValueError(
                "candidate_target_mask has "
                "the wrong agent count: "
                f"expected={self.num_agents}, "
                f"actual={target_mask.shape[0]}."
            )

        if (
            features.shape[1]
            != target_mask.shape[1]
        ):
            raise ValueError(
                "Target candidate count differs "
                "between features and mask: "
                f"features={features.shape[1]}, "
                f"mask={target_mask.shape[1]}."
            )

        if not np.isfinite(
            features
        ).all():
            raise FloatingPointError(
                "candidate_target_features "
                "contains non-finite values."
            )

        if (
            self.candidate_target_features
            is None
        ):
            self.candidate_target_features = (
                np.zeros(
                    (
                        self.buffer_size,
                        *features.shape,
                    ),
                    dtype=np.float32,
                )
            )

        elif (
            self.candidate_target_features
            .shape[1:]
            != features.shape
        ):
            raise ValueError(
                "candidate_target_features shape "
                "changed during rollout: "
                f"expected="
                f"{self.candidate_target_features.shape[1:]}, "
                f"actual={features.shape}."
            )

        if (
            self.candidate_target_mask
            is None
        ):
            self.candidate_target_mask = (
                np.zeros(
                    (
                        self.buffer_size,
                        *target_mask.shape,
                    ),
                    dtype=np.bool_,
                )
            )

        elif (
            self.candidate_target_mask
            .shape[1:]
            != target_mask.shape
        ):
            raise ValueError(
                "candidate_target_mask shape "
                "changed during rollout: "
                f"expected="
                f"{self.candidate_target_mask.shape[1:]}, "
                f"actual={target_mask.shape}."
            )

        self.candidate_target_features[
            self.step
        ] = features

        self.candidate_target_mask[
            self.step
        ] = target_mask

    # -----------------------------------------------------------
    # Insert
    # -----------------------------------------------------------

    def insert(
        self,
        share_obs: Any,
        obs: Any,
        rnn_states: Any,
        rnn_states_critic: Any,
        actions: Any,
        action_log_probs: Any,
        value_preds: Any,
        rewards: Any,
        masks: Any,
        active_masks: Any,
        available_actions: Any | None = None,
        candidate_target_features: (
            Any | None
        ) = None,
        candidate_target_mask: (
            Any | None
        ) = None,
    ) -> None:
        if self.step >= self.buffer_size:
            raise RuntimeError(
                "RolloutBuffer is full. "
                "Call reset() before inserting "
                "additional transitions."
            )

        share_obs_array = np.asarray(
            share_obs,
            dtype=np.float32,
        )

        # Support either one shared observation or
        # one shared observation per agent.
        if share_obs_array.shape == self.share_obs_shape:
            share_obs_array = np.broadcast_to(
                share_obs_array,
                (
                    self.num_agents,
                    *self.share_obs_shape,
                ),
            ).copy()

        share_obs_array = self._array(
            share_obs_array,
            dtype=np.float32,
            expected_shape=(
                self.num_agents,
                *self.share_obs_shape,
            ),
            name="share_obs",
        )

        obs_array = self._array(
            obs,
            dtype=np.float32,
            expected_shape=(
                self.num_agents,
                *self.obs_shape,
            ),
            name="obs",
        )

        actions_array = self._array(
            actions,
            dtype=np.int64,
            expected_shape=(
                self.num_agents,
                *self.action_shape,
            ),
            name="actions",
        )

        action_log_probs_array = (
            self._array(
                action_log_probs,
                dtype=np.float32,
                expected_shape=(
                    self.num_agents,
                    1,
                ),
                name="action_log_probs",
            )
        )

        value_preds_array = self._array(
            value_preds,
            dtype=np.float32,
            expected_shape=(
                self.num_agents,
                1,
            ),
            name="value_preds",
        )

        rewards_array = self._array(
            rewards,
            dtype=np.float32,
            expected_shape=(
                self.num_agents,
                1,
            ),
            name="rewards",
        )

        continuation_masks = self._array(
            masks,
            dtype=np.float32,
            expected_shape=(
                self.num_agents,
                1,
            ),
            name="masks",
        )

        current_active_masks = (
            self._array(
                active_masks,
                dtype=np.float32,
                expected_shape=(
                    self.num_agents,
                    1,
                ),
                name="active_masks",
            )
        )

        self._validate_binary_mask(
            continuation_masks,
            name="masks",
        )

        self._validate_binary_mask(
            current_active_masks,
            name="active_masks",
        )

        self.share_obs[
            self.step
        ] = share_obs_array

        self.obs[
            self.step
        ] = obs_array

        self.actions[
            self.step
        ] = actions_array

        self.action_log_probs[
            self.step
        ] = action_log_probs_array

        self.value_preds[
            self.step
        ] = value_preds_array

        self.rewards[
            self.step
        ] = rewards_array

        # Transition t ends in state t + 1.
        self.masks[
            self.step + 1
        ] = continuation_masks

        # action[t] was selected in state t.
        self.active_masks[
            self.step
        ] = current_active_masks

        self._store_rnn_states(
            rnn_states,
            rnn_states_critic,
        )

        if available_actions is not None:
            available_actions_array = (
                self._array(
                    available_actions,
                    dtype=np.float32,
                    expected_shape=(
                        self.num_agents,
                        self.action_dim,
                    ),
                    name="available_actions",
                )
            )

            self.available_actions[
                self.step
            ] = (
                available_actions_array
            )

        if (
            candidate_target_features
            is None
        ) != (
            candidate_target_mask is None
        ):
            raise ValueError(
                "candidate_target_features and "
                "candidate_target_mask must either "
                "both be provided or both be None."
            )

        if (
            candidate_target_features
            is not None
        ):
            self._store_target_data(
                candidate_target_features,
                candidate_target_mask,
            )

        self.step += 1

    # -----------------------------------------------------------
    # Returns
    # -----------------------------------------------------------

    def compute_returns(
        self,
        next_value: Any,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        valid_steps = self.step

        if valid_steps <= 0:
            raise RuntimeError(
                "Cannot compute returns for "
                "an empty RolloutBuffer."
            )

        if not 0.0 <= gamma <= 1.0:
            raise ValueError(
                "gamma must be in [0, 1], "
                f"got {gamma}."
            )

        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError(
                "gae_lambda must be in [0, 1], "
                f"got {gae_lambda}."
            )

        next_value_array = self._array(
            next_value,
            dtype=np.float32,
            expected_shape=(
                self.num_agents,
                1,
            ),
            name="next_value",
        )

        final_mask = self.masks[
            valid_steps
        ]

        # No bootstrap for terminated trajectories
        # or individually dead agents.
        masked_next_value = (
            next_value_array
            * final_mask
        )

        self.value_preds[
            valid_steps
        ] = masked_next_value

        self.returns[
            valid_steps
        ] = masked_next_value

        gae = np.zeros(
            (
                self.num_agents,
                1,
            ),
            dtype=np.float32,
        )

        for step in reversed(
            range(valid_steps)
        ):
            next_non_terminal = (
                self.masks[
                    step + 1
                ]
            )

            delta = (
                self.rewards[
                    step
                ]
                + gamma
                * self.value_preds[
                    step + 1
                ]
                * next_non_terminal
                - self.value_preds[
                    step
                ]
            )

            gae = (
                delta
                + gamma
                * gae_lambda
                * next_non_terminal
                * gae
            )

            self.returns[
                step
            ] = (
                gae
                + self.value_preds[
                    step
                ]
            )

        if not np.isfinite(
            self.returns[
                :valid_steps + 1
            ]
        ).all():
            raise FloatingPointError(
                "Computed returns contain "
                "NaN or infinity."
            )

    # -----------------------------------------------------------
    # Flattening
    # -----------------------------------------------------------

    def _flatten(
        self,
        array: np.ndarray,
    ) -> np.ndarray:
        return array[
            :self.step
        ].reshape(
            self.step
            * self.num_agents,
            *array.shape[2:],
        )

    # -----------------------------------------------------------
    # Feed-forward generator
    # -----------------------------------------------------------

    def flat_fields(
        self,
        advantages: Any,
    ) -> tuple[Any, ...]:
        """
        Return every PPO field of this buffer flattened to
        ``[step * num_agents, ...]``.

        The arrays are views into the buffer wherever NumPy allows it
        (nothing is copied), so callers must not modify them. The field
        order is the one ``feed_forward_generator`` yields.
        """
        if self.step <= 0:
            raise RuntimeError(
                "Cannot train from an empty "
                "RolloutBuffer."
            )

        advantages_array = np.asarray(
            advantages,
            dtype=np.float32,
        )

        expected_shape = (
            self.step,
            self.num_agents,
            1,
        )

        if (
            advantages_array.shape
            != expected_shape
        ):
            raise ValueError(
                "advantages has an invalid shape: "
                f"expected={expected_shape}, "
                f"actual="
                f"{advantages_array.shape}."
            )

        if self.rnn_states is None:
            raise RuntimeError(
                "No rnn_states were inserted."
            )

        if (
            self.rnn_states_critic
            is None
        ):
            raise RuntimeError(
                "No rnn_states_critic were "
                "inserted."
            )

        total_samples = (
            self.step
            * self.num_agents
        )

        fields = (
            self._flatten(
                self.share_obs
            ),
            self._flatten(
                self.obs
            ),
            self._flatten(
                self.rnn_states
            ),
            self._flatten(
                self.rnn_states_critic
            ),
            self._flatten(
                self.actions
            ),
            self._flatten(
                self.value_preds
            ),
            self._flatten(
                self.returns
            ),
            self._flatten(
                self.masks
            ),
            self._flatten(
                self.active_masks
            ),
            self._flatten(
                self.action_log_probs
            ),
            advantages_array.reshape(
                total_samples,
                1,
            ),
            self._flatten(
                self.available_actions
            ),
            (
                None
                if self.candidate_target_features
                is None
                else self._flatten(
                    self.candidate_target_features
                )
            ),
            (
                None
                if self.candidate_target_mask
                is None
                else self._flatten(
                    self.candidate_target_mask
                )
            ),
        )

        return fields

    def feed_forward_generator(
        self,
        advantages: Any,
        num_mini_batch: int,
    ) -> Iterator[tuple[Any, ...]]:
        if self.step <= 0:
            raise RuntimeError(
                "Cannot train from an empty "
                "RolloutBuffer."
            )

        num_mini_batch = (
            self._positive_integer(
                num_mini_batch,
                name="num_mini_batch",
            )
        )

        total_samples = (
            self.step
            * self.num_agents
        )

        if (
            num_mini_batch
            > total_samples
        ):
            raise ValueError(
                "num_mini_batch cannot exceed "
                "the sample count: "
                f"num_mini_batch="
                f"{num_mini_batch}, "
                f"total_samples="
                f"{total_samples}."
            )

        fields = self.flat_fields(
            advantages
        )

        permutation = (
            np.random.permutation(
                total_samples
            )
        )

        for batch_indices in (
            np.array_split(
                permutation,
                num_mini_batch,
            )
        ):
            if batch_indices.size == 0:
                continue

            yield tuple(
                None
                if field is None
                else field[
                    batch_indices
                ]
                for field in fields
            )

    def recurrent_generator(
        self,
        advantages: Any,
        num_mini_batch: int,
        data_chunk_length: int,
    ) -> Iterator[tuple[Any, ...]]:
        raise NotImplementedError(
            "Recurrent MAPPO batching is not "
            "implemented. Set "
            "use_recurrent_policy=False."
        )

    def naive_recurrent_generator(
        self,
        advantages: Any,
        num_mini_batch: int,
    ) -> Iterator[tuple[Any, ...]]:
        raise NotImplementedError(
            "Naive recurrent MAPPO batching is "
            "not implemented. Set "
            "use_naive_recurrent_policy=False."
        )

    # -----------------------------------------------------------
    # Reset
    # -----------------------------------------------------------

    def reset(
        self,
    ) -> None:
        self.step = 0

        self.share_obs.fill(
            0.0
        )

        self.obs.fill(
            0.0
        )

        self.actions.fill(
            0
        )

        self.value_preds.fill(
            0.0
        )

        self.returns.fill(
            0.0
        )

        self.rewards.fill(
            0.0
        )

        self.masks.fill(
            1.0
        )

        self.active_masks.fill(
            0.0
        )

        self.action_log_probs.fill(
            0.0
        )

        self.available_actions.fill(
            1.0
        )

        if self.rnn_states is not None:
            self.rnn_states.fill(
                0.0
            )

        if (
            self.rnn_states_critic
            is not None
        ):
            self.rnn_states_critic.fill(
                0.0
            )

        if (
            self.candidate_target_features
            is not None
        ):
            self.candidate_target_features.fill(
                0.0
            )

        if (
            self.candidate_target_mask
            is not None
        ):
            self.candidate_target_mask.fill(
                False
            )
