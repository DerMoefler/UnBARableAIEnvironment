import gc
import logging
import time

import numpy as np
import torch
import torch.nn as nn
from .utils import ValueNorm, check, get_grad_norm, huber_loss, mse_loss

logger = logging.getLogger(__name__)


class _PPODataset:
    """
    All PPO samples of one update, assembled once and shared by every epoch.

    The fields are either NumPy arrays in host memory or torch tensors that
    already live on the training device (``on_device``). In both cases a
    minibatch is a single gather of the selected rows; nothing is copied
    again between epochs.
    """

    def __init__(self, fields, num_samples, device, on_device):
        self.fields = fields
        self.num_samples = int(num_samples)
        self.device = device
        self.on_device = bool(on_device)

    def to_host(self):
        """Move an on-device dataset to host memory (frees the GPU copy)."""
        if not self.on_device:
            return

        self.fields = tuple(
            None if field is None else field.cpu().numpy()
            for field in self.fields
        )
        self.on_device = False

    def minibatches(self, num_mini_batch):
        if num_mini_batch > self.num_samples:
            raise ValueError(
                "num_mini_batch cannot exceed the total "
                "number of combined PPO samples: "
                f"num_mini_batch={num_mini_batch}, "
                f"total_samples={self.num_samples}."
            )

        permutation = np.random.permutation(self.num_samples)

        for batch_indices in np.array_split(permutation, num_mini_batch):
            if batch_indices.size == 0:
                continue

            # The row order inside a minibatch does not matter (all losses
            # are means over the batch), but sorted indices make the gather
            # read memory sequentially, which is noticeably faster.
            batch_indices = np.sort(batch_indices)

            if self.on_device:
                index_tensor = torch.from_numpy(batch_indices).to(self.device)
                yield tuple(
                    None if field is None else field.index_select(0, index_tensor)
                    for field in self.fields
                )
            else:
                yield tuple(
                    None if field is None else field[batch_indices]
                    for field in self.fields
                )


class R_MAPPO:
    """Trainer class for MAPPO to update policies."""

    def __init__(self, args, policy, device=torch.device("cpu")):
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm
        self.huber_delta = args.huber_delta

        # Optional PPO data placement settings (defaults need no TrainerArgs change).
        #   ppo_data_on_device: keep the whole update dataset on the GPU
        #   ppo_data_gpu_reserve_gb: GPU memory that must stay free for activations
        self.ppo_data_on_device = bool(getattr(args, "ppo_data_on_device", True))
        self.ppo_data_gpu_reserve_gb = float(
            getattr(args, "ppo_data_gpu_reserve_gb", 3.0)
        )
        # Upper bound for the number of samples in one PPO minibatch
        # (0 = off). The number of minibatches is raised when an update is
        # larger than num_mini_batch * max_minibatch_samples.
        self.max_minibatch_samples = int(
            getattr(args, "max_minibatch_samples", 0) or 0
        )
        self.last_train_timing = {}

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks

        assert not (self._use_popart and self._use_valuenorm), (
            "self._use_popart and self._use_valuenorm cannot both be set True"
        )

        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(
            -self.clip_param, self.clip_param
        )
        if self._use_popart or self._use_valuenorm:
            self.value_normalizer.update(return_batch)
            error_clipped = self.value_normalizer.normalize(return_batch) - value_pred_clipped
            error_original = self.value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            active_agent_count = active_masks_batch.sum()

            value_loss = (
                value_loss * active_masks_batch
            ).sum() / active_agent_count.clamp_min(1.0)

        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(self, sample, update_actor=True):
        if len(sample) == 14:
            (
                share_obs_batch,
                obs_batch,
                rnn_states_batch,
                rnn_states_critic_batch,
                actions_batch,
                value_preds_batch,
                return_batch,
                masks_batch,
                active_masks_batch,
                old_action_log_probs_batch,
                adv_targ,
                available_actions_batch,
                candidate_target_features_batch,
                candidate_target_mask_batch,
            ) = sample

        elif len(sample) == 13:
            (
                share_obs_batch,
                obs_batch,
                rnn_states_batch,
                rnn_states_critic_batch,
                actions_batch,
                value_preds_batch,
                return_batch,
                masks_batch,
                active_masks_batch,
                old_action_log_probs_batch,
                adv_targ,
                available_actions_batch,
                candidate_target_features_batch,
            ) = sample
            candidate_target_mask_batch = None

        elif len(sample) == 12:
            (
                share_obs_batch,
                obs_batch,
                rnn_states_batch,
                rnn_states_critic_batch,
                actions_batch,
                value_preds_batch,
                return_batch,
                masks_batch,
                active_masks_batch,
                old_action_log_probs_batch,
                adv_targ,
                available_actions_batch,
            ) = sample
            candidate_target_features_batch = None
            candidate_target_mask_batch = None

        else:
            raise ValueError(
                f"Unexpected PPO sample length: {len(sample)}"
            )

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)

        (
            values,
            action_log_probs,
            joint_entropy,
            action_entropy,
            target_entropy,
        ) = self.policy.evaluate_actions(
            share_obs_batch,
            obs_batch,
            rnn_states_batch,
            rnn_states_critic_batch,
            actions_batch,
            masks_batch,
            available_actions_batch,
            active_masks_batch,
            candidate_target_features_batch=(
                candidate_target_features_batch
            ),
            candidate_target_mask_batch=(
                candidate_target_mask_batch
            ),
        )

        # Aktionsdaten als Tensor auf das richtige Device bringen.
        actions_tensor = check(
            actions_batch
        ).to(
            device=self.device,
            dtype=torch.long,
        )

        # Actions haben die Form [Batch, 2]:
        # Spalte 0 = Action-Typ
        # Spalte 1 = Target-Index
        if actions_tensor.ndim == 1:
            action_types = actions_tensor
        else:
            action_types = actions_tensor[..., 0]

        attack_actions = (
            action_types
            == self.policy.attack_action_index
        ).to(
            dtype=torch.float32
        )

        # Initialisierung stellt sicher, dass alle Werte auf
        # jedem Ausführungspfad definiert sind.
        zero = joint_entropy.new_tensor(0.0)

        mean_action_entropy = zero
        mean_target_entropy = zero
        mean_target_entropy_on_attack = zero
        attack_fraction = zero

        if self._use_policy_active_masks:
            active_masks_flat = (
                active_masks_batch
                .reshape(-1)
            )

            joint_entropy_flat = (
                joint_entropy
                .reshape(-1)
            )

            action_entropy_flat = (
                action_entropy
                .reshape(-1)
            )

            target_entropy_flat = (
                target_entropy
                .reshape(-1)
            )

            attack_actions_flat = (
                attack_actions
                .reshape(-1)
            )

            active_agent_count = (
                active_masks_flat.sum()
            )

            safe_active_agent_count = (
                active_agent_count.clamp_min(1.0)
            )

            dist_entropy = (
                joint_entropy_flat
                * active_masks_flat
            ).sum() / safe_active_agent_count

            mean_action_entropy = (
                action_entropy_flat
                * active_masks_flat
            ).sum() / safe_active_agent_count

            mean_target_entropy = (
                target_entropy_flat
                * active_masks_flat
            ).sum() / safe_active_agent_count

            active_attacks = (
                attack_actions_flat
                * active_masks_flat
            )

            active_attack_count = (
                active_attacks.sum()
            )

            attack_fraction = (
                active_attack_count
                / safe_active_agent_count
            )

            # clamp_min verhindert Division durch 0.
            # Bei 0 Angriffen ist die Summe im Zähler ebenfalls 0.
            mean_target_entropy_on_attack = (
                target_entropy_flat
                * active_attacks
            ).sum() / active_attack_count.clamp_min(1.0)

        else:
            joint_entropy_flat = (
                joint_entropy.reshape(-1)
            )

            action_entropy_flat = (
                action_entropy.reshape(-1)
            )

            target_entropy_flat = (
                target_entropy.reshape(-1)
            )

            attack_actions_flat = (
                attack_actions.reshape(-1)
            )

            dist_entropy = (
                joint_entropy_flat.mean()
            )

            mean_action_entropy = (
                action_entropy_flat.mean()
            )

            mean_target_entropy = (
                target_entropy_flat.mean()
            )

            attack_count = (
                attack_actions_flat.sum()
            )

            attack_fraction = (
                attack_actions_flat.mean()
            )

            mean_target_entropy_on_attack = (
                target_entropy_flat
                * attack_actions_flat
            ).sum() / attack_count.clamp_min(1.0)

        if self._use_policy_active_masks:
            active_agent_count = (
                active_masks_batch.sum()
                .clamp_min(1.0)
            )

            dist_entropy = (
                joint_entropy
                * active_masks_batch
            ).sum() / active_agent_count

            mean_action_entropy = (
                action_entropy
                * active_masks_batch
            ).sum() / active_agent_count

            mean_target_entropy = (
                target_entropy
                * active_masks_batch
            ).sum() / active_agent_count

            attack_actions = (
                actions_batch[..., 0]
                == self.policy.attack_action_index
            )

            attack_actions = check(
                attack_actions
            ).to(
                device=self.device,
                dtype=torch.float32,
            )

            active_attacks = (
                attack_actions
                * active_masks_batch.squeeze(-1)
            )

            attack_fraction = (
                active_attacks.sum()
                / active_agent_count
            )
        else:
            dist_entropy = joint_entropy.mean()
            mean_action_entropy = action_entropy.mean()
            mean_target_entropy = target_entropy.mean()

            attack_actions = (
                check(actions_batch)[..., 0]
                == self.policy.attack_action_index
            ).to(
                device=self.device,
                dtype=torch.float32,
            )

            attack_fraction = attack_actions.mean()

        value_active_masks_batch = active_masks_batch
        if return_batch.ndim == values.ndim + 1:
            agent_masks = active_masks_batch
            active_agent_count = agent_masks.sum(dim=-2)
            value_preds_batch = value_preds_batch.mean(dim=-2)
            return_batch = (return_batch * agent_masks).sum(dim=-2) / (
                active_agent_count.clamp_min(1.0)
            )
            value_active_masks_batch = (active_agent_count > 0).to(
                dtype=values.dtype
            )

        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(
            imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param
        ) * adv_targ

        if self._use_policy_active_masks:
            active_agent_count = active_masks_batch.sum()

            policy_action_loss = (
                -torch.sum(
                    torch.min(surr1, surr2),
                    dim=-1,
                    keepdim=True,
                )
                * active_masks_batch
            ).sum() / active_agent_count.clamp_min(1.0)

        else:
            policy_action_loss = -torch.sum(
                torch.min(surr1, surr2),
                dim=-1,
                keepdim=True,
            ).mean()

        policy_loss = policy_action_loss

        self.policy.actor_optimizer.zero_grad()

        has_active_agents = bool(
            torch.any(active_masks_batch > 0).item()
        )

        if update_actor and has_active_agents:
            (
                policy_loss
                - dist_entropy * self.entropy_coef
            ).backward()

        actor_parameters = (
            list(self.policy.actor.parameters())
            + list(self.policy.target_scorer.parameters())
        )

        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(
                actor_parameters,
                self.max_grad_norm,
            )
        else:
            actor_grad_norm = get_grad_norm(
                actor_parameters
            )

        if update_actor and has_active_agents:
            self.policy.actor_optimizer.step()

        value_loss = self.cal_value_loss(
            values, value_preds_batch, return_batch, value_active_masks_batch
        )
        self.policy.critic_optimizer.zero_grad()
        (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.policy.critic.parameters(), self.max_grad_norm
            )
        else:
            critic_grad_norm = get_grad_norm(self.policy.critic.parameters())

        self.policy.critic_optimizer.step()

        return (
            value_loss,
            critic_grad_norm,
            policy_loss,
            dist_entropy,
            mean_action_entropy,
            mean_target_entropy,
            mean_target_entropy_on_attack,
            attack_fraction,
            actor_grad_norm,
            imp_weights,
        )

    def train_multiple(
        self,
        buffers,
        update_actor=True,
    ):
        """
        Train one shared policy with rollout data from multiple teams.

        Returns and GAE are expected to have been computed separately for
        every buffer before this method is called.

        Advantages are normalized jointly across all active agent samples.
        PPO samples from every team are then combined and globally shuffled.
        """
        buffers = list(buffers)

        if not buffers:
            raise ValueError(
                "train_multiple requires at least one "
                "replay buffer."
            )

        for buffer_index, buffer in enumerate(
            buffers
        ):
            if buffer.step <= 0:
                raise RuntimeError(
                    "Cannot train MAPPO with an empty "
                    "replay buffer: "
                    f"buffer_index={buffer_index}."
                )

        log_callback = getattr(
            self,
            "log_callback",
            None,
        )

        log_level = getattr(
            self,
            "log_level",
            1,
        )

        # ---------------------------------------------------------
        # Calculate advantages separately per trajectory
        # ---------------------------------------------------------

        raw_advantages = [
            self._calculate_buffer_advantages(
                buffer
            )
            for buffer in buffers
        ]

        # ---------------------------------------------------------
        # Calculate one shared normalization over active samples
        # ---------------------------------------------------------

        active_advantage_values = []

        for buffer, advantages in zip(
            buffers,
            raw_advantages,
        ):
            valid_steps = buffer.step

            active_masks = np.asarray(
                buffer.active_masks[
                    :valid_steps
                ],
                dtype=np.float32,
            )

            if active_masks.shape != (
                advantages.shape
            ):
                raise ValueError(
                    "Active-mask shape does not match "
                    "advantage shape: "
                    f"active_masks={active_masks.shape}, "
                    f"advantages={advantages.shape}."
                )

            active_values = advantages[
                active_masks > 0.0
            ]

            if active_values.size > 0:
                active_advantage_values.append(
                    active_values
                )

        if not active_advantage_values:
            raise FloatingPointError(
                "No active agent samples are available "
                "for advantage normalization."
            )

        combined_active_advantages = (
            np.concatenate(
                active_advantage_values,
                axis=0,
            )
        )

        mean_advantages = float(
            np.mean(
                combined_active_advantages
            )
        )

        std_advantages = float(
            np.std(
                combined_active_advantages
            )
        )

        if not np.isfinite(
            mean_advantages
        ):
            raise FloatingPointError(
                "Combined advantage mean is not finite."
            )

        if not np.isfinite(
            std_advantages
        ):
            raise FloatingPointError(
                "Combined advantage standard deviation "
                "is not finite."
            )

        normalized_advantages = [
            (
                advantages
                - mean_advantages
            ) / (
                std_advantages
                + 1e-5
            )
            for advantages in raw_advantages
        ]

        # ---------------------------------------------------------
        # PPO optimization
        # ---------------------------------------------------------

        train_info = {
            "value_loss": 0.0,
            "policy_loss": 0.0,
            "dist_entropy": 0.0,
            "action_entropy": 0.0,
            "target_entropy": 0.0,
            "target_entropy_on_attack": 0.0,
            "attack_fraction": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
            "ratio": 0.0,
        }

        num_updates = 0

        # Running sums stay on the device: calling .item() ten times per
        # minibatch forces a GPU synchronisation each time.
        metric_sums = {}

        def accumulate(key, value):
            if not torch.is_tensor(value):
                value = torch.tensor(float(value), device=self.device)
            value = value.detach().to(dtype=torch.float32).reshape(())
            metric_sums[key] = metric_sums.get(key, 0.0) + value

        prepare_started = time.perf_counter()

        dataset = self._build_ppo_dataset(
            buffers,
            normalized_advantages,
        )

        self._synchronize_device()
        optimize_started = time.perf_counter()

        effective_mini_batch = self._effective_mini_batch(
            dataset.num_samples
        )
        oom_retries = 0
        max_oom_retries = 3

        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        while True:
            metric_sums.clear()
            num_updates = 0
            out_of_memory = False

            try:
                for _ in range(
                    self.ppo_epoch
                ):
                    for sample in dataset.minibatches(
                        effective_mini_batch
                    ):
                        (
                            value_loss,
                            critic_grad_norm,
                            policy_loss,
                            dist_entropy,
                            action_entropy,
                            target_entropy,
                            target_entropy_on_attack,
                            attack_fraction,
                            actor_grad_norm,
                            imp_weights,
                        ) = self.ppo_update(
                            sample,
                            update_actor,
                        )

                        accumulate("value_loss", value_loss)
                        accumulate("policy_loss", policy_loss)
                        accumulate("dist_entropy", dist_entropy)
                        accumulate("actor_grad_norm", actor_grad_norm)
                        accumulate("critic_grad_norm", critic_grad_norm)
                        accumulate("ratio", imp_weights.mean())
                        accumulate("action_entropy", action_entropy)
                        accumulate("target_entropy", target_entropy)
                        accumulate("target_entropy_on_attack", target_entropy_on_attack)
                        accumulate("attack_fraction", attack_fraction)

                        num_updates += 1

                break
            except Exception as error:
                if (
                    not self._is_cuda_oom(error)
                    or oom_retries >= max_oom_retries
                ):
                    raise

                out_of_memory = True

            # Leave the except block first so the traceback (which holds the
            # minibatch tensors) is released before memory is cleaned up.
            if out_of_memory:
                sample = None
                oom_retries += 1
                self._release_cuda_memory()

                if dataset.on_device:
                    dataset.to_host()
                    action = "moved the PPO dataset to host memory"
                else:
                    effective_mini_batch = min(
                        effective_mini_batch * 2,
                        dataset.num_samples,
                    )
                    action = (
                        "doubled the number of minibatches to "
                        f"{effective_mini_batch}"
                    )

                logger.warning(
                    "CUDA out of memory during the PPO update "
                    "(retry %d/%d): %s and repeating the update.",
                    oom_retries,
                    max_oom_retries,
                    action,
                )

        self._synchronize_device()
        finished = time.perf_counter()

        for key, total in metric_sums.items():
            train_info[key] = float(total.item() if torch.is_tensor(total) else total)

        self.last_train_timing = {
            "samples": dataset.num_samples,
            "dataset_gb": getattr(dataset, "nbytes", 0) / 1024**3,
            "on_device": dataset.on_device,
            "prepare_s": optimize_started - prepare_started,
            "optimize_s": finished - optimize_started,
            "minibatch_updates": num_updates,
            "mini_batches": effective_mini_batch,
            "oom_retries": oom_retries,
        }

        if torch.device(self.device).type == "cuda":
            self.last_train_timing["peak_allocated_gb"] = (
                torch.cuda.max_memory_allocated(self.device) / 1024**3
            )

        del dataset
        sample = None
        self._release_cuda_memory()

        if torch.device(self.device).type == "cuda":
            self.last_train_timing["reserved_gb"] = (
                torch.cuda.memory_reserved(self.device) / 1024**3
            )
            self.last_train_timing["allocated_gb"] = (
                torch.cuda.memory_allocated(self.device) / 1024**3
            )

        if num_updates <= 0:
            raise RuntimeError(
                "Combined PPO training produced no updates."
            )

        for key in train_info:
            train_info[key] /= num_updates

        if (
            log_callback is not None
            and log_level >= 2
        ):
            log_callback(
                2,
                "ppo_update_completed",
                **train_info,
            )

        return train_info

    def _effective_mini_batch(self, num_samples):
        mini_batch = int(self.num_mini_batch)

        if self.max_minibatch_samples > 0:
            mini_batch = max(
                mini_batch,
                -(-int(num_samples) // self.max_minibatch_samples),
            )

        return max(1, min(mini_batch, int(num_samples)))

    @staticmethod
    def _is_cuda_oom(error):
        oom_type = getattr(torch, "OutOfMemoryError", None)

        if oom_type is not None and isinstance(error, oom_type):
            return True

        return (
            isinstance(error, RuntimeError)
            and "out of memory" in str(error).lower()
        )

    def _release_cuda_memory(self):
        """Return cached, unused GPU blocks to the driver."""
        if torch.device(self.device).type != "cuda":
            return

        gc.collect()
        torch.cuda.empty_cache()

    def prep_training(self):
        self.policy.actor.train()
        self.policy.target_scorer.train()
        self.policy.critic.train()


    def prep_rollout(self):
        self.policy.actor.eval()
        self.policy.target_scorer.eval()
        self.policy.critic.eval()

    def _calculate_buffer_advantages(
        self,
        buffer,
    ) -> np.ndarray:
        """
        Calculate unnormalized advantages for one rollout buffer.
        """
        valid_steps = buffer.step

        if valid_steps <= 0:
            raise RuntimeError(
                "Cannot calculate advantages for an empty "
                "replay buffer."
            )

        if (
            self._use_popart
            or self._use_valuenorm
        ):
            advantages = (
                buffer.returns[:valid_steps]
                - self.value_normalizer.denormalize(
                    buffer.value_preds[:valid_steps]
                )
            )
        else:
            advantages = (
                buffer.returns[:valid_steps]
                - buffer.value_preds[:valid_steps]
            )

        return np.asarray(
            advantages,
            dtype=np.float32,
        )

    def _synchronize_device(self):
        device = torch.device(self.device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @staticmethod
    def _field_layout(samples):
        """
        Validate that all buffer samples have the same fields and return, per
        field, ``None`` (absent everywhere) or ``(tail_shape, numpy_dtype)``.
        """
        if not samples:
            raise ValueError(
                "Cannot concatenate an empty sample list."
            )

        sample_length = len(samples[0])

        if any(
            len(sample) != sample_length
            for sample in samples
        ):
            raise ValueError(
                "All PPO samples must contain the same "
                "number of fields."
            )

        layout = []

        for field_index in range(sample_length):
            field_values = [
                sample[field_index]
                for sample in samples
            ]

            none_count = sum(
                value is None
                for value in field_values
            )

            if none_count == len(field_values):
                layout.append(None)
                continue

            if none_count != 0:
                raise ValueError(
                    "Inconsistent optional PPO sample field: "
                    f"field_index={field_index}, "
                    "some buffers contain data and others "
                    "contain None."
                )

            arrays = [
                np.asarray(value)
                for value in field_values
            ]

            reference_shape = arrays[0].shape[1:]

            for array in arrays[1:]:
                if array.shape[1:] != reference_shape:
                    raise ValueError(
                        "Cannot combine PPO sample fields "
                        "with different non-batch dimensions: "
                        f"field_index={field_index}, "
                        f"expected={reference_shape}, "
                        f"actual={array.shape[1:]}."
                    )

            layout.append(
                (
                    reference_shape,
                    arrays[0].dtype,
                )
            )

        return layout

    @staticmethod
    def _concatenate_samples(
        samples: list[tuple],
    ) -> tuple:
        """
        Concatenate complete flattened PPO samples from multiple buffers
        into host arrays (one copy per field).
        """
        layout = R_MAPPO._field_layout(samples)

        combined_fields = []

        for field_index, field_layout in enumerate(layout):
            if field_layout is None:
                combined_fields.append(None)
                continue

            combined_fields.append(
                np.concatenate(
                    [
                        np.asarray(sample[field_index])
                        for sample in samples
                    ],
                    axis=0,
                )
            )

        return tuple(combined_fields)

    def _device_has_room_for(self, nbytes):
        """
        True if ``nbytes`` fit on the CUDA device while leaving
        ``ppo_data_gpu_reserve_gb`` free for activations and gradients.
        """
        device = torch.device(self.device)

        if device.type != "cuda" or not self.ppo_data_on_device:
            return False

        free_bytes, _ = torch.cuda.mem_get_info(device)

        # Blocks cached by PyTorch's allocator are reusable even though the
        # driver reports them as used.
        free_bytes += max(
            0,
            torch.cuda.memory_reserved(device)
            - torch.cuda.memory_allocated(device),
        )

        reserve_bytes = int(self.ppo_data_gpu_reserve_gb * 1024**3)

        return nbytes + reserve_bytes <= free_bytes

    def _upload_samples(self, samples, layout, total_samples):
        """
        Copy every buffer's flattened fields straight into preallocated device
        tensors (no intermediate host copy).
        """
        device = torch.device(self.device)
        fields = []

        try:
            for field_index, field_layout in enumerate(layout):
                if field_layout is None:
                    fields.append(None)
                    continue

                tail_shape, _ = field_layout
                first = torch.from_numpy(
                    np.ascontiguousarray(samples[0][field_index])
                )
                destination = torch.empty(
                    (total_samples, *tail_shape),
                    dtype=first.dtype,
                    device=device,
                )

                offset = 0

                for sample in samples:
                    source = torch.from_numpy(
                        np.ascontiguousarray(sample[field_index])
                    )
                    destination[offset:offset + source.shape[0]].copy_(source)
                    offset += source.shape[0]

                fields.append(destination)
        except BaseException:
            del fields
            torch.cuda.empty_cache()
            raise

        return tuple(fields)

    def _build_ppo_dataset(
        self,
        buffers,
        advantages_by_buffer,
    ):
        """
        Assemble the PPO samples of all buffers exactly once per update.

        When the CUDA device has room, the whole dataset is placed on the
        device and minibatches are gathered there. Otherwise (CPU, MPS, not
        enough free GPU memory, or an out-of-memory error while uploading) the
        dataset stays in host memory as one contiguous copy.
        """
        samples = [
            buffer.flat_fields(advantages)
            for buffer, advantages in zip(
                buffers,
                advantages_by_buffer,
            )
        ]

        layout = self._field_layout(samples)

        if layout[0] is None:
            raise RuntimeError(
                "Combined PPO sample has no observations."
            )

        total_samples = sum(
            int(np.asarray(sample[0]).shape[0])
            for sample in samples
        )

        if total_samples <= 0:
            raise RuntimeError(
                "Combined PPO sample is empty."
            )

        nbytes = sum(
            int(np.asarray(sample[index]).nbytes)
            for sample in samples
            for index, field_layout in enumerate(layout)
            if field_layout is not None
        )

        if self._device_has_room_for(nbytes):
            try:
                fields = self._upload_samples(
                    samples,
                    layout,
                    total_samples,
                )
                dataset = _PPODataset(
                    fields,
                    total_samples,
                    torch.device(self.device),
                    on_device=True,
                )
                dataset.nbytes = nbytes
                return dataset
            except RuntimeError as error:
                logger.warning(
                    "Could not place the PPO dataset (%.2f GB) on the GPU "
                    "(%s). Falling back to host memory.",
                    nbytes / 1024**3,
                    error,
                )

        dataset = _PPODataset(
            self._concatenate_samples(samples),
            total_samples,
            torch.device(self.device),
            on_device=False,
        )
        dataset.nbytes = nbytes
        return dataset

    def _combined_feed_forward_generator(
        self,
        buffers,
        advantages_by_buffer,
    ):
        """
        One epoch of globally shuffled minibatches (kept for callers that
        iterate manually; ``train_multiple`` builds the dataset once instead).
        """
        dataset = self._build_ppo_dataset(
            buffers,
            advantages_by_buffer,
        )

        yield from dataset.minibatches(self.num_mini_batch)
