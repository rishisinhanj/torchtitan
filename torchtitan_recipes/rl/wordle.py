# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Training recipes for the Wordle example (``--module torchtitan_recipes.rl.wordle``)."""

from renderers import Qwen3RendererConfig

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config
from torchtitan.observability.metrics import TensorBoardLogger, WandBLogger
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.examples.wordle.data import VAL_WORDS, WordleDataset
from torchtitan.rl.examples.wordle.env import WordleEnv
from torchtitan.rl.examples.wordle.rubric import WordleProgress, WordleSolved
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.trainer.losses import GRPOLoss, OnPolicyDistillation
from torchtitan.rl.trainer.teacher import Teacher
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder

from torchtitan_recipes.rl.model_configs import build_rl_model_configs


def _wordle_rollouter_config(*, max_rollout_tokens: int) -> Rollouter.Config:
    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=WordleDataset.Config(split="train", seed=42)
        ),
        validation_dataset=WordleDataset.Config(split="val", seed=99),
        worker=MessageEnvRolloutWorker.Config(
            # A small model rarely solves early on, so the dense green count gives GRPO groups
            # reward variance. A solve scores 1.0 and the best unsolved game at most 0.27.
            rubric=Rubric.Config(
                reward_fns=[
                    WordleSolved.Config(weight=1.0),
                    WordleProgress.Config(weight=0.5),
                ]
            ),
            message_env=WordleEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=max_rollout_tokens),
        ),
    )


def _wordle_qwen3_1_7b_config(
    *, distillation: OnPolicyDistillation.Config | None
) -> Controller.Config:
    """Qwen3-1.7B on Wordle (6 GPUs: 4 gen + 2 train); ``distillation`` adds a frozen
    Qwen3-8B teacher on the trainer GPUs. Validation greedily plays every val word once."""
    # 6 turns of up to 400 completion tokens plus the rules and feedback fit in 4096.
    seq_len = 4096
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=1,
        tensor_parallel_degree=2,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1,
        tensor_parallel_degree=4,
    )

    def build(flavor: str):
        return build_rl_model_configs(
            build_model_config,
            flavor,
            seq_len=seq_len,
            attn_backend="varlen",
            trainer_parallelism=trainer_parallelism,
            generator_parallelism=generator_parallelism,
        )

    trainer_model, generator_model = build("1.7B")
    teacher = None
    if distillation is not None:
        teacher = Teacher.Config(
            model=build("8B")[0], hf_assets_path="./assets/hf/Qwen3-8B"
        )
    return Controller.Config(
        hf_assets_path="./assets/hf/Qwen3-1.7B",
        async_loop=AsyncLoopConfig(
            num_training_steps=150,
            num_prompts_per_train_step=8,
            num_samples_per_prompt=8,
            validation=ValidationConfig(
                steps=len(VAL_WORDS),
                freq=20,
                temperature=0.0,
                validate_after_training=True,
            ),
            # Equal-reward groups still carry a per-token distillation signal.
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=distillation is None
                )
            ),
        ),
        rollouter=_wordle_rollouter_config(max_rollout_tokens=seq_len),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(
            loggers=[WandBLogger.Config(), TensorBoardLogger.Config()]
        ),
        trainer=Trainer.Config(
            model=trainer_model,
            teacher=teacher,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=2e-6)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2,
                    decay_type="linear",
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True,
                interval=50,
                last_save_in_hf=True,
                export_dtype="bfloat16",
            ),
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model),
                    distillation=distillation,
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            parallelism=generator_parallelism,
            checkpointer=None,
            sampling=SamplingConfig(
                temperature=1.0,
                max_tokens=400,
            ),
        ),
    )


def rl_grpo_qwen3_1_7b_wordle() -> Controller.Config:
    """GRPO on the Wordle reward alone: the no-teacher baseline."""
    return _wordle_qwen3_1_7b_config(distillation=None)


def rl_opd_qwen3_1_7b_wordle() -> Controller.Config:
    """Pure on-policy distillation from Qwen3-8B (reverse KL only, no reward)."""
    return _wordle_qwen3_1_7b_config(
        distillation=OnPolicyDistillation.Config(kl_coef=1.0, reward_advantage_coef=0.0)
    )


def rl_opd_reward_qwen3_1_7b_wordle() -> Controller.Config:
    """On-policy distillation from Qwen3-8B plus the Wordle reward advantage."""
    return _wordle_qwen3_1_7b_config(
        distillation=OnPolicyDistillation.Config(kl_coef=1.0, reward_advantage_coef=1.0)
    )
