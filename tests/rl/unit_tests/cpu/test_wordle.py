# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the `examples.wordle` task (scoring, env, rubric, dataset, rollouter)."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from renderers import Qwen3RendererConfig

from torchtitan.components.renderer import from_renderers
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.rl.examples.wordle import (
    WordleDataset,
    WordleEnv,
    WordleProgress,
    WordleSample,
    WordleSolved,
)
from torchtitan.rl.examples.wordle.data import TRAIN_WORDS, VAL_WORDS
from torchtitan.rl.examples.wordle.env import MAX_GUESSES, parse_guess, score_guess
from torchtitan.rl.rollout import Rollout, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan_recipes.rl.wordle import _wordle_rollouter_config


def _assistant_turn(content: str) -> RolloutTurn:
    return RolloutTurn(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.array([], dtype=np.int32),
        completion_token_ids=np.array([], dtype=np.int32),
        completion_logprobs=np.array([], dtype=np.float32),
        min_policy_version=0,
        completion_message={"role": "assistant", "content": content},
    )


def _rollout(contents: list[str]) -> Rollout:
    return Rollout(
        group_id=0,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        turns=[_assistant_turn(content) for content in contents],
    )


def _step(env: WordleEnv, content: str):
    return asyncio.run(env.step({"role": "assistant", "content": content}))


@pytest.mark.parametrize(
    ("secret", "guess", "expected"),
    (
        ("CRANE", "CRANE", "GGGGG"),
        ("CRANE", "SLATE", "XXGXG"),
        # One spare B and one spare A in ABBEY: both B's of BABES can't be green twice.
        ("ABBEY", "BABES", "YYGGX"),
        # CRANE has one E, already green at the end: the extra E's are X, not Y.
        ("CRANE", "EERIE", "XXYXG"),
        # A yellow consumes the secret's only L, so the second L is X.
        ("WORLD", "LLAMA", "YXXXX"),
    ),
)
def test_score_guess_handles_repeated_letters(
    secret: str, guess: str, expected: str
) -> None:
    assert score_guess(secret, guess) == list(expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        ("<guess>crane</guess>", "CRANE"),
        ("<guess>SLATE</guess> on second thought <guess> CRANE </guess>", "CRANE"),
        ("<guess>CRANES</guess>", None),
        ("<guess>CR4NE</guess>", None),
        ("<guess>CRÄNE</guess>", None),
        ("CRANE", None),
    ),
)
def test_parse_guess(text: str, expected: str | None) -> None:
    assert parse_guess(text) == expected


def _env() -> WordleEnv:
    env = WordleEnv(WordleEnv.Config(), env_input=WordleSample(secret="CRANE"))
    asyncio.run(env.init())
    return env


def test_env_ends_when_solved() -> None:
    env = _env()
    first = _step(env, "<guess>SLATE</guess>")
    assert not first.done
    assert first.env_messages[0]["content"] == "SLATE -> X X G X G\nGuesses left: 5"
    assert _step(env, "<guess>CRANE</guess>").done


def test_env_invalid_guess_uses_a_turn_and_game_ends_after_max_guesses() -> None:
    env = _env()
    invalid = _step(env, "I think it is CRANE")
    assert not invalid.done
    assert invalid.env_messages[0]["content"] == (
        "Invalid guess. Reply with a 5-letter word as <guess>WORD</guess>.\n"
        f"Guesses left: {MAX_GUESSES - 1}"
    )
    for _ in range(MAX_GUESSES - 2):
        assert not _step(env, "<guess>SLATE</guess>").done
    assert _step(env, "<guess>SLATE</guess>").done


def test_rewards_for_solved_and_unsolved_games() -> None:
    sample = WordleSample(secret="CRANE")
    solved = _rollout(["<guess>SLATE</guess>", "oops", "<guess>CRANE</guess>"])
    unsolved = _rollout(["<guess>SLATE</guess>", "<guess>TRACE</guess>"])
    no_valid_guess = _rollout(["CRANE"])

    def run(reward_fn, rollout: Rollout) -> float:
        return asyncio.run(reward_fn(rollout, sample))

    solved_fn = WordleSolved(WordleSolved.Config())
    progress_fn = WordleProgress(WordleProgress.Config())
    assert run(solved_fn, solved) == 1.0
    assert run(progress_fn, solved) == 1.0
    assert run(solved_fn, unsolved) == 0.0
    # Best guess TRACE -> X G G Y G has 3 greens.
    assert run(progress_fn, unsolved) == pytest.approx(0.6)
    assert run(solved_fn, no_valid_guess) == 0.0
    assert run(progress_fn, no_valid_guess) == 0.0


def test_val_pass_plays_every_held_out_val_word_once() -> None:
    assert not set(TRAIN_WORDS) & set(VAL_WORDS)
    dataset = WordleDataset(WordleDataset.Config(split="val", seed=0))
    assert sorted(next(dataset).secret for _ in VAL_WORDS) == sorted(VAL_WORDS)


def test_state_dict_resumes_the_stream() -> None:
    config = WordleDataset.Config(split="train", seed=3)
    dataset = WordleDataset(config)
    for _ in range(len(TRAIN_WORDS) - 1):  # resume right before an epoch boundary
        next(dataset)
    checkpoint = dataset.state_dict()
    expected_after = [next(dataset) for _ in range(3)]

    resumed = WordleDataset(config)
    resumed.load_state_dict(checkpoint)
    assert [next(resumed) for _ in range(3)] == expected_after


def test_rollouter_builds_playable_envs_from_training_samples() -> None:
    config = _wordle_rollouter_config(max_rollout_tokens=4096)
    rollouter = config.build(max_rollouts_in_flight=24)
    worker = config.worker.build()
    asyncio.run(
        worker.setup_async(
            tokenizer_config=HuggingFaceTokenizer.Config(),
            renderer_config=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
            hf_assets_path="tests/assets/tokenizer",
        )
    )
    _, sample = rollouter.get_training_sample()
    envs = worker.make_env_group(sample=sample, group_size=3)
    assert len(envs) == 3
    assert asyncio.run(envs[0].init()).status == RolloutStatus.ONGOING
