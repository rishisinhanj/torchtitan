# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass

from torchtitan.rl.examples.wordle.data import WordleSample
from torchtitan.rl.examples.wordle.env import parse_guess, score_guess
from torchtitan.rl.rollout import Rollout
from torchtitan.rl.rollout.rubric import RewardFn


def _guesses(rollout: Rollout) -> list[str]:
    guesses = (
        parse_guess((turn.completion_message or {}).get("content") or "")
        for turn in rollout.turns
    )
    return [guess for guess in guesses if guess is not None]


class WordleSolved(RewardFn):
    """1.0 if the rollout guessed the secret word, else 0.0."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: WordleSample) -> float:
        return float(env_input.secret in _guesses(rollout))


class WordleProgress(RewardFn):
    """The most greens any one guess got, divided by 5: a dense signal for unsolved games."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: WordleSample) -> float:
        return max(
            (
                score_guess(env_input.secret, guess).count("G") / 5
                for guess in _guesses(rollout)
            ),
            default=0.0,
        )


__all__ = ["WordleProgress", "WordleSolved"]
