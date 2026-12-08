# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import difflib
from dataclasses import dataclass

from torchtitan.rl.examples.cipher.data import CipherSample
from torchtitan.rl.examples.cipher.env import parse_answer
from torchtitan.rl.rollout import Rollout
from torchtitan.rl.rollout.rubric import RewardFn


def _answer(rollout: Rollout) -> str | None:
    message = rollout.turns[-1].completion_message or {}
    return parse_answer(message.get("content") or "")


class CipherSolved(RewardFn):
    """1.0 if the final `Answer:` line matches the phrase after normalization, else 0.0."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: CipherSample) -> float:
        return float(_answer(rollout) == env_input.answer)


class CipherProgress(RewardFn):
    """Character-level similarity of the answer to the phrase, raised to the 4th power so only
    near-misses score high (as in alphabet_sort); a dense signal for unsolved puzzles."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: CipherSample) -> float:
        answer = _answer(rollout)
        if answer is None:
            return 0.0
        return difflib.SequenceMatcher(None, answer, env_input.answer).ratio() ** 4


__all__ = ["CipherProgress", "CipherSolved"]
