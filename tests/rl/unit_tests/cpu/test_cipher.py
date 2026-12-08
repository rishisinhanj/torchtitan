# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the `examples.cipher` task (encoders, answer parsing, rubric, dataset)."""

from __future__ import annotations

import asyncio
import re

import numpy as np
import pytest

from torchtitan.rl.examples.cipher import (
    CipherDataset,
    CipherProgress,
    CipherSample,
    CipherSolved,
)
from torchtitan.rl.examples.cipher.data import (
    a1z26,
    atbash,
    caesar,
    CIPHERS,
    reverse_words,
    TRAIN_PHRASES,
    VAL_PHRASES,
)
from torchtitan.rl.examples.cipher.env import parse_answer
from torchtitan.rl.rollout import Rollout, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.types import RolloutTurnID


def _decode(sample: CipherSample) -> str:
    """Solve `sample.puzzle` from its text alone, as the model must."""
    rule, ciphertext = sample.puzzle.split("\n\nCiphertext: ")
    shift = re.search(r"shifted forward (\d+) places", rule)
    match sample.cipher:
        case "caesar":
            return caesar(ciphertext, -int(shift.group(1)))
        case "atbash":
            return atbash(ciphertext)
        case "emoji":
            table = dict(re.findall(r"(\S+) = ([A-Z])", rule))
            return "".join(table.get(char, char) for char in ciphertext)
        case "a1z26":
            return " ".join(
                "".join(chr(ord("A") + int(n) - 1) for n in word.split("-"))
                for word in ciphertext.split(" / ")
            )
        case "reversed":
            return reverse_words(ciphertext)
        case "reversed_caesar":
            return reverse_words(caesar(ciphertext, -int(shift.group(1))))


def test_encoders_on_known_examples() -> None:
    assert caesar("ABC XYZ", 3) == "DEF ABC"
    assert atbash("ABC XYZ") == "ZYX CBA"
    assert a1z26("AB Z") == "1-2 / 26"
    assert reverse_words("BREAK A LEG") == "KAERB A GEL"


def test_every_cipher_decodes_to_the_answer_from_the_puzzle_text() -> None:
    dataset = CipherDataset(CipherDataset.Config(split="train", seed=0))
    samples = [next(dataset) for _ in range(300)]
    assert {sample.cipher for sample in samples} == set(CIPHERS)
    for sample in samples:
        assert _decode(sample) == sample.answer, sample


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        ("Answer: break a leg", "BREAK A LEG"),
        ("Answer: SPILL\nthinking...\n**Answer:** Don't  panic!", "DONT PANIC"),
        ("answer :   the   matrix.  ", "THE MATRIX"),
        ("The answer is BREAK A LEG", None),
        ("Answer: 123", None),
    ),
)
def test_parse_answer(text: str, expected: str | None) -> None:
    assert parse_answer(text) == expected


def _rollout(content: str) -> Rollout:
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.array([], dtype=np.int32),
        completion_token_ids=np.array([], dtype=np.int32),
        completion_logprobs=np.array([], dtype=np.float32),
        min_policy_version=0,
        completion_message={"role": "assistant", "content": content},
    )
    return Rollout(
        group_id=0, rollout_id=0, status=RolloutStatus.COMPLETED, turns=[turn]
    )


def test_rewards() -> None:
    sample = CipherSample(puzzle="", cipher="atbash", answer="BREAK A LEG")
    solved_fn = CipherSolved(CipherSolved.Config())
    progress_fn = CipherProgress(CipherProgress.Config())

    def run(reward_fn, content: str) -> float:
        return asyncio.run(reward_fn(_rollout(content), sample))

    assert run(solved_fn, "Answer: Break a leg!") == 1.0
    assert run(progress_fn, "Answer: Break a leg!") == 1.0
    assert run(solved_fn, "Answer: BREAK A LEF") == 0.0
    # 10 of 11 characters match: ratio 10/11.
    assert run(progress_fn, "Answer: BREAK A LEF") == pytest.approx((10 / 11) ** 4)
    assert run(solved_fn, "BREAK A LEG") == 0.0
    assert run(progress_fn, "BREAK A LEG") == 0.0


def test_val_pass_plays_every_held_out_val_phrase_once() -> None:
    assert not set(TRAIN_PHRASES) & set(VAL_PHRASES)
    dataset = CipherDataset(CipherDataset.Config(split="val", seed=0))
    assert sorted(next(dataset).answer for _ in VAL_PHRASES) == sorted(VAL_PHRASES)


def test_state_dict_resumes_the_stream() -> None:
    config = CipherDataset.Config(split="train", seed=3)
    dataset = CipherDataset(config)
    for _ in range(len(TRAIN_PHRASES) - 1):  # resume right before an epoch boundary
        next(dataset)
    checkpoint = dataset.state_dict()
    expected_after = [next(dataset) for _ in range(3)]

    resumed = CipherDataset(config)
    resumed.load_state_dict(checkpoint)
    assert [next(resumed) for _ in range(3)] == expected_after
