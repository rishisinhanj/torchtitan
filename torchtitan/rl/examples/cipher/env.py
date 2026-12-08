# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import re
from dataclasses import dataclass

from renderers import Message

from torchtitan.rl.examples.cipher.data import CipherSample
from torchtitan.rl.rollout.message_env import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)

RULES = (
    "Decode the secret message below. It is a well-known English phrase (an idiom, proverb "
    "or title) of 2 to 5 words, encrypted as described.\n\n"
    "Keep any reasoning brief, and end with a final line of the form:\n"
    "Answer: <the decoded phrase>"
)


def parse_answer(text: str) -> str | None:
    """The last `Answer:` line of `text`, uppercased with only letters and single spaces kept,
    e.g. "**Answer:** Don't  panic!" -> "DONT PANIC"; None if absent or empty."""
    answers = re.findall(r"^\W*answer\s*:(.*)$", text, re.IGNORECASE | re.MULTILINE)
    if not answers:
        return None
    answer = " ".join(re.sub(r"[^A-Z\s]", "", answers[-1].upper()).split())
    return answer or None


class CipherEnv(MessageEnv):
    """Poses one cipher puzzle as a single user turn; the rollout ends after the first reply.

    init:  RULES + "Atbash cipher: ...\\n\\nCiphertext: YIVZP Z OVT"
    step:  "...\\nAnswer: BREAK A LEG"  -> done
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        pass

    def __init__(self, config: Config, *, env_input: CipherSample) -> None:
        self._puzzle = env_input.puzzle

    async def init(self) -> MessageEnvInitOutput:
        return MessageEnvInitOutput(
            init_prompt_messages=[
                {"role": "user", "content": f"{RULES}\n\n{self._puzzle}"}
            ]
        )

    async def step(self, completion_message: Message) -> MessageEnvStepOutput:
        return MessageEnvStepOutput(done=True)
