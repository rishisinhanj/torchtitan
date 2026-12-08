# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from renderers import Message

from torchtitan.rl.examples.wordle.data import WordleSample
from torchtitan.rl.rollout.message_env import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)

MAX_GUESSES = 6

RULES_PROMPT = (
    f"Let's play Wordle. Guess the hidden 5-letter English word in at most {MAX_GUESSES} "
    "guesses.\n\n"
    "After each guess you get one mark per letter:\n"
    "G = the letter is in the word and in the right spot\n"
    "Y = the letter is in the word but in the wrong spot\n"
    "X = the letter is not in the word\n\n"
    "Reply with your guess as <guess>WORD</guess>. Keep any reasoning brief."
)


def parse_guess(text: str) -> str | None:
    """The last `<guess>...</guess>` in `text`, uppercased; None unless it is 5 ASCII letters."""
    guesses = re.findall(r"<guess>(.*?)</guess>", text, re.DOTALL | re.IGNORECASE)
    if not guesses:
        return None
    guess = guesses[-1].strip().upper()
    return guess if re.fullmatch(r"[A-Z]{5}", guess) else None


def score_guess(secret: str, guess: str) -> list[str]:
    """One mark per letter of `guess`: "G" (right spot), "Y" (in the word elsewhere), "X".

    Each yellow consumes one non-green copy of its letter in `secret`, e.g.
    `score_guess("CRANE", "EERIE")` -> ["X", "X", "Y", "X", "G"].
    """
    marks = ["G" if s == g else "X" for s, g in zip(secret, guess, strict=True)]
    unmatched = Counter(s for s, mark in zip(secret, marks) if mark != "G")
    for i, letter in enumerate(guess):
        if marks[i] != "G" and unmatched[letter] > 0:
            marks[i] = "Y"
            unmatched[letter] -= 1
    return marks


def format_feedback(guess: str, marks: list[str]) -> str:
    return f"{guess} -> {' '.join(marks)}"


class WordleEnv(MessageEnv):
    """Plays one Wordle game as a chat. Every assistant turn uses a guess, even an invalid one;
    the game ends when the word is guessed or after `MAX_GUESSES` turns.

        init:  RULES_PROMPT
        step:  "<guess>SLATE</guess>"  -> "SLATE -> X X G X G\nGuesses left: 5"
        step:  "no idea"               -> "Invalid guess. ...\nGuesses left: 4"
        step:  "<guess>CRANE</guess>"  -> "CRANE -> G G G G G\nGuesses left: 3", done
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        pass

    def __init__(self, config: Config, *, env_input: WordleSample) -> None:
        self._secret = env_input.secret
        self._num_guesses = 0

    async def init(self) -> MessageEnvInitOutput:
        return MessageEnvInitOutput(
            init_prompt_messages=[{"role": "user", "content": RULES_PROMPT}]
        )

    async def step(self, completion_message: Message) -> MessageEnvStepOutput:
        self._num_guesses += 1
        guess = parse_guess(completion_message.get("content") or "")
        if guess is None:
            feedback = (
                "Invalid guess. Reply with a 5-letter word as <guess>WORD</guess>."
            )
        else:
            feedback = format_feedback(guess, score_guess(self._secret, guess))
        guesses_left = MAX_GUESSES - self._num_guesses
        return MessageEnvStepOutput(
            env_messages=[
                {"role": "user", "content": f"{feedback}\nGuesses left: {guesses_left}"}
            ],
            done=guess == self._secret or guesses_left == 0,
        )
