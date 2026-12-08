# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random
import string
from collections.abc import Iterator
from dataclasses import dataclass
from typing import get_args, Literal

from torchtitan.rl.rollout.data import RLDataset

# Well-known English idioms, proverbs and titles, sorted. Every 5th phrase is held out for
# validation, so val answers are never trained on.
_PHRASES = tuple(
    line.strip()
    for line in """
    A BLESSING IN DISGUISE
    A DIME A DOZEN
    A LEAP OF FAITH
    A PENNY SAVED
    A PERFECT STORM
    A PIECE OF CAKE
    ACROSS THE BOARD
    ACTIONS SPEAK LOUDER THAN WORDS
    ADD INSULT TO INJURY
    ALL BARK AND NO BITE
    ALL EARS
    ALL HANDS ON DECK
    ALL THAT GLITTERS
    AN ARM AND A LEG
    APPLES AND ORANGES
    AS GOOD AS GOLD
    BACK TO SQUARE ONE
    BACK TO THE FUTURE
    BARKING UP THE WRONG TREE
    BEAT AROUND THE BUSH
    BEAUTY AND THE BEAST
    BEAUTY IS SKIN DEEP
    BEHIND THE SCENES
    BEST FOOT FORWARD
    BETTER LATE THAN NEVER
    BETTER SAFE THAN SORRY
    BIG FISH
    BIRDS OF A FEATHER
    BITE THE BULLET
    BITE THE DUST
    BLACK SHEEP
    BLAST FROM THE PAST
    BLOW OFF STEAM
    BLUE MOON
    BOTTOM OF THE BARREL
    BREAK A LEG
    BREAK THE BANK
    BREAK THE ICE
    BRING HOME THE BACON
    BURN THE MIDNIGHT OIL
    BURST YOUR BUBBLE
    BURY THE HATCHET
    BUSY AS A BEE
    BY THE BOOK
    CALL IT A DAY
    CALM BEFORE THE STORM
    CASTLES IN THE AIR
    CAT GOT YOUR TONGUE
    CAUGHT RED HANDED
    CHANGE OF HEART
    CHASING RAINBOWS
    CHIP OFF THE OLD BLOCK
    CLEAN AS A WHISTLE
    CLOSE BUT NO CIGAR
    COLD FEET
    COME RAIN OR SHINE
    COOL AS A CUCUMBER
    COUCH POTATO
    COUNT YOUR BLESSINGS
    CROSS YOUR FINGERS
    CRY OVER SPILT MILK
    CRYSTAL CLEAR
    CURIOSITY KILLED THE CAT
    CUT CORNERS
    CUT THE MUSTARD
    CUT TO THE CHASE
    CUTTING EDGE
    DARK HORSE
    DEAD POETS SOCIETY
    DIE HARD
    DOG DAYS OF SUMMER
    DOWN TO EARTH
    DOWN TO THE WIRE
    DRAW THE LINE
    DRESSED TO THE NINES
    DROP IN THE BUCKET
    EASIER SAID THAN DONE
    EASY COME EASY GO
    EAT YOUR HEART OUT
    EVERY DOG HAS ITS DAY
    EYE OF THE TIGER
    FACE THE MUSIC
    FAIR AND SQUARE
    FALL ON DEAF EARS
    FAMOUS LAST WORDS
    FIGHT CLUB
    FINDING NEMO
    FIRST THINGS FIRST
    FISH OUT OF WATER
    FIT AS A FIDDLE
    FLY ON THE WALL
    FOOD FOR THOUGHT
    FOOL ME ONCE
    FORREST GUMP
    FREE AS A BIRD
    FROM RAGS TO RICHES
    FROM SCRATCH
    FULL STEAM AHEAD
    GAME OF THRONES
    GET A MOVE ON
    GET THE BALL ROLLING
    GET YOUR ACT TOGETHER
    GIVE ME A BREAK
    GO THE EXTRA MILE
    GO WITH THE FLOW
    GOLDEN RULE
    GONE WITH THE WIND
    GOOD MORNING VIETNAM
    GREAT MINDS THINK ALIKE
    GREEN WITH ENVY
    HANG IN THERE
    HAPPY FEET
    HAPPY GO LUCKY
    HARD NUT TO CRACK
    HARRY POTTER
    HASTE MAKES WASTE
    HEAD OVER HEELS
    HEART OF GOLD
    HIDE AND SEEK
    HIGH AND DRY
    HIGH NOON
    HIGH SCHOOL MUSICAL
    HIT THE BOOKS
    HIT THE HAY
    HIT THE ROAD
    HOLD YOUR HORSES
    HOME ALONE
    HOME SWEET HOME
    HONESTY IS THE BEST POLICY
    HOOK LINE AND SINKER
    HOT POTATO
    ICE AGE
    IN A NUTSHELL
    IN HOT WATER
    IN THE DOGHOUSE
    IN THE NICK OF TIME
    IN THE SAME BOAT
    INSIDE OUT
    IT TAKES TWO TO TANGO
    JACK OF ALL TRADES
    JUMP THE GUN
    JURASSIC PARK
    JUST DO IT
    KEEP AN EYE OUT
    KEEP CALM AND CARRY ON
    KEEP YOUR CHIN UP
    KICK THE BUCKET
    KING KONG
    KNOCK ON WOOD
    KNOWLEDGE IS POWER
    LAND OF THE FREE
    LAST BUT NOT LEAST
    LEARN THE ROPES
    LEAVE NO STONE UNTURNED
    LESS IS MORE
    LET IT BE
    LET IT GO
    LET SLEEPING DOGS LIE
    LIFE OF PI
    LIGHTS CAMERA ACTION
    LIKE FATHER LIKE SON
    LITTLE WOMEN
    LONG TIME NO SEE
    LOOK BEFORE YOU LEAP
    LORD OF THE RINGS
    LOST IN TRANSLATION
    LOVE ACTUALLY
    LOVE IS BLIND
    MEAN GIRLS
    MEET THE PARENTS
    MIND YOUR OWN BUSINESS
    MISSION IMPOSSIBLE
    MONEY TALKS
    NEVER SAY NEVER
    NEW KID ON THE BLOCK
    NIGHT AT THE MUSEUM
    NINE TO FIVE
    NO PAIN NO GAIN
    NO STRINGS ATTACHED
    NO TIME TO DIE
    NOT MY CUP OF TEA
    NOTHING TO LOSE
    ODDS AND ENDS
    OFF THE HOOK
    OFF THE RECORD
    OLD HABITS DIE HARD
    ON CLOUD NINE
    ON THE BALL
    ON THE FENCE
    ON THE ROCKS
    ON THE SAME PAGE
    ON THIN ICE
    ONCE IN A BLUE MOON
    ONCE UPON A TIME
    ONE FOR THE ROAD
    OPEN SESAME
    OUT OF THE BLUE
    OUT OF THE WOODS
    OVER THE MOON
    PAINT THE TOWN RED
    PARTNERS IN CRIME
    PASS THE BUCK
    PEACE OF MIND
    PLAY IT BY EAR
    POT OF GOLD
    PRACTICE MAKES PERFECT
    PRIDE AND PREJUDICE
    PULL THE PLUG
    QUEEN OF HEARTS
    QUIET AS A MOUSE
    RAIN CHECK
    RAINING CATS AND DOGS
    RAISE THE BAR
    READ BETWEEN THE LINES
    RETURN OF THE JEDI
    RIGHT AS RAIN
    RING A BELL
    RISE AND SHINE
    ROCK THE BOAT
    ROLL WITH THE PUNCHES
    RUN OUT OF STEAM
    SAFE AND SOUND
    SCHOOL OF ROCK
    SECOND NATURE
    SEE EYE TO EYE
    SHAPE UP OR SHIP OUT
    SHERLOCK HOLMES
    SHOW ME THE MONEY
    SILENCE IS GOLDEN
    SILVER LINING
    SINGING IN THE RAIN
    SINK OR SWIM
    SLEEP ON IT
    SLEEPING BEAUTY
    SLOW AND STEADY
    SMALL WORLD
    SNOW WHITE
    SO FAR SO GOOD
    SPEAK OF THE DEVIL
    SPILL THE BEANS
    SPIRITED AWAY
    STAND BY ME
    STAND YOUR GROUND
    STAR WARS
    STEAL THE SHOW
    STICK TO YOUR GUNS
    STRANGER THINGS
    TAKE IT EASY
    TASTE OF YOUR OWN MEDICINE
    THE APPLE OF MY EYE
    THE BEST OF BOTH WORLDS
    THE BIG APPLE
    THE DARK KNIGHT
    THE EARLY BIRD
    THE ELEPHANT IN THE ROOM
    THE GODFATHER
    THE GOLDEN GOOSE
    THE GREAT GATSBY
    THE HUNGER GAMES
    THE KARATE KID
    THE LAST STRAW
    THE LION KING
    THE LITTLE MERMAID
    THE MATRIX
    THE PEN IS MIGHTIER
    THE PRINCESS BRIDE
    THE SHINING
    THE SILENCE OF THE LAMBS
    THE SKY IS THE LIMIT
    THE SOUND OF MUSIC
    THE TERMINATOR
    THE TIP OF THE ICEBERG
    THE USUAL SUSPECTS
    THE WHOLE NINE YARDS
    THE WIZARD OF OZ
    THINK OUTSIDE THE BOX
    THROUGH THICK AND THIN
    THROW IN THE TOWEL
    TIME FLIES
    TIME IS MONEY
    TIME WILL TELL
    TO EACH THEIR OWN
    TOP GUN
    TOP OF THE WORLD
    TOY STORY
    TRICK OR TREAT
    TWO HEADS ARE BETTER
    UNDER PRESSURE
    UNDER THE RADAR
    UNDER THE SEA
    UNDER THE WEATHER
    UP AND RUNNING
    UP IN THE AIR
    WALK IN THE PARK
    WALK THE TALK
    WASTE NOT WANT NOT
    WATER UNDER THE BRIDGE
    WE WILL ROCK YOU
    WHEN PIGS FLY
    WHITE CHRISTMAS
    WILD GOOSE CHASE
    WIN SOME LOSE SOME
    WITH FLYING COLORS
    WONDER WOMAN
    WRAP YOUR HEAD AROUND IT
    YELLOW SUBMARINE
    YOU ONLY LIVE ONCE
    ZERO TO HERO
    """.strip().splitlines()
)
TRAIN_PHRASES = tuple(phrase for i, phrase in enumerate(_PHRASES) if i % 5 != 0)
VAL_PHRASES = _PHRASES[::5]

Cipher = Literal["caesar", "atbash", "emoji", "a1z26", "reversed", "reversed_caesar"]
CIPHERS: tuple[Cipher, ...] = get_args(Cipher)

_ALPHABET = string.ascii_uppercase
# Single-codepoint animal emoji (U+1F400..U+1F43E); each puzzle draws 26 distinct ones.
_EMOJIS = tuple(chr(code) for code in range(0x1F400, 0x1F43F))


def caesar(text: str, shift: int) -> str:
    """Shift every letter forward by `shift`, wrapping Z to A: `caesar("ABZ", 3)` -> "DEC"."""
    return text.translate(
        str.maketrans(_ALPHABET, _ALPHABET[shift:] + _ALPHABET[:shift])
    )


def atbash(text: str) -> str:
    """Mirror every letter in the alphabet: `atbash("ABC")` -> "ZYX"."""
    return text.translate(str.maketrans(_ALPHABET, _ALPHABET[::-1]))


def a1z26(text: str) -> str:
    """Letters as alphabet positions: `a1z26("AB CD")` -> "1-2 / 3-4"."""
    return " / ".join(
        "-".join(str(ord(letter) - ord("A") + 1) for letter in word)
        for word in text.split()
    )


def reverse_words(text: str) -> str:
    """Reverse each word's letters in place: `reverse_words("AB CD")` -> "BA DC"."""
    return " ".join(word[::-1] for word in text.split())


@dataclass(frozen=True, kw_only=True, slots=True)
class CipherSample:
    """One puzzle: `puzzle` states the cipher, its key and the ciphertext of `answer`."""

    puzzle: str
    cipher: Cipher
    answer: str


class CipherDataset(RLDataset):
    """Streams phrases from the train or val split, reshuffled every epoch, each encrypted with
    a cipher and key drawn from the seeded RNG.

    Validation builds a fresh dataset per pass, so `len(VAL_PHRASES)` prompts play every val
    phrase exactly once.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        split: Literal["train", "val"]
        seed: int

    def __init__(self, config: Config) -> None:
        self._phrases = TRAIN_PHRASES if config.split == "train" else VAL_PHRASES
        self._rng = random.Random(config.seed)
        self._order: list[str] = []
        self._cursor = 0

    def __iter__(self) -> Iterator[CipherSample]:
        return self

    def __next__(self) -> CipherSample:
        if self._cursor == len(self._order):
            self._order = list(self._phrases)
            self._rng.shuffle(self._order)
            self._cursor = 0
        phrase = self._order[self._cursor]
        self._cursor += 1

        cipher = self._rng.choice(CIPHERS)
        shift = self._rng.randint(1, 25)
        shift_rule = f"every letter was shifted forward {shift} places, wrapping Z to A"
        match cipher:
            case "caesar":
                ciphertext = caesar(phrase, shift)
                rule = f"Caesar cipher: {shift_rule}."
            case "atbash":
                ciphertext = atbash(phrase)
                rule = (
                    "Atbash cipher: every letter was replaced by its mirror in the "
                    "alphabet (A<->Z, B<->Y, C<->X, ...)."
                )
            case "emoji":
                table = dict(zip(_ALPHABET, self._rng.sample(_EMOJIS, len(_ALPHABET))))
                ciphertext = phrase.translate(str.maketrans(table))
                legend = ", ".join(
                    f"{table[letter]} = {letter}"
                    for letter in sorted(set(phrase) - {" "})
                )
                rule = f"Emoji substitution: each emoji is one letter. Key: {legend}"
            case "a1z26":
                ciphertext = a1z26(phrase)
                rule = (
                    "A1Z26 cipher: each letter is its alphabet position (A=1, ..., "
                    "Z=26). Letters are separated by '-' and words by ' / '."
                )
            case "reversed":
                ciphertext = reverse_words(phrase)
                rule = "Reversed words: each word's letters were written backwards."
            case "reversed_caesar":
                ciphertext = caesar(reverse_words(phrase), shift)
                rule = (
                    "Two steps: first each word's letters were written backwards, "
                    f"then {shift_rule}. Undo both."
                )
        return CipherSample(
            puzzle=f"{rule}\n\nCiphertext: {ciphertext}", cipher=cipher, answer=phrase
        )

    def state_dict(self) -> dict:
        return {
            "rng_state": self._rng.getstate(),
            "order": list(self._order),
            "cursor": self._cursor,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self._rng.setstate(state_dict["rng_state"])
        self._order = list(state_dict["order"])
        self._cursor = state_dict["cursor"]
