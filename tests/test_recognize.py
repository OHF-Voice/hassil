import io
from typing import Dict, Set, cast

import pytest

from hassil import Intents, recognize, recognize_all, recognize_best, recognize_ranked
from hassil.errors import MissingListError
from hassil.expression import TextChunk
from hassil.intents import SlotList, TextSlotList
from hassil.models import MatchEntity, UnmatchedRangeEntity, UnmatchedTextEntity
from hassil.recognize import MISSING_ENTITY
from hassil.string_matcher import _RANGE_TRIE_CACHE
from hassil.util import normalize_for_matching

TEST_YAML = """
language: "en"
intents:
  TurnOnTV:
    data:
      - sentences:
          - "turn on [the] TV in <area>"
          - "turn on <area> TV"
        slots:
          domain: "media_player"
          name: "roku"
  SetBrightness:
    data:
      - sentences:
          - "set [the] brightness in <area> to <brightness>"
        slots:
          domain: "light"
          name: "all"
      - sentences:
          - "set [the] brightness of <name> to <brightness>"
        requires_context:
          domain: "light"
        slots:
          domain: "light"
  GetTemperature:
    data:
      - sentences:
          - "<what_is> [the] temperature in <area>"
        slots:
          domain: "climate"
  CloseCover:
    data:
      - sentences:
          - "close <name>"
        requires_context:
          domain: "cover"
        slots:
          domain: "cover"
  Play:
    data:
      - sentences:
          - "play <name>"
        excludes_context:
          domain:
            - "cover"
            - "light"
  CloseCurtains:
    data:
      - sentences:
          - "close [the] curtains [in <area>]"
        slots:
          domain: "cover"
          device_class: "curtain"
        requires_context:
          area:
            slot: true
          not_copied: "not copied value"
          copied_to_different:
            value: null
            slot: "different_slot"
expansion_rules:
  area: "[the] {area}"
  name: "[the] {name}"
  brightness: "{brightness_pct}[%| percent]"
  what_is: "(what's | whats | what is)"
lists:
  brightness_pct:
    range:
      type: percentage
      from: 0
      to: 100
skip_words:
  - "please"
"""


@pytest.fixture
def intents():
    with io.StringIO(TEST_YAML) as test_file:
        return Intents.from_yaml(test_file)


@pytest.fixture
def slot_lists():
    return {
        "area": TextSlotList.from_tuples(
            [("kitchen", "area.kitchen"), ("living room", "area.living_room")]
        ),
        "name": TextSlotList.from_tuples(
            [
                ("hue", "light.hue", {"domain": "light"}),
                (
                    "garage door",
                    "cover.garage_door",
                    {"domain": "cover"},
                ),
                (
                    "blue curtains",
                    "cover.blue_curtains",
                    {
                        "domain": "cover",
                        "device_class": "curtain",
                        "area": "living_room",
                    },
                ),
                (
                    "roku",
                    "media_player.roku",
                    {"domain": "media_player"},
                ),
            ]
        ),
    }


# pylint: disable=redefined-outer-name
def test_turn_on(intents, slot_lists):
    result = recognize("turn on kitchen TV, please", intents, slot_lists=slot_lists)
    assert result is not None
    assert result.intent.name == "TurnOnTV"

    assert result.text_chunks_matched > 0

    area = result.entities["area"]
    assert area.name == "area"
    assert area.value == "area.kitchen"
    assert area.text_span == (8, 15)

    # From YAML
    assert result.entities["domain"].value == "media_player"
    assert result.entities["name"].value == "roku"


def test_name_with_trailing_initialism():
    """A name ending in an initialism matches at the end of a sentence."""
    yaml_text = """
language: "en"
intents:
  TurnOff:
    data:
      - sentences:
          - "turn off {name}"
"""
    with io.StringIO(yaml_text) as yaml_file:
        intents = Intents.from_yaml(yaml_file)

    slot_lists = {"name": TextSlotList.from_tuples([("A.C.", "climate.ac")])}

    for text in ("turn off A.C.", "turn off a.c."):
        result = recognize(text, intents, slot_lists=slot_lists)
        assert result is not None, text
        assert result.entities["name"].value == "climate.ac"


def test_elided_article_without_space():
    """An elided article attaches to the next word: "nell'ingresso", "l'entrée"."""
    # Shaped like the real it/fr templates, where the expansion rule carries its
    # own trailing space and the sentence adds another one before the slot.
    yaml_text = """
language: "it"
intents:
  GetState:
    data:
      - sentences:
          - "quante luci sono accese <in> [<the>] {area}"
expansion_rules:
  in: "(dentro |in | ne[l |i |gli |llo |lla |lle |ll'[ ]])"
  the: "(l(o |a |e )|i[l] |gli |l'[ ])"
"""
    with io.StringIO(yaml_text) as yaml_file:
        intents = Intents.from_yaml(yaml_file)

    slot_lists = {
        "area": TextSlotList.from_tuples(
            [("ingresso", "area.ingresso"), ("soggiorno", "area.soggiorno")]
        )
    }

    # Elided, as the language is actually written and spoken.
    for text in (
        "quante luci sono accese nell'ingresso",
        "quante luci sono accese nell’ingresso",
        # Still accepted with a space, so existing sentences keep matching.
        "quante luci sono accese nell' ingresso",
    ):
        result = recognize(text, intents, slot_lists=slot_lists)
        assert result is not None, text
        assert result.entities["area"].value == "area.ingresso", text

    # Unelided forms must not regress.
    for text in (
        "quante luci sono accese nel soggiorno",
        "quante luci sono accese in soggiorno",
        "quante luci sono accese dentro il soggiorno",
    ):
        result = recognize(text, intents, slot_lists=slot_lists)
        assert result is not None, text
        assert result.entities["area"].value == "area.soggiorno", text

    # An apostrophe does not license a missing word.
    assert (
        recognize("quante luci sono accese nell'atrio", intents, slot_lists=slot_lists)
        is None
    )


def test_elided_article_before_name():
    """The same applies to a name: "l'aria condizionata è accesa"."""
    yaml_text = """
language: "it"
intents:
  GetState:
    data:
      - sentences:
          - "[<the>] {name} è accesa"
expansion_rules:
  the: "(l(o |a |e )|i[l] |gli |l'[ ])"
"""
    with io.StringIO(yaml_text) as yaml_file:
        intents = Intents.from_yaml(yaml_file)

    slot_lists = {
        "name": TextSlotList.from_tuples(
            [
                ("aria condizionata", "climate.ac"),
                ("lavastoviglie", "switch.dishwasher"),
            ]
        )
    }

    for text in ("l'aria condizionata è accesa", "l’aria condizionata è accesa"):
        result = recognize(text, intents, slot_lists=slot_lists)
        assert result is not None, text
        assert result.entities["name"].value == "climate.ac", text

    result = recognize("la lavastoviglie è accesa", intents, slot_lists=slot_lists)
    assert result is not None
    assert result.entities["name"].value == "switch.dishwasher"


# pylint: disable=redefined-outer-name
def test_brightness_area(intents, slot_lists):
    result = recognize(
        "set the brightness in the living room to 75%", intents, slot_lists=slot_lists
    )
    assert result is not None
    assert result.intent.name == "SetBrightness"

    assert result.text_chunks_matched > 0

    assert result.entities["area"].value == "area.living_room"
    assert result.entities["brightness_pct"].value == 75
    assert result.entities["brightness_pct"].text_span == (41, 43)

    # From YAML
    assert result.entities["domain"].value == "light"
    assert result.entities["name"].value == "all"


# pylint: disable=redefined-outer-name
def test_brightness_area_words(intents, slot_lists):
    result = recognize(
        "set brightness in the living room to forty-two percent",
        intents,
        slot_lists=slot_lists,
        language="en",
    )
    assert result is not None
    assert result.intent.name == "SetBrightness"

    assert result.entities["area"].value == "area.living_room"
    assert result.entities["brightness_pct"].value == 42
    assert result.entities["brightness_pct"].text_span == (37, 46)

    # From YAML
    assert result.entities["domain"].value == "light"
    assert result.entities["domain"].text_span is None

    assert result.entities["name"].value == "all"
    assert result.entities["name"].text_span is None


# pylint: disable=redefined-outer-name
def test_brightness_name(intents, slot_lists):
    result = recognize(
        "set brightness of the hue to 50%", intents, slot_lists=slot_lists
    )
    assert result is not None
    assert result.intent.name == "SetBrightness"

    assert result.entities["name"].value == "light.hue"
    assert result.entities["brightness_pct"].value == 50

    # From YAML
    assert result.entities["domain"].value == "light"


# pylint: disable=redefined-outer-name
def test_brightness_not_cover(intents, slot_lists):
    result = recognize(
        "set brightness of the garage door to 50%", intents, slot_lists=slot_lists
    )
    assert result is None


# pylint: disable=redefined-outer-name
def test_temperature(intents, slot_lists):
    result = recognize(
        "what is the temperature in the living room?", intents, slot_lists=slot_lists
    )
    assert result is not None
    assert result.intent.name == "GetTemperature"

    assert result.entities["area"].value == "area.living_room"

    # From YAML
    assert result.entities["domain"].value == "climate"


# pylint: disable=redefined-outer-name
def test_close_name(intents, slot_lists):
    result = recognize("close the garage door", intents, slot_lists=slot_lists)
    assert result is not None
    assert result.intent.name == "CloseCover"

    assert result.entities["name"].value == "cover.garage_door"

    # From YAML
    assert result.entities["domain"].value == "cover"


# pylint: disable=redefined-outer-name
def test_close_not_light(intents, slot_lists):
    result = recognize("close the hue", intents, slot_lists=slot_lists)
    assert result is None


# pylint: disable=redefined-outer-name
def test_play(intents, slot_lists):
    result = recognize("play roku", intents, slot_lists=slot_lists)
    assert result is not None
    assert result.intent.name == "Play"

    assert result.entities["name"].value == "media_player.roku"

    # From context
    assert result.context["domain"] == "media_player"


# pylint: disable=redefined-outer-name
def test_play_no_cover(intents, slot_lists):
    result = recognize("play the garage door", intents, slot_lists=slot_lists)
    assert result is None


# pylint: disable=redefined-outer-name
def test_requires_context_implicit(intents, slot_lists):
    intent_context = {
        "area": "living room",
        "not_copied": "not copied value",
        "copied_to_different": "copied value",
    }

    result = recognize(
        "close the curtains",
        intents,
        slot_lists=slot_lists,
        intent_context=intent_context,
    )
    assert result is not None
    assert result.intent.name == "CloseCurtains"

    # test_slot should not be copied over
    assert set(result.entities.keys()) == {
        "area",
        "domain",
        "device_class",
        "different_slot",
    }
    assert result.entities["area"].value == "living room"
    assert result.entities["domain"].value == "cover"
    assert result.entities["device_class"].value == "curtain"
    assert result.entities["different_slot"].value == "copied value"


# pylint: disable=redefined-outer-name
def test_requires_context_none_provided(intents, slot_lists):
    result = recognize("close the curtains", intents, slot_lists=slot_lists)
    assert result is None


def test_lists_no_template() -> None:
    """Ensure list values without template syntax are plain text."""
    yaml_text = """
    language: "en"
    intents: {}
    lists:
      test:
        values:
          - "test value"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    test_list = cast(TextSlotList, intents.slot_lists["test"])
    text_in = test_list.values[0].text_in
    assert isinstance(text_in, TextChunk)
    assert text_in.text == "test value"


def test_list_text_normalized() -> None:
    """Ensure list text in values are normalized."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "run {test_name}"
    lists:
      test_name:
        values:
          - "tEsT    1"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("run test 1", intents)
    assert result is not None
    assert result.entities["test_name"].value == "tEsT    1"


def test_list_value_internal_abbreviation_period() -> None:
    """A list value with an abbreviation period matches with or without the dot.

    Incoming text is punctuation-stripped before matching, so a value like
    "Sgt. Pepper" must be stripped the same way or the "." only ever sits on the
    stored side and the value never matches. Initialisms ("A.C.") are preserved
    on both sides and keep matching.
    """
    yaml_text = """
    language: "en"
    intents:
      Play:
        data:
          - sentences:
              - "play {track}"
    lists:
      track:
        values:
          - "Sgt. Pepper"
          - "A.C. Milan"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for text in ("play Sgt. Pepper", "play Sgt Pepper"):
        result = recognize(text, intents)
        assert result is not None, text
        assert result.entities["track"].value == "Sgt. Pepper"

    # Initialisms are unaffected: the period is kept on both sides.
    result = recognize("play A.C. Milan", intents)
    assert result is not None
    assert result.entities["track"].value == "A.C. Milan"


def test_sentence_text_normalized() -> None:
    """Ensure sentence text is normalized."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "what's the time"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("what’s the time", intents)
    assert result is not None


def test_skip_prefix() -> None:
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "run {test_name}"
    lists:
      test_name:
        values:
          - "test"
    skip_words:
      - "the"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("run the test", intents)
    assert result is not None
    assert result.original_text == "run the test"
    assert result.entities["test_name"].value == "test"
    assert result.entities["test_name"].text_span == (8, 12)


def test_skip_sorted() -> None:
    """Ensure skip words are processed longest first"""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "run {test_name}"
    lists:
      test_name:
        values:
          - "test"
    skip_words:
      - "could"
      - "could you"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("could you run test", intents)
    assert result is not None
    assert result.entities["test_name"].value == "test"


def test_skip_in_wildcard_start() -> None:
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "{message} broadcast"
    lists:
      message:
        wildcard: true
    skip_words:
      - "please"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("please come upstairs broadcast", intents)
    assert result is not None
    assert result.entities["message"].value == "please come upstairs"

    # Only the first please should be removed
    result = recognize("please come upstairs broadcast please", intents)
    assert result is not None
    assert result.entities["message"].value == "please come upstairs"


def test_skip_in_wildcard_end() -> None:
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "broadcast {message}"
    lists:
      message:
        wildcard: true
    skip_words:
      - "please"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("broadcast please come upstairs", intents)
    assert result is not None
    assert result.entities["message"].value == "please come upstairs"

    # Only the first please should be removed
    result = recognize("please broadcast please come upstairs", intents)
    assert result is not None
    assert result.entities["message"].value == "please come upstairs"


def test_skip_all_wildcard() -> None:
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "{message}"
    lists:
      message:
        wildcard: true
    skip_words:
      - "please"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # No skip words should be removed
    result = recognize("please come upstairs", intents)
    assert result is not None
    assert result.entities["message"].value == "please come upstairs"

    result = recognize("come upstairs please", intents)
    assert result is not None
    assert result.entities["message"].value == "come upstairs please"


def test_dont_skip_real_text() -> None:
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "I want to watch TV"
    skip_words:
      - "I want"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("I want to watch TV", intents)
    assert result is not None


def test_response_key() -> None:
    """Check response key in intent data"""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "this is a test"
            response: "test_response"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("this is a test", intents)
    assert result is not None
    assert result.response == "test_response"


def test_entity_text() -> None:
    """Ensure original text is returned as well as substituted list value"""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "run test {name} [now]"
              - "{name} test"
    lists:
      name:
        values:
          - in: "alpha "
            out: "A"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in ("run test alpha, now", "run test alpha!", "alpha test"):
        result = recognize(sentence, intents)
        assert result is not None, sentence
        assert result.entities["name"].value == "A"
        assert result.entities["name"].text_clean == "alpha"


def test_number_text() -> None:
    """Ensure original text is returned as well as substituted number"""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "set {percentage}[%] [now]"
              - "{percentage}[%] set"
    lists:
      percentage:
        range:
          from: 0
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in ("set 50% now", "set 50%", "50% set"):
        result = recognize(sentence, intents)
        assert result is not None, sentence
        assert result.entities["percentage"].value == 50
        assert result.entities["percentage"].text.strip() == "50"


def test_recognize_all() -> None:
    """Test recognize_all method for returning all matches."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent1:
        data:
          - sentences:
              - "run test"
      TestIntent2:
        data:
          - sentences:
              - "run test"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    results = list(recognize_all("run test", intents))
    assert len(results) == 2
    assert {result.intent.name for result in results} == {
        "TestIntent1",
        "TestIntent2",
    }


def test_ignore_whitespace() -> None:
    """Test option to ignore whitespace between CJK characters during matching."""
    yaml_text = """
    language: "zh-TW"
    settings:
      ignore_whitespace: true
    intents:
      TestIntent1:
        data:
          - sentences:
              - "打開[大]燈"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Whitespace between CJK characters is ignored, so all of these match a
    # template written without spaces.
    for sentence in ("打開燈", "打開大燈", "打 開 大 燈"):
        result = recognize(sentence, intents)
        assert result is not None, sentence


def test_skip_words_ignore_whitespace() -> None:
    """Test option to ignore whitespace with skip words during matching."""
    yaml_text = """
    language: "en"
    settings:
      ignore_whitespace: true
    intents:
      TestIntent1:
        data:
          - sentences:
              - "ad"
    skip_words:
      - "bc"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("abcd", intents)
    assert result is not None


def test_local_expansion_rules() -> None:
    """Test local expansion rules, defined at the intent level"""
    yaml_text = """
    language: "en"
    intents:
      GetSmokeState:
        data:
          - expansion_rules:
              verb: "(are|is)"
              subject: "[all] [the] light[s]"
              state: "on"
              location: "[in <area>]"
            sentences:
              - "<verb> <subject> <state> <location>"
              - "<verb> <subject> <location> <state>"
    expansion_rules:
      area: "[the] {area}"
    lists:
      area:
        values:
          - kitchen
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in (
        "are the lights on in the kitchen",
        "are the lights in the kitchen on",
    ):
        result = recognize(sentence, intents)
        assert result is not None, sentence
        assert result.intent.name == "GetSmokeState"


def test_local_slot_lists() -> None:
    """Test local slot lists, defined at the intent level"""
    yaml_text = """
    language: "en"
    intents:
      PlayTrackAtVolume:
        data:
          - sentences:
              - "play {track} at {volume}[%| percent] volume"
            lists:
              track:
                wildcard: true
    lists:
      volume:
        range:
          from: 1
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in ("play paint it black at 90% volume",):
        result = recognize(sentence, intents)
        assert result is not None, sentence
        assert result.intent.name == "PlayTrackAtVolume"
        track = result.entities.get("track")
        volume = result.entities.get("volume")
        assert isinstance(track, MatchEntity)
        assert track.value == "paint it black"
        assert isinstance(volume, MatchEntity)
        assert volume.value == 90


def test_unmatched_entity() -> None:
    """Test allow_unmatched_entities option to provide better feedback."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "set [all] {domain} in {area} to {percent}[%] now"
              - "set {area} {domain} to {percent}"
    lists:
      area:
        values:
          - kitchen
          - bedroom
      domain:
        values:
          - lights
      percent:
        range:
          type: percentage
          from: 0
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "set fans in living room to 101% now"

    # Should fail without unmatched entities enabled
    result = recognize(sentence, intents, allow_unmatched_entities=False)
    assert result is None, f"{sentence} should not match"

    # Should succeed now
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"domain", "area", "percent"}
    domain = result.unmatched_entities["domain"]
    assert isinstance(domain, UnmatchedTextEntity)
    assert domain.text == "fans "

    area = result.unmatched_entities["area"]
    assert isinstance(area, UnmatchedTextEntity)
    assert area.text == "living room "

    percent = result.unmatched_entities["percent"]
    assert isinstance(percent, UnmatchedRangeEntity)
    assert percent.value == 101

    sentence = "set all lights in kitchen to blah blah blah now"
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"percent"}

    percent = result.unmatched_entities["percent"]
    assert isinstance(percent, UnmatchedTextEntity)
    assert percent.text == "blah blah blah "

    # Test with unmatched entity at end of sentence
    sentence = "set kitchen lights to nothing"
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"percent"}

    percent = result.unmatched_entities["percent"]
    assert isinstance(percent, UnmatchedTextEntity)
    assert percent.text == "nothing"


def test_unmatched_range_only() -> None:
    """Test allow_unmatched_entities option with an out-of-range value only."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "set {domain} to {percent}[%]"
    lists:
      domain:
        values:
          - lights
      percent:
        range:
          type: percentage
          from: 0
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "set lights to 1001%"

    # Should fail without unmatched entities enabled
    result = recognize(sentence, intents, allow_unmatched_entities=False)
    assert result is None, f"{sentence} should not match"

    # Should succeed now
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"domain"}
    assert set(result.unmatched_entities.keys()) == {"percent"}

    domain = result.entities["domain"]
    assert domain.text == "lights"

    percent = result.unmatched_entities["percent"]
    assert isinstance(percent, UnmatchedRangeEntity)
    assert percent.value == 1001


def test_no_empty_unmatched_entity() -> None:
    """Test that unmatched entities are not empty."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "turn on {name}[ please]"
              - "illuminate all[ {area}] lights"
              - "activate {name} now"
    lists:
      name:
        values:
          - light
      area:
        values:
          - bedroom
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "turn on "
    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert not results, f"{sentence} should not match"

    # With optional word at end
    sentence = "turn on please"
    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert not results, f"{sentence} should not match"

    sentence = "illuminate all lights"
    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert results, f"{sentence} should match"
    assert len(results) == 1, "Only 1 result expected"
    assert not results[0].unmatched_entities, "No unmatched entities expected"

    sentence = "illuminate all kitchen lights"
    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert results, f"{sentence} should match"
    assert len(results) == 1, "Only 1 result expected"
    result = results[0]
    assert set(result.unmatched_entities.keys()) == {"area"}
    area = result.unmatched_entities["area"]
    assert isinstance(area, UnmatchedTextEntity)
    assert area.text == "kitchen "

    # With required word at end
    sentence = "activate now"
    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert not results, f"{sentence} should not match"


def test_unmatched_entity_context() -> None:
    """Test that unmatched entities work with requires/excludes context."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "open {name}"
            requires_context:
              domain: cover
    lists:
      name:
        values:
          - garage door
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "open garage door"

    # Should fail when unmatched entities aren't allowed
    result = recognize(sentence, intents, allow_unmatched_entities=False)
    assert result is None, f"{sentence} should not match"

    # Should succeed now with an unmatched domain entity
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"domain"}
    domain = result.unmatched_entities["domain"]
    assert isinstance(domain, UnmatchedTextEntity)
    assert domain.text == MISSING_ENTITY

    # Now both entities are unmatched
    sentence = "open back door"
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"domain", "name"}

    domain = result.unmatched_entities["domain"]
    assert isinstance(domain, UnmatchedTextEntity)
    assert domain.text == MISSING_ENTITY

    name = result.unmatched_entities["name"]
    assert isinstance(name, UnmatchedTextEntity)
    assert name.text == "back door"


def test_unmatched_slot_name() -> None:
    """Test that unmatched entities use slot name instead of list name."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "run {script_name:name}"
              - "execute script {script_number:number}"
    lists:
      script_name:
        values:
          - stealth mode
      script_number:
        range:
          from: 1
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "run missing name"
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"name"}

    sentence = "execute script wrong number"
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"number"}

    # Outside range
    sentence = "execute script 0"
    result = recognize(sentence, intents, allow_unmatched_entities=True)
    assert result is not None, f"{sentence} should match"
    assert set(result.unmatched_entities.keys()) == {"number"}


def test_unmatched_entity_stops_at_optional() -> None:
    """Test that unmatched entities do not cross optional text chunks."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "set {area} [to] brightness <brightness>"
              - "set {name} [to] brightness <brightness>"
    lists:
      name:
        values:
          - lamp
      area:
        values:
          - kitchen
      brightness_pct:
          range:
            type: percentage
            from: 0
            to: 100
    expansion_rules:
        brightness: "{brightness_pct}[%| percent]"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "set unknown thing to brightness 100%"

    # Should fail without unmatched entities enabled
    result = recognize(sentence, intents, allow_unmatched_entities=False)
    assert result is None, f"{sentence} should not match"

    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert len(results) == 4

    area_names: Set[str] = set()
    entity_names: Set[str] = set()

    for result in results:
        assert len(result.unmatched_entities) == 1
        area_entity = result.unmatched_entities.get("area")
        if area_entity is not None:
            assert isinstance(area_entity, UnmatchedTextEntity)
            area_names.add(area_entity.text)
        else:
            name_entity = result.unmatched_entities.get("name")
            assert name_entity is not None
            assert isinstance(name_entity, UnmatchedTextEntity)
            entity_names.add(name_entity.text)

    assert area_names == {"unknown thing ", "unknown thing to "}
    assert entity_names == {"unknown thing ", "unknown thing to "}


def test_unmatched_entities_dont_share_text() -> None:
    """Test that text only goes into one unmatched entity."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "set [the] brightness [of] {name} [to] <brightness>"
    lists:
      name:
        values:
          - lamp
      brightness_pct:
          range:
            type: percentage
            from: 0
            to: 100
    expansion_rules:
        brightness: "{brightness_pct}[%| percent]"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "set brightness of unknown thing to 100%"

    # Should fail without unmatched entities enabled
    result = recognize(sentence, intents, allow_unmatched_entities=False)
    assert result is None, f"{sentence} should not match"

    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert len(results) == 2

    possible_names: Set[str] = set()
    for result in results:
        assert len(result.unmatched_entities) == 1
        assert "name" in result.unmatched_entities
        name_entity = result.unmatched_entities["name"]
        assert isinstance(name_entity, UnmatchedTextEntity)
        possible_names.add(name_entity.text)

    assert possible_names == {"unknown thing ", "of unknown thing "}


def test_unmatched_entities_cant_skip_words() -> None:
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "[turn] {name} [to] on"
    lists:
      name:
        values:
          - lamp
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "turn on unknown thing"

    # Should fail without unmatched entities enabled
    result = recognize(sentence, intents, allow_unmatched_entities=False)
    assert result is None, f"{sentence} should not match"

    # Should also fail with unmatched entities enabled
    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert len(results) == 0


def test_unmatched_entities_text_chunks_matched() -> None:
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "[turn] on {name}"
              - "[turn] on {name} light"
    lists:
      name:
        values:
          - test
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "turn on unknown light"

    results = list(recognize_all(sentence, intents, allow_unmatched_entities=True))
    assert len(results) == 2

    # '[turn] on {name} light' should have more literal text matched
    result_1, result_2 = results
    assert result_1.intent_sentence is not None
    if result_1.intent_sentence.text == "[turn] on {name}":
        assert result_1.text_chunks_matched < result_2.text_chunks_matched
    else:
        assert result_2.text_chunks_matched < result_1.text_chunks_matched


def test_wildcard() -> None:
    """Test wildcard slot lists/entities."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "play {album} by {artist}[ please] now"
              - "start {album} by {artist}"
              - "begin {album} by artist {artist}"
    lists:
      album:
        wildcard: true
      artist:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Case should be kept
    sentence = "play The White Album by The Beatles please now"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist"}
    assert result.entities["album"].value == "The White Album"
    assert result.entities["album"].is_wildcard
    assert result.entities["album"].text_span == (5, 20)
    assert result.entities["artist"].value == "The Beatles"
    assert result.entities["artist"].is_wildcard
    assert result.entities["artist"].text_span == (24, 35)

    # Wildcards cannot be empty
    sentence = "play by please now"
    result = recognize(sentence, intents)
    assert result is None, f"{sentence} should not match"

    # Test without text at the end
    sentence = "start the white album by the beatles."
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist"}
    assert result.entities["album"].value == "the white album"
    assert result.entities["album"].is_wildcard
    assert result.entities["album"].text_span == (6, 21)
    assert result.entities["artist"].value == "the beatles"
    assert result.entities["artist"].is_wildcard
    assert result.entities["artist"].text_span == (25, 36)

    # Test use of next word in wildcard
    sentence = "play day by day by taken by trees now"
    results = list(recognize_all(sentence, intents))
    assert results, f"{sentence} should match"
    assert len(results) == 3  # 3 "by" words

    # Verify each combination of album/artist is present
    album_artist = {
        (result.entities["album"].value, result.entities["artist"].value)
        for result in results
    }
    assert album_artist == {
        ("day", "day by taken by trees"),
        ("day by day", "taken by trees"),
        ("day by day by taken", "trees"),
    }
    for result in results:
        assert result.entities["album"].is_wildcard
        assert result.entities["artist"].is_wildcard

    # Test use of next word at end of word in wildcard
    sentence = "play Moby by Moby please now"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist"}
    assert result.entities["album"].value == "Moby"
    assert result.entities["album"].is_wildcard
    assert result.entities["artist"].value == "Moby"
    assert result.entities["artist"].is_wildcard

    # Add "artist" word
    sentence = "begin day by day by artist taken by trees"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist"}
    assert result.entities["album"].value == "day by day"
    assert result.entities["album"].is_wildcard
    assert result.entities["artist"].value == "taken by trees"
    assert result.entities["artist"].is_wildcard


def test_wildcard_next_word_not_inside_word() -> None:
    """Test that later matches of the word after a wildcard keep the word boundary."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "{name} on"
    lists:
      name:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # The first "on" is a word but leaves text over; "on" inside "moon" must not be tried
    sentence = "who was the first person on the moon"
    assert recognize(sentence, intents) is None, f"{sentence} should not match"

    sentence = "the porch light on"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert result.entities["name"].value == "the porch light"

    # A later "on" that is a whole word is still found
    sentence = "carry on and on"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert result.entities["name"].value == "carry on and"


def test_wildcard_degenerate() -> None:
    """Test degenerate case for wildcards."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "play {album} by {artist}"
    lists:
      album:
        wildcard: true
      artist:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "play by by by by by"
    results = list(recognize_all(sentence, intents))
    assert results, f"{sentence} should match"
    assert len(results) == 3  # 3 valid splits

    # Verify each combination
    album_artist = {
        (result.entities["album"].value, result.entities["artist"].value)
        for result in results
    }
    assert album_artist == {
        ("by", "by by by"),
        ("by by", "by by"),
        ("by by by", "by"),
    }


def test_optional_wildcard() -> None:
    """Test optional wildcard slot list."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "play {album}[by {artist}]"
    lists:
      album:
        wildcard: true
      artist:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # With all wildcards
    sentence = "play the white album by the beatles"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist"}
    assert result.entities["album"].value == "the white album"
    assert result.entities["artist"].value == "the beatles"

    # Missing one wildcard
    sentence = "play the white album"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album"}
    assert result.entities["album"].value == "the white album"


def test_wildcard_slot_name() -> None:
    """Test wildcard uses slot instead of list name."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "run {script_name:name}"
    lists:
      script_name:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "run script 1"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"name"}
    assert result.entities["name"].value == "script 1"


def test_wildcard_ordering() -> None:
    """Test wildcard ordering by number of literal text chunks."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "play {album} by {artist}"
              - "play {album} by {artist} in {room}"
    lists:
      album:
        wildcard: true
      artist:
        wildcard: true
      room:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "play the white album by the beatles in the living room"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist", "room"}
    assert result.entities["album"].value == "the white album"
    assert result.entities["artist"].value == "the beatles"
    assert result.entities["room"].value == "the living room"

    # Check that the first sentence can still be used
    sentence = "play the white album by the beatles"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist"}
    assert result.entities["album"].value == "the white album"
    assert result.entities["artist"].value == "the beatles"


def test_wildcard_ordering_local_lists() -> None:
    """Test wildcard ordering when the wildcard lists are local to the intent data."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "play {album} by {artist}"
              - "play {album} by {artist} in {room}"
            lists:
              album:
                wildcard: true
              artist:
                wildcard: true
              room:
                wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    assert intents.intents["Test"].data[0].wildcard_list_names == {
        "album",
        "artist",
        "room",
    }

    sentence = "play the white album by the beatles in the living room"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"album", "artist", "room"}
    assert result.entities["album"].value == "the white album"
    assert result.entities["artist"].value == "the beatles"
    assert result.entities["room"].value == "the living room"


def test_local_list_replaces_wildcard_list() -> None:
    """Test that a local text list is not treated as the wildcard list it replaces."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "play {album}"
            lists:
              album:
                values:
                  - "abbey road"
    lists:
      album:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    assert not intents.intents["Test"].data[0].wildcard_list_names


def test_ordering_only_wildcards() -> None:
    """Test that re-ordering only affects wildcards."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "turn on {light} in {room}"
              - "turn on {light}"
    lists:
      light:
        values:
          - light
          - light in bedroom
      room:
        values:
          - bedroom
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "turn on light in bedroom"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"light", "room"}
    assert result.entities["light"].value == "light"
    assert result.entities["room"].value == "bedroom"


def test_wildcard_punctuation() -> None:
    """Test that wildcards do not include punctuation."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "is {name} in {zone}"
    lists:
      name:
        wildcard: true
      zone:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "is Alice in New York!?"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"name", "zone"}
    assert result.entities["name"].value == "Alice"
    assert result.entities["zone"].value == "New York"


def test_wildcard_inside_word() -> None:
    """Test wildcard inside of a word."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "ab{test}cd"
    lists:
      test:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "ab123cd"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"test"}
    assert result.entities["test"].value == "123"
    assert result.entities["test"].is_wildcard


def test_wildcard_outside_word() -> None:
    """Test wildcard outside of a word."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "ab{test} cd"
    lists:
      test:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "ab123 cd"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"test"}
    assert result.entities["test"].value == "123"
    assert result.entities["test"].is_wildcard

    sentence = "ab123cd"
    result = recognize(sentence, intents)
    assert result is None, f"{sentence} should not match"


def test_wildcard_outside_word_ignore_whitespace() -> None:
    """Test wildcard outside of a word when ignoring whitespace."""
    yaml_text = """
    language: "zh-TW"
    settings:
      ignore_whitespace: true
    intents:
      Test:
        data:
          - sentences:
              - "播放{search_query}"
    lists:
      search_query:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Whitespace *between* CJK characters is ignored on both sides.
    for sentence in ("播放五月天", "播放 五月天", "播放 五 月 天"):
        result = recognize(sentence, intents)
        assert result is not None, f"{sentence} should match"
        assert result.entities["search_query"].value == "五月天"

    # Whitespace inside a non-CJK value is preserved (issue #276): the setting
    # must not glue "Taylor Swift" into "TaylorSwift".
    result = recognize("播放 Taylor Swift", intents)
    assert result is not None
    entity = result.entities["search_query"]
    assert entity.value == "Taylor Swift"
    assert entity.text == "Taylor Swift"
    assert entity.text_clean == "Taylor Swift"


def test_entity_metadata() -> None:
    """Ensure metadata is returned for text slots"""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "run test {name} [now]"
              - "{name} test"
    lists:
      name:
        values:
          - in: "alpha "
            out: "A"
            metadata:
              is_alpha: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in ("run test alpha, now", "run test alpha!", "alpha test"):
        result = recognize(sentence, intents)
        assert result is not None, sentence
        assert result.entities["name"].value == "A"
        assert result.entities["name"].text_clean == "alpha"
        assert result.entities["name"].metadata == {"is_alpha": True}


def test_sentence_metadata() -> None:
    """Test that metadata attached to sentences is passed through to the result."""
    yaml_text = """
    language: "en"
    intents:
      Test:
        data:
          - sentences:
              - "this is a test"
            metadata:
              string_key: "test value"
              int_key: 1234
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "this is a test"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert result.intent_metadata is not None, "No metadata"
    assert result.intent_metadata == {"string_key": "test value", "int_key": 1234}


def test_digits_calc() -> None:
    """Test that metadata attached to sentences is passed through to the result."""
    yaml_text = """
    language: "en"
    intents:
      Calculate:
        data:
          - sentences:
              - "calc[ulate] {x} {operator} {y}"
    lists:
      operator:
        values:
          - in: "(+|plus)"
            out: "+"
      x:
        range:
          from: 0
          to: 100
          digits: true
          words: true
      y:
        range:
          from: 0
          to: 100
          digits: true
          words: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "calc 1 + 2"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert result.entities.keys() == {"x", "operator", "y"}
    assert result.entities["x"].value == 1
    assert result.entities["operator"].value == "+"
    assert result.entities["y"].value == 2

    sentence = "calc 1 plus two"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert result.entities.keys() == {"x", "operator", "y"}
    assert result.entities["x"].value == 1
    assert result.entities["operator"].value == "+"
    assert result.entities["y"].value == 2


def test_range_params_calc() -> None:
    """Test that params attached to RangeSlotList affect the parsing."""
    yaml_text = """
    language: "en"
    intents:
      Calculate:
        data:
          - sentences:
              - "calc[ulate] {x} {operator} {y}"
    lists:
      operator:
        values:
          - in: "(+|plus)"
            out: "+"
      x:
        range:
          from: 0
          to: 100
          digits: false
          words: true
      y:
        range:
          from: 0
          to: 100
          digits: true
          words: false
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # x can't have digits
    sentence = "calc 1 + 2"
    result = recognize(sentence, intents)
    assert result is None, f"{sentence} should not match"

    # y can't have words
    sentence = "calc one plus two"
    result = recognize(sentence, intents)
    assert result is None, f"{sentence} should not match"

    sentence = "calc one + 2"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert result.entities.keys() == {"x", "operator", "y"}
    assert result.entities["x"].value == 1
    assert result.entities["operator"].value == "+"
    assert result.entities["y"].value == 2


def test_range_rule_sets_calc() -> None:
    """Test that params attached to RangeSlotList affect the parsing."""
    # https://github.com/rhasspy/unicode-rbnf/blob/master/unicode_rbnf/engine.py#L13
    yaml_text = """
    language: "en"
    intents:
      Calculate:
        data:
          - sentences:
              - "calc[ulate] {x} {operator} {y}"
    lists:
      operator:
        values:
          - in: "(+|plus)"
            out: "+"
      x:
        range:
          from: 0
          to: 3000
          digits: true
          words: true
      y:
        range:
          from: 0
          to: 3000
          digits: true
          words: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentence = "calc one thousand nine hundred ninety-nine + 23"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert result.entities.keys() == {"x", "operator", "y"}
    assert result.entities["x"].value == 1999
    assert result.entities["operator"].value == "+"
    assert result.entities["y"].value == 23

    sentence = "calc 23 + nineteen ninety-nine"
    result = recognize(sentence, intents)
    assert result is None, f"{sentence} should not match"


# pylint: disable=redefined-outer-name
def test_context_dict(intents, slot_lists):
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "test sentence"
            requires_context:
              slot1:
                value: value1
                slot: true
            excludes_context:
              slot2: value2
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    slot1 = {"value": "value1", "text": "Value One"}

    # Try includes context
    result = recognize(
        "test sentence",
        intents,
        slot_lists=slot_lists,
        intent_context={"slot1": slot1},
    )
    assert result is not None
    assert result.context.keys() == {"slot1"}
    assert result.context["slot1"] == slot1
    assert result.entities.keys() == {"slot1"}
    assert result.entities["slot1"].value == "value1"
    assert result.entities["slot1"].text == "Value One"

    # Try excludes context
    result = recognize(
        "test sentence",
        intents,
        slot_lists=slot_lists,
        intent_context={"slot1": slot1, "slot2": {"value": "value2"}},
    )
    assert result is None


# pylint: disable=redefined-outer-name
def test_range_multiplier(intents, slot_lists):
    yaml_text = """
    language: "en"
    intents:
      SetVolume:
        data:
          - sentences:
              - "set volume to {volume_level}"
    lists:
      volume_level:
        range:
          from: 0
          to: 100
          multiplier: 0.01
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("set volume to 50", intents)
    assert result is not None
    assert result.entities.keys() == {"volume_level"}
    assert result.entities["volume_level"].value == 0.5
    assert result.entities["volume_level"].text == "50"


@pytest.mark.parametrize("number", ["thirty", "30"])
@pytest.mark.parametrize("down_first", [False, True], ids=["set-first", "down-first"])
def test_ranges_with_different_multipliers(
    number: str, down_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each command must use its own multiplier regardless of recognition order."""
    # Start each order with a cold cache, then share it across the two commands.
    monkeypatch.setitem(_RANGE_TRIE_CACHE, "en", {})
    yaml_text = """
    language: en
    intents:
      SetVolume:
        data:
          - sentences: ["set volume to {volume}"]
      StepVolume:
        data:
          - sentences: ["turn it down by {volume_step_down}"]
    lists:
      volume:
        range: {from: 0, to: 100}
      volume_step_down:
        range: {from: 0, to: 100, multiplier: -1}
    """
    intents = Intents.from_yaml(io.StringIO(yaml_text))
    commands = [
        (f"set volume to {number}", "volume", 30),
        (f"turn it down by {number}", "volume_step_down", -30),
    ]
    if down_first:
        commands.reverse()

    for sentence, slot, expected in commands:
        result = recognize(sentence, intents)
        assert result is not None
        assert result.entities[slot].value == expected


def test_recognize_best():
    yaml_text = """
    language: "en"
    intents:
      TurnOn:
        data:
          - sentences:
              - "{anything} lamp"
            metadata:
              best_key: "best value"
          - sentences:
              - "turn on {area} lamp"
              - "turn on {name}"
    lists:
      area:
        values:
          - bedroom
      name:
        values:
          - bedroom lamp
      anything:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Should match the sentence with the wildcard slot because it's listed first.
    result = recognize("turn on bedroom lamp", intents)  # not best
    assert result is not None
    assert result.entities.keys() == {"anything"}

    # Should match the sentence with the wildcard slot because of its metadata.
    result = recognize_best(
        "turn on bedroom lamp", intents, best_metadata_key="best_key"
    )
    assert result is not None
    assert result.entities.keys() == {"anything"}

    # Should match the sentence with the "area" slot because it has the most
    # literal text matched.
    result = recognize_best("turn on bedroom lamp", intents)
    assert result is not None
    assert result.entities.keys() == {"area"}

    # Should match the sentence with the "name" slot because it's a priority
    result = recognize_best("turn on bedroom lamp", intents, best_slot_name="name")
    assert result is not None
    assert result.entities.keys() == {"name"}
    assert result.entities["name"].value == "bedroom lamp"


def test_recognize_ranked():
    yaml_text = """
    language: "en"
    intents:
      TurnOn:
        data:
          - sentences:
              - "{anything} lamp"
            metadata:
              best_key: "best value"
          - sentences:
              - "turn on {area} lamp"
              - "turn on {area} {name}"
              - "turn on {name}"
    lists:
      area:
        values:
          - bedroom
      name:
        values:
          - bedroom lamp
          - lamp
      anything:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    def summarize(results):
        return [
            {name: entity.text for name, entity in result.entities.items()}
            for result in results
        ]

    # Fewer wildcards and more literal text first
    results = recognize_ranked("turn on bedroom lamp", intents)
    assert summarize(results) == [
        {"area": "bedroom"},
        {"area": "bedroom", "name": "lamp"},
        {"name": "bedroom lamp"},
        {"anything": "turn on bedroom"},
    ]

    # Results with the slot first, longest slot text first, then the rest
    results = recognize_ranked("turn on bedroom lamp", intents, best_slot_name="name")
    assert summarize(results) == [
        {"name": "bedroom lamp"},
        {"area": "bedroom", "name": "lamp"},
        {"area": "bedroom"},
        {"anything": "turn on bedroom"},
    ]

    # Results with the metadata key first
    results = recognize_ranked(
        "turn on bedroom lamp",
        intents,
        best_metadata_key="best_key",
        best_slot_name="name",
    )
    assert summarize(results) == [
        {"anything": "turn on bedroom"},
        {"name": "bedroom lamp"},
        {"area": "bedroom", "name": "lamp"},
        {"area": "bedroom"},
    ]

    # recognize_best is the first ranked result
    for kwargs in ({}, {"best_slot_name": "name"}, {"best_metadata_key": "best_key"}):
        best = recognize_best("turn on bedroom lamp", intents, **kwargs)
        assert best is not None
        assert best == recognize_ranked("turn on bedroom lamp", intents, **kwargs)[0]

    assert not recognize_ranked("turn on the fan", intents)
    assert recognize_best("turn on the fan", intents) is None


def test_regex_branching():
    yaml_text = """
    language: "en"
    intents:
      TurnOn:
        data:
          - sentences:
              - "turn on ({area} {name}|{name})"
    lists:
      area:
        values:
          - bedroom
      name:
        values:
          - bedroom lamp
          - lamp
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    results = list(recognize_all("turn on bedroom lamp", intents))
    assert len(results) == 2


def test_commas_dont_change() -> None:
    """Ensure commas don't change the interpretation of a sentence."""
    yaml_text = """
    language: "en"
    intents:
      TurnOn:
        data:
          - sentences:
              - "turn on [the] {name}"
              - "turn on [the] {area} lights"
    lists:
      name:
        values:
          - lamp
      area:
        values:
          - living room
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in (
        "turn on the living room lights",
        "turn, on the, living room lights",
        "turn on, the living room lights",
        "turn on the, living room lights",
        "turn on the living room, lights",
    ):
        result = recognize(sentence, intents)
        assert result is not None, sentence
        assert result.entities.keys() == {"area"}


def test_wildcard_then_other_stuff() -> None:
    """Test wildcard followed by expansion rule and list."""
    yaml_text = """
    language: "en"
    intents:
      SetTimer:
        data:
          - sentences:
              - "set timer {timer_name:name} <timer_duration>"
              - "set timer {timer_name:name} {timer_state:state} [now]"
      AddItem:
        data:
          - sentences:
              - "add {item} [to [my]] {todo_list}"
    lists:
      timer_name:
        wildcard: true
      item:
        wildcard: true
      minutes:
        range:
          from: 1
          to: 59
      timer_state:
        values:
          - "on"
          - "off"
      todo_list:
        values:
          - "shopping list"
    expansion_rules:
      timer_duration: "{minutes} minute[s]"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Check ranges
    for sentence in ("set timer pizza 5 minutes", "set timer pizza five minutes"):
        result = recognize(sentence, intents)
        assert result is not None, f"{sentence} should match"
        assert set(result.entities.keys()) == {"name", "minutes"}
        assert result.entities["name"].text == "pizza"
        assert result.entities["name"].value == "pizza"
        assert result.entities["minutes"].text.strip() in {"5", "five"}
        assert result.entities["minutes"].value == 5

    # Check value list
    sentence = "set timer a big long name on now"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"name", "state"}
    assert result.entities["name"].text == "a big long name"
    assert result.entities["name"].value == "a big long name"
    assert result.entities["state"].text == "on"
    assert result.entities["state"].value == "on"

    sentence = "add apples to my shopping list"
    result = recognize(sentence, intents)
    assert result is not None, f"{sentence} should match"
    assert set(result.entities.keys()) == {"item", "todo_list"}
    assert result.entities["item"].text == "apples"
    assert result.entities["item"].value == "apples"
    assert result.entities["todo_list"].text == "shopping list"
    assert result.entities["todo_list"].value == "shopping list"


def test_range_list_with_one_number() -> None:
    """Test a range list with the same start/stop value."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "test {value}"
    lists:
      value:
        range:
          from: 1
          to: 1
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Check ranges
    assert recognize("test 1", intents)
    assert not recognize("test 2", intents)


def test_range_list_with_halves() -> None:
    """Test a range list with fractions (1/2)."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "test {value}"
    lists:
      value:
        range:
          from: 1
          to: 2
          fractions: halves
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    assert recognize("test 1", intents)
    result = recognize("test 1.5", intents)
    assert result is not None
    value = result.entities.get("value")
    assert value is not None
    assert value.value == 1.5
    assert value.text == "1.5"
    assert value.text_clean == "1.5"

    result = recognize("test one point five", intents, language="en")
    assert result is not None
    value = result.entities.get("value")
    assert value is not None
    assert value.value == 1.5
    assert value.text == "one point five"
    assert value.text_clean == "one point five"

    result = recognize("test 2.0", intents)
    assert result is not None
    value = result.entities.get("value")
    assert value is not None
    assert value.value == 2
    assert value.text == "2.0"
    assert value.text_clean == "2.0"

    result = recognize("test 2.5", intents)
    assert result is not None
    value = result.entities.get("value")
    assert value is not None
    assert value.value == 2.5
    assert value.text == "2.5"
    assert value.text_clean == "2.5"

    # Only halves
    assert not recognize("test 2.1", intents)

    # Comma separator
    result = recognize("test 2,5", intents)
    assert result is not None
    value = result.entities.get("value")
    assert value is not None
    assert value.value == 2.5
    assert value.text == "2,5"
    assert value.text_clean == "2,5"


def test_range_list_with_tenths() -> None:
    """Test a range list with fractions (1/10)."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "test {value}"
    lists:
      value:
        range:
          from: 1
          to: 2
          fractions: tenths
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    assert recognize("test 1", intents)
    assert recognize("test 2", intents)

    for integer in range(1, 3):
        for tenth in range(1, 10):
            value_str = f"{integer}.{tenth}"
            result = recognize(f"test {value_str}", intents)
            assert result is not None
            value = result.entities.get("value")
            assert value is not None
            assert value.value == float(value_str)
            assert value.text == value_str
            assert value.text_clean == value_str

    result = recognize("test one point one", intents, language="en")
    assert result is not None
    value = result.entities.get("value")
    assert value is not None
    assert value.value == 1.1
    assert value.text == "one point one"

    result = recognize("test two point six", intents, language="en")
    assert result is not None
    value = result.entities.get("value")
    assert value is not None
    assert value.value == 2.6
    assert value.text == "two point six"

    # Only tenths
    assert not recognize("test 2.12", intents)


def test_range_lists_separated_by_punctuation() -> None:
    """Test range lists separated by punctuation."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "test {value1}.{value2}"
    lists:
      value1:
        range:
          from: 0
          to: 1
      value2:
        range:
          from: 0
          to: 2
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("test 1.2", intents)
    assert result is not None

    value1 = result.entities.get("value1")
    assert value1 is not None
    assert value1.value == 1

    value2 = result.entities.get("value2")
    assert value2 is not None
    assert value2.value == 2


def test_range_lists_separated_by_punctuation_with_wildcard() -> None:
    """Test range lists separated by punctuation preceeded by a wildcard."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "test {anything} {value1}.{value2}"
    lists:
      anything:
        wildcard: true
      value1:
        range:
          from: 0
          to: 1
      value2:
        range:
          from: 0
          to: 2
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("test for the big 1.2", intents)
    assert result is not None

    anything = result.entities.get("anything")
    assert anything is not None
    assert anything.value == "for the big"

    value1 = result.entities.get("value1")
    assert value1 is not None
    assert value1.value == 1

    value2 = result.entities.get("value2")
    assert value2 is not None
    assert value2.value == 2


def test_list_value_in_no_out() -> None:
    """Test list values with "in" but no "out"."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "test {value1}"
          - sentences:
              - "also test {value2}"
            lists:
              value2:
                values:
                  - g[h]i
                  - j[k]l
    lists:
      value1:
        values:
          - a[b]c
          - in: d[e]f
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for value in ("abc", "ac", "def", "df"):
        result = recognize(f"test {value}", intents)
        assert result is not None, value
        assert "value1" in result.entities
        assert result.entities["value1"].value == value

    for value in ("ghi", "gi", "jkl", "jl"):
        result = recognize(f"also test {value}", intents)
        assert result is not None, value
        assert "value2" in result.entities
        assert result.entities["value2"].value == value


def test_captures() -> None:
    """Test captures for response only."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "open windows {preposition:@preposition} the {area}"
              - "close windows {@preposition} the {area}"
    lists:
      preposition:
        values:
          - "in"
          - "on"
      area:
        values:
          - kitchen
          - deck
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("open windows in the kitchen", intents)
    assert result is not None

    # area is an entity
    assert result.entities.keys() == {"area"}

    # preposition is a capture
    assert result.captures.keys() == {"preposition"}
    prep = result.captures["preposition"]
    assert prep.name == "preposition"
    assert prep.text == "in"

    assert len(result.captures_list) == 1
    assert result.captures_list[0] == prep

    # Test compact syntax
    result = recognize("close windows on the deck", intents)
    assert result is not None

    assert result.entities.keys() == {"area"}
    assert result.captures.keys() == {"preposition"}
    assert result.captures["preposition"].text == "on"


def test_number_language_with_region() -> None:
    """Test that the number language can contain a region."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "set volume to {volume}"
    lists:
      volume:
        range:
          from: 0
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Use language with region (US)
    result = recognize("set volume to fifty", intents, language="en-US")
    assert result is not None

    assert result.entities.keys() == {"volume"}
    assert result.entities["volume"].value == 50


def test_number_word_casing() -> None:
    """Test that a number word's case can vary."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "set volume to {volume}"
    lists:
      volume:
        range:
          from: 0
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for number_word in ("fifty", "FIFTY", "Fifty", "fifTy"):
        result = recognize(f"set volume to {number_word}", intents, language="en-US")
        assert result is not None, number_word
        assert result.entities.keys() == {"volume"}
        assert result.entities["volume"].value == 50


def test_number_word_turkish_i() -> None:
    """Test number words written with any of I, i, dotless ı and dotted İ.

    re.IGNORECASE treats these as one letter, so the number word lookup must
    too. "İ" lower cases to two characters, so it must also not shift where a
    number that comes after it is found.
    """
    yaml_text = """
    language: "tr"
    intents:
      StartTimer:
        data:
          - sentences:
              - "{minutes} dakika"
      StartNamedTimer:
        data:
          - sentences:
              - "{name} {minutes} dakika"
    lists:
      minutes:
        range:
          from: 1
          to: 10
      name:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # "iki" (2) is written with a dotted i, "altı" (6) with a dotless ı
    for number_word, number_value in (("iki", 2), ("altı", 6)):
        for letter in ("I", "i", "\u0131", "\u0130"):
            spoken = number_word.replace("i", letter).replace("\u0131", letter)

            text = f"{spoken} dakika"
            result = recognize(text, intents)
            assert result is not None, text
            assert result.intent.name == "StartTimer", text
            assert result.entities["minutes"].value == number_value, text
            assert result.entities["minutes"].text_span == (0, len(spoken)), text

            text = f"İstanbul {spoken} dakika"
            result = recognize(text, intents)
            assert result is not None, text
            assert result.intent.name == "StartNamedTimer", text
            assert result.entities["name"].value == "İstanbul", text
            assert result.entities["minutes"].value == number_value, text
            assert result.entities["minutes"].text_span == (9, 9 + len(spoken)), text


def test_number_word_german_eszett() -> None:
    """Test German number words written with "ß" or the "ss" substitute.

    unicode-rbnf spells German thirty as "dreißig", but "ss" is the standard
    substitute for "ß" (and the only spelling used in Switzerland), so a speaker
    may well say "dreissig". The number word lookup folds case with str.lower to
    keep match positions aligned, which leaves "ß" alone, so the "ss" spelling
    must be indexed separately. The "ß" spelling must keep working, and the span
    of a slot that follows the number must stay aligned either way.
    """
    yaml_text = """
    language: "de"
    intents:
      SetBrightness:
        data:
          - sentences:
              - "{brightness} prozent"
    lists:
      brightness:
        range:
          from: 0
          to: 100
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # 30 is "dreißig", 32 is "zweiunddreißig" -- both contain "ß".
    for number_word, number_value in (("dreißig", 30), ("zweiunddreißig", 32)):
        for spoken in (number_word, number_word.replace("ß", "ss")):
            text = f"{spoken} prozent"
            result = recognize(text, intents)
            assert result is not None, text
            assert result.entities["brightness"].value == number_value, text
            assert result.entities["brightness"].text_span == (0, len(spoken)), text


def test_number_word_german_optional_one() -> None:
    """Test German number words without the leading "ein" ("hundert")."""
    yaml_text = """
    language: "de"
    intents:
      SetBrightness:
        data:
          - sentences:
              - "stelle {area} auf {brightness} prozent"
      SetNumber:
        data:
          - sentences:
              - "setze {area} auf {number}"
              - "setze {area} auf {large_number:number} lux"
    lists:
      area:
        values:
          - küche
      brightness:
        range:
          from: 0
          to: 100
      number:
        range:
          from: -100
          to: 1100
          step: 10
      large_number:
        range:
          from: 1000
          to: 101000
          step: 1000
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for number_word in ("einhundert", "hundert", "Hundert"):
        text = f"stelle küche auf {number_word} prozent"
        result = recognize(text, intents, language="de-DE")
        assert result is not None, text
        brightness = result.entities["brightness"]
        assert brightness.value == 100, text
        assert brightness.text_span == (17, 17 + len(number_word)), text

    for number_word, number_value in (
        ("minus hundert", -100),
        ("hundertzwanzig", 120),
        ("hundertdreißig", 130),
        ("hundertdreissig", 130),
        ("zweihundert", 200),
        ("tausend", 1000),
        ("tausendeinhundert", 1100),
        ("einundzwanzigtausend lux", 21000),
        ("hunderttausend lux", 100000),
        ("hunderteintausend lux", 101000),
    ):
        text = f"setze küche auf {number_word}"
        results = list(recognize_all(text, intents))
        assert [r.entities["number"].value for r in results] == [number_value], text


def test_text_spans_after_number_word() -> None:
    """Test that text spans of slots after a range number word stay aligned.

    The number word is consumed by matching it as a text chunk, so the span of
    every later slot must line up the same way it does after digits.
    """
    yaml_text = """
    language: "en"
    intents:
      SetBrightness:
        data:
          - sentences:
              - "set {brightness} percent in {area}"
      StartTimer:
        data:
          - sentences:
              - "timer {minutes} minutes named {name}"
              - "add {name} for {minutes} minutes in {area}"
    lists:
      brightness:
        range:
          from: 0
          to: 100
      minutes:
        range:
          from: 1
          to: 100
      name:
        wildcard: true
      area:
        values:
          - kitchen
          - living room
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for number in ("30", "thirty"):
        for template in (
            "set {number} percent in kitchen",
            "timer {number} minutes named pizza",
            "add pizza for {number} minutes in living room",
        ):
            text = template.format(number=number)
            result = recognize(text, intents)
            assert result is not None, text

            for entity in result.entities.values():
                assert entity.text_span is not None, text
                start, end = entity.text_span
                assert text[start:end] == entity.text, (text, entity.name)


def test_wildcard_text_spans() -> None:
    """Test that text spans accurately capture wildcards."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "play [the] {search_query}"
              - "play [the] {search_query} {media_class}"
    lists:
      search_query:
        wildcard: true
      media_class:
        values:
          - movie
          - artist
          - album
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("play the Inception movie", intents)
    assert result is not None
    assert result.entities.keys() == {"search_query", "media_class"}
    assert result.entities["search_query"].text == "Inception"
    assert result.entities["search_query"].text_span == (9, 18)

    assert result.entities["media_class"].text == "movie"
    assert result.entities["media_class"].text_span == (19, 24)


def test_text_spans_after_range_numbers() -> None:
    """Text spans of slots that follow a range number must stay aligned.

    A range number match leaves a leading space before the next chunk; that
    space must be counted in text_index, otherwise every following slot's span
    drifts left by one per preceding number.
    """
    yaml_text = """
    language: "en"
    intents:
      SetTimer:
        data:
          - sentences:
              - "{minutes} minutes {seconds} seconds timer named {name}"
    lists:
      minutes:
        range:
          from: 0
          to: 100
      seconds:
        range:
          from: 0
          to: 100
      name:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    text = "5 minutes 30 seconds timer named pizza"
    result = recognize(text, intents)
    assert result is not None
    assert result.entities.keys() == {"minutes", "seconds", "name"}

    for slot_name, expected in (
        ("minutes", "5"),
        ("seconds", "30"),
        ("name", "pizza"),
    ):
        entity = result.entities[slot_name]
        span = entity.text_span
        assert span is not None
        # The span must point at exactly the matched text in the original.
        assert text[span[0] : span[1]] == expected, slot_name
        assert entity.text == expected


def test_inline_range_lists() -> None:
    """Test that inline range lists word ({N..M:slot})."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "set brightness to {0..100:brightness}"
              - "set position to {0..100:position}"
              - "start timer for {10..100,10:seconds} seconds"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    result = recognize("set brightness to 50", intents)
    assert result is not None
    assert result.entities.keys() == {"brightness"}
    assert result.entities["brightness"].value == 50

    result = recognize("set position to 25", intents)
    assert result is not None
    assert result.entities.keys() == {"position"}
    assert result.entities["position"].value == 25

    # Check step
    assert recognize("start timer for 10 seconds", intents) is not None
    assert recognize("start timer for 11 seconds", intents) is None

    # Range list is only created during matching
    assert not intents.slot_lists


def test_range_like_list_name_is_missing_list() -> None:
    """Test that a list name that only looks like a range is a missing list.

    The inline range delimiter is a literal "..", so {12345:code} must not be
    read as the range 12..5.
    """
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "enter code {12345:code}"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    with pytest.raises(MissingListError):
        recognize("enter code 1", intents)


def test_required_fragment_prefilter_is_sound() -> None:
    """Templates must not be skipped by the prefilter when they can still match.

    Each case here defeated the old regex-based prefilter, which compiled a
    pattern per template and dropped any template whose pattern did not match.
    """
    # Everything is optional, so there is no literal to require.
    yaml_text = """
    language: "en"
    lists:
      name:
        values:
          - "kitchen light"
    intents:
      TestIntent:
        data:
          - sentences:
              - "[turn] [on] {name}"
    """
    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    assert recognize("kitchen light", intents) is not None

    # Optional space between literals ("uit[ ]schakelen"), as used by nl/de.
    yaml_text = """
    language: "en"
    lists:
      name:
        values:
          - "lamp"
    intents:
      TestIntent:
        data:
          - sentences:
              - "{name} uit[ ]schakelen"
    """
    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in ("lamp uitschakelen", "lamp uit schakelen"):
        assert recognize(sentence, intents) is not None, sentence

    # The matcher breaks "-"/"_" apart, so a hyphenated input still matches a
    # template written with a space. A decoy template keeps any
    # "nothing matched, try everything" fallback from hiding a mistake.
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "turn on the living room light"
      DecoyIntent:
        data:
          - sentences:
              - "turn on the living-room light [now]"
    """
    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence in ("turn on the living-room light", "turn on the living_room light"):
        intent_names = {r.intent.name for r in recognize_all(sentence, intents)}
        assert "TestIntent" in intent_names, sentence

    # A skip word can be a real part of a template.
    yaml_text = """
    language: "en"
    skip_words:
      - "i want"
    intents:
      TestIntent:
        data:
          - sentences:
              - "i want to watch tv"
      DecoyIntent:
        data:
          - sentences:
              - "to watch tv"
    """
    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    intent_names = {r.intent.name for r in recognize_all("i want to watch tv", intents)}
    assert "TestIntent" in intent_names


def test_required_fragment_prefilter_rejects() -> None:
    """The prefilter must still skip templates that cannot match."""
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "(open|close) the door"
    """
    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    assert recognize("open the door", intents) is not None
    assert recognize("close the door", intents) is not None
    assert recognize("smash the door", intents) is None


def test_range_multi_digit_after_wildcard() -> None:
    """A multi-digit number after an open wildcard must not be truncated."""
    yaml_text = """
    language: "en"
    lists:
      query:
        wildcard: true
      num:
        range:
          from: 1
          to: 500
          words: false
    intents:
      TestIntent:
        data:
          - sentences:
              - "play {query} {num}"
    """
    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for sentence, number in (
        ("play song 7", 7),
        ("play song 42", 42),
        ("play song 137", 137),
    ):
        result = recognize(sentence, intents)
        assert result is not None, sentence
        assert result.entities["num"].value == number, sentence
        assert result.entities["query"].value == "song", sentence


def test_wildcard_not_corrupted_by_number_words() -> None:
    """An open wildcard must not accumulate text from other number candidates."""
    yaml_text = """
    language: "en"
    lists:
      query:
        wildcard: true
      num:
        range:
          from: 1
          to: 10
          digits: false
    intents:
      TestIntent:
        data:
          - sentences:
              - "play {query} {num}"
    """
    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # "one" and "two" are also number words, so the trie yields several
    # candidates and the wildcard is visited more than once.
    result = recognize("play one two three", intents)
    assert result is not None
    assert result.entities["num"].value == 3
    assert result.entities["query"].value == "one two"

    result = recognize("play one two three four", intents)
    assert result is not None
    assert result.entities["num"].value == 4
    assert result.entities["query"].value == "one two three"


def test_text_spans_index_original_text() -> None:
    """text_span must delimit the region of the original text it came from.

    Matching runs on text that has had punctuation and skip words removed and
    whitespace collapsed, so spans have to be mapped back. The slice equals
    entity.text except where normalization rewrote characters inside it (a
    collapsed whitespace run, a typographic apostrophe).
    """
    yaml_text = """
    language: "en"
    skip_words:
      - "please"
      - "the"
    lists:
      album:
        wildcard: true
      brightness:
        range:
          from: 0
          to: 100
      name:
        values:
          - "kitchen light"
          - "A.C."
    intents:
      Play:
        data:
          - sentences:
              - "play {album}"
      Bright:
        data:
          - sentences:
              - "set {name} to {brightness} percent"
      Turn:
        data:
          - sentences:
              - "turn on {name}"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    sentences = [
        "turn on kitchen light",
        "turn on the kitchen light",
        "please turn on the kitchen light",
        "Turn on KITCHEN LIGHT!",
        "turn on A.C.",
        "set kitchen light to 42 percent",
        "set the kitchen light to 7 percent",
        "play the white album",
        "  play the white album, please  ",
        "turn on kitchen-light",
    ]

    checked = 0
    for sentence in sentences:
        for result in recognize_all(sentence, intents):
            for entity in result.entities_list:
                if entity.text_span is None:
                    continue

                start, end = entity.text_span
                assert 0 <= start <= end <= len(sentence), (sentence, entity.name)

                # Normalizing the slice the same way the matcher normalizes
                # input must reproduce entity.text exactly. The raw slice can
                # still differ (a collapsed whitespace run, a stripped comma),
                # because the span delimits the *source* of the entity.
                sliced = sentence[start:end]
                assert (
                    normalize_for_matching(sliced).text.lower()
                    == entity.text.strip().lower()
                ), (sentence, entity.name, sliced, entity.text)
                checked += 1

    assert checked > 0


def test_empty_slot_list_value_never_matches() -> None:
    """A slot list value with no text must not match.

    An empty value matches at any position without consuming text, yielding an
    entity with an empty value. Lists built from user data (entity aliases, for
    example) can easily contain one.
    """
    yaml_text = """
    language: "en"
    intents:
      TestIntent:
        data:
          - sentences:
              - "turn on {name}"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    slot_lists: Dict[str, SlotList] = {
        "name": TextSlotList.from_tuples(
            [("", "empty"), ("  ", "whitespace"), ("kitchen light", "light.kitchen")],
            allow_template=False,
        )
    }

    results = list(
        recognize_all("turn on kitchen light", intents, slot_lists=slot_lists)
    )
    assert len(results) == 1
    assert results[0].entities["name"].value == "light.kitchen"

    # The empty values must not let an otherwise-unmatched sentence through.
    assert recognize("turn on ", intents, slot_lists=slot_lists) is None
    assert recognize("turn on bedroom lamp", intents, slot_lists=slot_lists) is None


def test_turkish_i_template_prefilter() -> None:
    """The template prefilter must fold the Turkish I like re.IGNORECASE does.

    Otherwise a template is skipped before matching whenever the input writes
    the letter in a different case from the template, e.g. in sentence case.
    """
    yaml_text = """
    language: "tr"
    intents:
      TestIntent:
        data:
          - sentences:
              - "ışıkları aç"
              - "ikinci kat aç"
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for text in (
        "ışıkları aç",
        "Işıkları aç",
        "IŞIKLARI AÇ",
        "ikinci kat aç",
        "İkinci kat aç",
    ):
        assert recognize(text, intents) is not None, text


def test_required_keywords_ignore_case() -> None:
    """Required keywords are compared without case, like the rest of matching."""
    yaml_text = """
    language: "en"
    intents:
      TurnOn:
        data:
          - sentences:
              - "turn on {name}"
            required_keywords:
              - "light"
          - sentences:
              - "switch on {name}"
            required_keywords:
              - "Lamp"
    lists:
      name:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    # Input case varies
    for text in ("turn on light", "Turn on Light", "TURN ON LIGHT"):
        result = recognize(text, intents)
        assert result is not None, text
        assert result.entities["name"].value == text.split()[-1], text

    # Keyword case varies
    for text in ("switch on lamp", "Switch on LAMP"):
        result = recognize(text, intents)
        assert result is not None, text
        assert result.entities["name"].value == text.split()[-1], text

    # Keywords are still required
    assert recognize("turn on lamp", intents) is None
    assert recognize("switch on light", intents) is None


def test_required_keywords_turkish_i() -> None:
    """Required keywords fold the Turkish I like re.IGNORECASE does."""
    yaml_text = """
    language: "tr"
    intents:
      TurnOn:
        data:
          - sentences:
              - "{name} aç"
            required_keywords:
              - "ışık"
              - "İkinci"
    lists:
      name:
        wildcard: true
    """

    with io.StringIO(yaml_text) as test_file:
        intents = Intents.from_yaml(test_file)

    for text in (
        # Dotless ı in the keyword
        "ışık aç",
        "Işık aç",
        "IŞIK AÇ",
        # Dotted İ in the keyword
        "ikinci kat aç",
        "İkinci kat aç",
        "İKİNCİ KAT AÇ",
    ):
        assert recognize(text, intents) is not None, text

    assert recognize("kapı aç", intents) is None
