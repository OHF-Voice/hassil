from unittest.mock import ANY

import pytest

from hassil.expression import (
    Alternative,
    ListReference,
    Permutation,
    RuleReference,
    Sentence,
    Sequence,
    TextChunk,
)
from hassil.parse_expression import parse_expression, parse_sentence
from hassil.parser import ParseError, next_chunk

# -----------------------------------------------------------------------------


def test_word():
    assert parse_expression(next_chunk("test")) == t(text="test")


def test_sequence_in_sequence():
    assert parse_expression(next_chunk("((test test2))")) == Sequence(
        items=[Sequence(items=[t(text="test "), t(text="test2")])],
    )


def test_escapes():
    assert parse_expression(next_chunk(r"(test\<\>\{\}\)\( test2)")) == Sequence(
        items=[t(text="test<>{})( "), t(text="test2")],
    )


def test_optional():
    assert parse_expression(next_chunk("[test test2]")) == Alternative(
        items=[
            Sequence(
                items=[t(text="test "), t(text="test2")],
            ),
            t(text=""),
        ],
        is_optional=True,
    )


def test_alternative():
    assert parse_expression(next_chunk("(test | test2)")) == Alternative(
        items=[Sequence(items=[t(text="test ")]), Sequence(items=[t(text=" test2")])],
    )


def test_permutation():
    assert parse_expression(next_chunk("(test; test2)")) == Permutation(
        items=[
            Sequence(items=[t(text=" "), t(text="test"), t(text=" ")]),
            Sequence(items=[t(text=" "), t(text=" test2"), t(text=" ")]),
        ],
    )


def test_optional_alternative():
    assert parse_expression(next_chunk("[test | test2]")) == Alternative(
        items=[
            Sequence(items=[t(text="test ")]),
            Sequence(items=[t(text=" test2")]),
            t(text=""),
        ],
        is_optional=True,
    )


def test_optional_permutation():
    assert parse_expression(next_chunk("[test; test2]")) == Alternative(
        items=[
            Permutation(
                items=[
                    Sequence(items=[t(text=" "), t(text="test"), t(text=" ")]),
                    Sequence(items=[t(text=" "), t(text=" test2"), t(text=" ")]),
                ],
            ),
            t(text=""),
        ],
        is_optional=True,
    )


def test_slot_reference():
    assert parse_expression(next_chunk("{test}")) == ListReference(list_name="test")


def test_rule_reference():
    assert parse_expression(next_chunk("<test>")) == RuleReference(rule_name="test")


def test_sentence_no_group():
    assert parse_sentence("this is a test") == Sentence(
        expression=Sequence(
            items=[t(text="this "), t(text="is "), t(text="a "), t(text="test")]
        )
    )


def test_sentence_group():
    assert parse_sentence("(this is a test)") == Sentence(
        expression=Sequence(
            items=[t(text="this "), t(text="is "), t(text="a "), t(text="test")]
        )
    )


def test_sentence_optional():
    assert parse_sentence("[this is a test]") == Sentence(
        expression=Alternative(
            items=[
                Sequence(
                    items=[
                        t(text="this "),
                        t(text="is "),
                        t(text="a "),
                        t(text="test"),
                    ]
                ),
                t(text=""),
            ],
            is_optional=True,
        )
    )


def test_sentence_optional_prefix():
    assert parse_sentence("[t]est") == Sentence(
        expression=Sequence(
            items=[
                Alternative(
                    items=[Sequence(items=[t(text="t")]), t(text="")], is_optional=True
                ),
                t(text="est"),
            ],
        )
    )


def test_sentence_optional_suffix():
    assert parse_sentence("test[s]") == Sentence(
        expression=Sequence(
            items=[
                t(text="test"),
                Alternative(
                    items=[Sequence(items=[t(text="s")]), t(text="")], is_optional=True
                ),
            ],
        )
    )


def test_sentence_alternative_whitespace():
    assert parse_sentence("test ( 1 | 2)") == Sentence(
        expression=Sequence(
            items=[
                t(text="test "),
                Alternative(
                    items=[
                        Sequence(items=[t(text=" 1 ")]),
                        Sequence(items=[t(text=" 2")]),
                    ]
                ),
            ],
        )
    )


def test_list_reference_inside_word():
    assert parse_sentence("ab{test}cd") == Sentence(
        expression=Sequence(
            items=[
                t(text="ab"),
                ListReference("test", is_end_of_word=False),
                t(text="cd"),
            ],
        )
    )


def test_list_reference_outside_word():
    assert parse_sentence("ab{test} cd") == Sentence(
        expression=Sequence(
            items=[
                t(text="ab"),
                ListReference("test", is_end_of_word=True),
                t(text=" cd"),
            ],
        )
    )


# def test_fix_pattern_whitespace():
#     assert fix_pattern_whitespace("[start] middle [end]") == "[(start) ]middle[ (end)]"
#     assert fix_pattern_whitespace("start [middle] end") == "start[ (middle)] end"
#     assert fix_pattern_whitespace("start (middle [end])") == "start (middle[ (end)])"
#     assert (
#         fix_pattern_whitespace("[start] (middle) [end]") == "[(start) ](middle)[ (end)]"
#     )


def test_inline_range_not_misclassified():
    # List names that merely resemble a range must not be treated as inline
    # ranges. The inline-range delimiter is a literal "..", so the "." in the
    # pattern must be escaped. Without escaping, "." matches any character and
    # these non-range names are wrongly parsed as ranges.
    for list_name in ("1X99:code", "12345:code"):
        ref = ListReference(list_name=list_name)
        assert ref.is_inline_range is False
        assert ref.get_inline_range() is None


def test_inline_range_invalid():
    # A range that can never be valid is a parse error, not an AssertionError
    # from RangeSlotList the first time the template is matched.
    with pytest.raises(ParseError, match="greater than stop"):
        parse_sentence("set {100..1:brightness}")

    with pytest.raises(ParseError, match="step must be positive"):
        parse_sentence("set {0..10,0:brightness}")

    # A range of a single number is fine
    parse_sentence("set {5..5:brightness}")


def test_inline_range_still_parses():
    # Legitimate inline ranges must keep parsing correctly.
    assert ListReference(list_name="0..100:brightness").get_inline_range() == (
        0,
        100,
        1,
    )
    assert ListReference(list_name="10..100,10:seconds").get_inline_range() == (
        10,
        100,
        10,
    )
    assert ListReference(list_name="1..9:digit").get_inline_range() == (1, 9, 1)
    for list_name in ("0..100:brightness", "10..100,10:seconds", "1..9:digit"):
        assert ListReference(list_name=list_name).is_inline_range is True


# -----------------------------------------------------------------------------


def t(**kwargs):
    return TextChunk(parent=ANY, **kwargs)
