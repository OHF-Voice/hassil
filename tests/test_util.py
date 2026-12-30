from hassil.util import (
    is_template,
    merge_dict,
    normalize_for_matching,
    normalize_text,
    normalize_whitespace,
    remove_escapes,
    remove_punctuation,
)


def test_merge_dict():
    base_dict = {"a": 1, "list": [1], "dict": {"a": 1}}
    merge_dict(base_dict, {"a": 2, "list": [2], "dict": {"b": 2}})
    assert base_dict == {"a": 2, "list": [1, 2], "dict": {"a": 1, "b": 2}}


def test_remove_escapes():
    assert remove_escapes("\\[test\\]") == "[test]"


def test_normalize_whitespace():
    assert normalize_whitespace("this    is a      test") == "this is a test"


def test_normalize_text():
    assert normalize_text("tHIS    is A      Test") == "tHIS is A Test"
    assert normalize_text("what’s") == "what's"


def test_is_template():
    assert not is_template("just some plain text")
    assert is_template("[optional] word")
    assert is_template("a {list}")
    assert is_template("a <rule>")
    assert is_template("(a group)")
    assert is_template("an | alternative")


def test_remove_punctuation():
    assert remove_punctuation("test") == "test"
    assert remove_punctuation("test.") == "test"
    assert remove_punctuation("A.C.") == "A.C."
    assert remove_punctuation("A.C") == "A.C"
    assert remove_punctuation("turn A.C. off") == "turn A.C. off"
    # A trailing initialism is preserved even after other words, matching the
    # standalone case ("A.C." above) so input/slot normalization stays in sync.
    assert remove_punctuation("turn off A.C.") == "turn off A.C."
    assert remove_punctuation("Main St. next") == "Main St next"
    assert remove_punctuation("Chambre d'Ariane") == "Chambre d'Ariane"
    assert remove_punctuation("Chambre d’Ariane") == "Chambre d’Ariane"


def test_normalize_for_matching_apostrophes():
    """Both apostrophes normalize the same way, whatever follows them."""
    # Templates only ever contain "'", so "’" has to reach the matcher as "'"
    # rather than being stripped as punctuation.
    assert normalize_for_matching("nell'ingresso").text == "nell'ingresso"
    assert normalize_for_matching("nell’ingresso").text == "nell'ingresso"
    assert normalize_for_matching("nell' ingresso").text == "nell' ingresso"
    assert normalize_for_matching("nell’ ingresso").text == "nell' ingresso"

    # Punctuation removal still happens afterwards.
    assert normalize_for_matching("ciao, come va?").text == "ciao come va"


def test_remove_non_latin_punctuation():
    """Sentence ends, commas and semicolons of other scripts are removed."""
    assert remove_punctuation("लाइट चालू करो।") == "लाइट चालू करो"
    assert remove_punctuation("ਲਾਈਟ ਚਾਲੂ ਕਰੋ।") == "ਲਾਈਟ ਚਾਲੂ ਕਰੋ"
    assert remove_punctuation("ਲਾਈਟ ਚਾਲੂ ਕਰੋ॥") == "ਲਾਈਟ ਚਾਲੂ ਕਰੋ"
    assert remove_punctuation("لائٹ بند کرو۔") == "لائٹ بند کرو"
    assert remove_punctuation("միացրու լույսը։") == "միացրու լույսը"
    assert remove_punctuation("مرحبا، كيف حالك؛ شكرا") == "مرحبا كيف حالك شكرا"


def test_remove_dashes():
    """Speech-to-text engines sometimes append a dash to the transcript."""
    assert remove_punctuation("we are going to bed—") == "we are going to bed"
    assert remove_punctuation("we are going to bed–") == "we are going to bed"
    assert remove_punctuation("we are going to bed―") == "we are going to bed"
    assert remove_punctuation("—we are going to bed") == "we are going to bed"
    assert remove_punctuation("we are going to bed…") == "we are going to bed"

    # Hyphens and minus signs are kept: they are part of words and numbers.
    assert remove_punctuation("turn on the air-conditioner") == (
        "turn on the air-conditioner"
    )
    assert remove_punctuation("set temperature to -5 degrees") == (
        "set temperature to -5 degrees"
    )
    assert remove_punctuation("set temperature to −5 degrees") == (
        "set temperature to −5 degrees"
    )

    # Dashes inside a word are left alone.
    assert remove_punctuation("bed—time") == "bed—time"
    assert remove_punctuation("5–10 minutes") == "5–10 minutes"
