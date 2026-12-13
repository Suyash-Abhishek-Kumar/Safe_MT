"""Tests for number extraction and comparison.

Hindi and Tamil examples were written for these tests; the team should have
native speakers confirm the ones marked CONFIRM in docs/linguistic_assumptions.md.
"""

from fractions import Fraction

import pytest

from safe_mt.verifier.numbers import (NumberCheck, compare_numbers, extract_numbers,
                                      to_ascii_digits)


def values(text):
    return [m.value for m in extract_numbers(text)]


# --- digits ------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("2500", [2500]),
    ("२५००", [2500]),                 # Devanagari digits
    ("௨௫௦௦", [2500]),                 # Tamil digits
    ("2,500", [2500]),                # Western grouping
    ("1,00,000", [100000]),           # Indian grouping (one lakh)
    ("1,00,00,000", [10**7]),         # one crore, Indian grouping
    ("१,००,०००", [100000]),           # Indian grouping in Devanagari digits
    ("100,000", [100000]),
    ("2.5", [Fraction(5, 2)]),
    ("२.५", [Fraction(5, 2)]),
    ("1,2,3", [1, 2, 3]),             # not a valid grouping: a list
    ("10-15", [10, 15]),
    ("pages 10 20", [10, 20]),        # adjacent digit numbers stay apart
])
def test_digit_literals(text, expected):
    assert values(text) == [Fraction(v) for v in expected]


def test_to_ascii_digits():
    assert to_ascii_digits("१२३ ௪௫௬") == "123 456"


def test_spans_point_at_the_number():
    text = "फीस 25,000 रुपये है।"
    (m,) = extract_numbers(text)
    assert text[m.start:m.end] == "25,000" == m.text


# --- English words ----------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("twenty five", 25),
    ("twenty-five", 25),
    ("two hundred and fifty", 250),
    ("one thousand two hundred people", 1200),
    ("a hundred", 100),
    ("2.5 lakh", 250000),
    ("5 lakhs", 500000),
    ("1.5 million", 1500000),
    ("1 crore 5 lakh", 10500000),
    ("three billion", 3 * 10**9),
])
def test_english_words(text, expected):
    assert values(text) == [expected]


def test_digit_after_scale_starts_a_new_number():
    assert values("5 crore 3 people") == [5 * 10**7, 3]


def test_separate_word_numbers():
    assert values("three two") == [3, 2]


# --- Hindi ------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("पाँच", 5),
    ("पांच", 5),                       # anusvara spelling
    ("पच्चीस", 25),
    ("निन्यानवे", 99),
    ("तीन सौ बीस", 320),
    ("दो हज़ार", 2000),
    ("दो हजार", 2000),                  # without nukta
    ("पाँच लाख", 500000),
    ("दो करोड़", 2 * 10**7),
    ("दो लाख पचास हज़ार", 250000),
    ("डेढ़ लाख", 150000),
    ("ढाई करोड़", 25 * 10**6),
    ("साढ़े तीन सौ", 350),
    ("सवा दो सौ", 225),
    ("सवा लाख", 125000),
    ("पौने दो लाख", 175000),
    ("दस हज़ार करोड़", 10**11),          # 10,000 crore
    ("15 लाख", 1500000),
    ("2.5 करोड़", 25 * 10**6),
    ("तीन अरब", 3 * 10**9),
])
def test_hindi_words(text, expected):
    assert values(text) == [expected]


def test_hindi_sentence():
    text = "दिन में तीन बार दो गोलियाँ लें।"
    assert values(text) == [3, 2]


def test_arab_alone_is_not_a_number():
    assert values("अरब देशों से तेल आता है") == []


def test_vague_plurals_are_not_numbers():
    assert values("हज़ारों लोग आए") == []


def test_weak_words_are_marked():
    (m,) = extract_numbers("मुझे पानी दो")     # "give me water"
    assert m.value == 2 and m.weak
    (m,) = extract_numbers("एक आदमी आया")       # "a man came"
    assert m.weak
    (m,) = extract_numbers("दो लाख")
    assert not m.weak


# --- Tamil ------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("ஐந்து", 5),
    ("பத்து", 10),
    ("பதினைந்து", 15),
    ("இருபது", 20),
    ("இருபத்தைந்து", 25),              # fused 20 + 5
    ("இருபத்தொன்று", 21),
    ("இருபத்திரண்டு", 22),
    ("இருபத்து மூன்று", 23),            # combining form + space
    ("தொண்ணூற்றொன்பது", 99),
    ("நூறு", 100),
    ("நூற்றைம்பது", 150),               # fused hundred + 50
    ("இருநூற்று ஐம்பது", 250),
    ("ஆயிரம்", 1000),
    ("இரண்டாயிரம்", 2000),
    ("மூவாயிரம்", 3000),
    ("இருபதாயிரம்", 20000),
    ("இருபத்தைந்தாயிரம்", 25000),
    ("ஆயிரத்து ஐந்நூறு", 1500),
    ("ஐந்து லட்சம்", 500000),
    ("இரண்டரை லட்சம்", 250000),        # 2.5 lakh
    ("ஒரு லட்சத்து இருபதாயிரம்", 120000),
    ("மூன்று கோடி", 3 * 10**7),
    ("2.5 லட்சம்", 250000),
    ("௨௫ ரூபாய்", 25),
])
def test_tamil_words(text, expected):
    assert values(text) == [expected]


def test_tamil_inflected_scale():
    assert values("ஐந்து லட்சத்துக்கு வாங்கினார்") == [500000]


def test_tamil_weak_words():
    (m,) = extract_numbers("ஒரு நாள்")        # "one day" / "a day"
    assert m.weak
    (m,) = extract_numbers("ஆறு ஓடுகிறது")     # "the river flows"
    assert m.weak


# --- cross-language equality ------------------------------------------------

@pytest.mark.parametrize("en,other", [
    ("2.5 lakh", "ढाई लाख"),
    ("2.5 lakh", "இரண்டரை லட்சம்"),
    ("1.5 million", "15 लाख"),
    ("25 million", "ढाई करोड़"),
    ("10 lakh", "दस लाख"),
    ("10 lakh", "1 करोड़") ,
])
def test_equal_values_across_languages(en, other):
    a, b = values(en), values(other)
    if en == "10 lakh" and other == "1 करोड़":
        assert a != b  # 10 lakh is 1 million, not 1 crore
    else:
        assert a == b


# --- comparison and flags ----------------------------------------------------

def run(src, tgt, src_lang="en", tgt_lang="hi"):
    return NumberCheck().run(src, tgt, src_lang, tgt_lang)


def test_correct_hindi_translation_has_no_flags():
    assert run("The fee is 2,500 rupees.", "फीस 2,500 रुपये है।") == []
    assert run("The fee is 2,500 rupees.", "फीस २,५०० रुपये है।") == []
    assert run("The fee is 2,500 rupees.", "फीस पच्चीस सौ रुपये है।") == []


def test_wrong_number_is_critical_with_spans():
    (flag,) = run("The fee is 2,500 rupees.", "फीस 25,000 रुपये है।")
    assert flag.category == "number_mismatch"
    assert flag.severity.value == "critical"
    assert flag.source_spans[0].text == "2,500"
    assert flag.target_spans[0].text == "25,000"
    assert "10^1" in flag.details["note"]


def test_lakh_crore_confusion():
    (flag,) = run("The project costs 2.5 crore rupees.", "परियोजना की लागत 2.5 लाख रुपये है।")
    assert flag.category == "number_mismatch"
    assert "10^2" in flag.details["note"]


def test_word_numbers_match_digits():
    assert run("The project costs 2.5 crore rupees.", "परियोजना की लागत ढाई करोड़ रुपये है।") == []


def test_swapped_dose_is_flagged():
    flags = run("Take two tablets three times a day.", "दिन में दो बार दो गोलियाँ लें।")
    assert [f.category for f in flags] == ["number_mismatch"]
    assert flags[0].details == {"source_value": "3", "target_value": "2"}


def test_omitted_and_added_numbers():
    (flag,) = run("Call 108 within 5 minutes.", "5 मिनट के अंदर कॉल करें।")
    assert flag.category == "number_omitted" and flag.source_spans[0].text == "108"
    (flag,) = run("Call within 5 minutes.", "5 मिनट के अंदर 108 पर कॉल करें।")
    assert flag.category == "number_added" and flag.target_spans[0].text == "108"


def test_weak_word_alone_raises_no_flag():
    assert run("Give me water.", "मुझे पानी दो।") == []
    assert run("A man came.", "एक आदमी आया।") == []
    assert run("One of the best players.", "सबसे अच्छे खिलाड़ियों में से एक।") == []


def test_strong_number_replaced_by_weak_word_is_flagged():
    flags = run("Five people were injured.", "ஆறு பேர் காயமடைந்தனர்.", tgt_lang="ta")
    assert [f.category for f in flags] == ["number_mismatch"]


def test_tamil_correct_and_wrong():
    src = "The fee is 2,500 rupees."
    assert run(src, "கட்டணம் 2,500 ரூபாய்.", tgt_lang="ta") == []
    assert run(src, "கட்டணம் இரண்டாயிரத்து ஐந்நூறு ரூபாய்.", tgt_lang="ta") == []
    (flag,) = run(src, "கட்டணம் இருபத்தைந்தாயிரம் ரூபாய்.", tgt_lang="ta")
    assert flag.category == "number_mismatch"
    assert flag.target_spans[0].text == "இருபத்தைந்தாயிரம்"


def test_tamil_lakh():
    assert run("The loan is 2.5 lakh rupees.", "கடன் இரண்டரை லட்சம் ரூபாய்.", tgt_lang="ta") == []
    assert run("The loan is 2.5 lakh rupees.", "கடன் 2,50,000 ரூபாய்.", tgt_lang="ta") == []


def test_dates_compare_as_numbers():
    assert run("The office opens on 15 August at 9 am.", "कार्यालय १५ अगस्त को सुबह ९ बजे खुलता है।") == []


def test_severities_come_from_config():
    check = NumberCheck({"number_omitted": "critical"})
    (flag,) = check.run("Call 108 now.", "अभी कॉल करें।", "en", "hi")
    assert flag.severity.value == "critical"


def test_compare_prefers_strong_match():
    src = extract_numbers("two")
    tgt = extract_numbers("दो 2")
    cmp = compare_numbers(src, tgt)
    assert cmp.matched[0][1].text == "2"
    assert not cmp.added  # the leftover दो is weak
