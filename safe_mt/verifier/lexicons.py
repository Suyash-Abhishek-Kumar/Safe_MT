"""Number-word lexicons for English, Hindi and Tamil.

Every entry maps a normalised surface form to a list of *items* that the
number parser in :mod:`safe_mt.verifier.numbers` combines into values.

Item kinds:
    num      a plain number (1, 25, 200 ...)
    hundred  multiplies what came before by 100 ("दो सौ" = 200)
    scale    thousand, lakh, crore, million, billion
    mod      Hindi fractional modifiers: सवा (+1/4), साढ़े (+1/2), पौने (-1/4)

LINGUISTIC ASSUMPTIONS TO CONFIRM WITH NATIVE SPEAKERS are marked
``# CONFIRM`` and collected in docs/linguistic_assumptions.md.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from fractions import Fraction

NUKTA = "़"
CHANDRABINDU = "ँ"
ANUSVARA = "ं"
ZW = ("‌", "‍")  # zero-width non-joiner and joiner
TAMIL_U_SIGN = "ு"    # ு
TAMIL_VIRAMA = "்"    # ்


@dataclass(frozen=True)
class Item:
    kind: str                 # "num", "hundred", "scale", "mod"
    value: Fraction
    weak: bool = False        # also a common non-number word (see WEAK below)
    needs_number: bool = False  # a scale word that only counts after a number


def normalise(word: str) -> str:
    """Normalise a word for lexicon lookup.

    * NFD, so precomposed nukta letters (ड़ U+095C) split into base + nukta
    * drop the nukta, so हज़ार and हजार, करोड़ and करोड match
    * chandrabindu to anusvara, so पाँच and पांच match      # CONFIRM
    * drop zero-width joiners
    * lower-case Latin
    """
    w = unicodedata.normalize("NFD", word)
    w = w.replace(NUKTA, "").replace(CHANDRABINDU, ANUSVARA)
    for z in ZW:
        w = w.replace(z, "")
    return unicodedata.normalize("NFC", w).lower()


F = Fraction

# --------------------------------------------------------------------------
# English
# --------------------------------------------------------------------------
_EN_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
             "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
             "seventeen", "eighteen", "nineteen"]
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
            "seventy": 70, "eighty": 80, "ninety": 90}
_EN_SCALES = {"thousand": 1000, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
              "crore": 10**7, "crores": 10**7, "million": 10**6, "billion": 10**9}

# --------------------------------------------------------------------------
# Hindi: 0 to 99 are irregular, so they are listed in full.     # CONFIRM all
# Variant spellings are separated by "/".
# --------------------------------------------------------------------------
_HI_0_99 = {
    0: "शून्य",
    1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पाँच/पांच", 6: "छह/छः/छै", 7: "सात", 8: "आठ",
    9: "नौ", 10: "दस",
    11: "ग्यारह", 12: "बारह", 13: "तेरह", 14: "चौदह", 15: "पंद्रह/पन्द्रह", 16: "सोलह",
    17: "सत्रह", 18: "अठारह/अट्ठारह", 19: "उन्नीस", 20: "बीस",
    21: "इक्कीस", 22: "बाईस", 23: "तेईस", 24: "चौबीस", 25: "पच्चीस", 26: "छब्बीस",
    27: "सत्ताईस/सत्ताइस", 28: "अट्ठाईस/अठ्ठाईस/अठाईस", 29: "उनतीस/उन्तीस", 30: "तीस",
    31: "इकतीस/इकत्तीस", 32: "बत्तीस", 33: "तैंतीस/तेंतीस", 34: "चौंतीस/चौतीस", 35: "पैंतीस",
    36: "छत्तीस", 37: "सैंतीस", 38: "अड़तीस", 39: "उनतालीस/उनचालीस", 40: "चालीस",
    41: "इकतालीस", 42: "बयालीस", 43: "तैंतालीस/तेतालीस", 44: "चवालीस/चौवालीस",
    45: "पैंतालीस", 46: "छियालीस", 47: "सैंतालीस", 48: "अड़तालीस", 49: "उनचास", 50: "पचास",
    51: "इक्यावन", 52: "बावन", 53: "तिरपन/तिरेपन", 54: "चौवन/चौव्वन", 55: "पचपन",
    56: "छप्पन", 57: "सत्तावन", 58: "अट्ठावन/अठावन", 59: "उनसठ", 60: "साठ",
    61: "इकसठ", 62: "बासठ", 63: "तिरसठ/तिरेसठ", 64: "चौंसठ/चौसठ", 65: "पैंसठ",
    66: "छियासठ", 67: "सड़सठ/सरसठ", 68: "अड़सठ", 69: "उनहत्तर", 70: "सत्तर",
    71: "इकहत्तर", 72: "बहत्तर", 73: "तिहत्तर", 74: "चौहत्तर", 75: "पचहत्तर",
    76: "छिहत्तर", 77: "सतहत्तर", 78: "अठहत्तर", 79: "उन्यासी/उनासी/उन्नासी", 80: "अस्सी",
    81: "इक्यासी", 82: "बयासी", 83: "तिरासी", 84: "चौरासी", 85: "पचासी", 86: "छियासी",
    87: "सत्तासी", 88: "अट्ठासी", 89: "नवासी/नव्वासी", 90: "नब्बे",
    91: "इक्यानवे", 92: "बानवे", 93: "तिरानवे", 94: "चौरानवे", 95: "पचानवे",
    96: "छियानवे", 97: "सत्तानवे", 98: "अट्ठानवे", 99: "निन्यानवे/निन्यानबे",
}
_HI_HUNDRED = ["सौ"]
_HI_SCALES = {"हज़ार/हजार": 1000, "लाख": 10**5, "करोड़/करोड": 10**7,
              "मिलियन": 10**6, "बिलियन": 10**9}
# अरब (10^9) is also the word for "Arab", so it only counts after a number.  # CONFIRM
_HI_SCALES_NEEDING_NUMBER = {"अरब": 10**9}
# Fractional words. डेढ़ = 1.5 and ढाई = 2.5 stand alone; the others modify
# the next number: सवा दो = 2.25, साढ़े तीन = 3.5, पौने चार = 3.75.   # CONFIRM
_HI_FRACTION_VALUES = {"डेढ़/डेढ": F(3, 2), "ढाई": F(5, 2), "पौना": F(3, 4)}
_HI_MODS = {"सवा": F(1, 4), "साढ़े/साढे": F(1, 2), "पौने": F(-1, 4)}

# --------------------------------------------------------------------------
# Tamil. Compounds fuse with sandhi (இருபத்து + ஐந்து = இருபத்தைந்து), so the
# full 1 to 999 table is generated from parts.                  # CONFIRM all
# --------------------------------------------------------------------------
_TA_UNITS = {1: "ஒன்று", 2: "இரண்டு", 3: "மூன்று", 4: "நான்கு", 5: "ஐந்து", 6: "ஆறு",
             7: "ஏழு", 8: "எட்டு", 9: "ஒன்பது"}
_TA_UNIT_VARIANTS = {4: ["நாலு"]}
# Adjectival forms used before nouns: ஒரு நாள், இரு நாடுகள்.
_TA_ADJ = {1: ["ஒரு", "ஓர்"], 2: ["இரு"]}
_TA_TEENS = {10: "பத்து", 11: "பதினொன்று", 12: "பன்னிரண்டு", 13: "பதின்மூன்று",
             14: "பதினான்கு", 15: "பதினைந்து", 16: "பதினாறு", 17: "பதினேழு",
             18: "பதினெட்டு", 19: "பத்தொன்பது"}
_TA_TEEN_VARIANTS = {11: ["பதினொரு"], 12: ["பன்னிரு"]}
_TA_TENS = {20: "இருபது", 30: "முப்பது", 40: "நாற்பது", 50: "ஐம்பது", 60: "அறுபது",
            70: "எழுபது", 80: "எண்பது", 90: "தொண்ணூறு"}
# Combining forms used before another number: இருபத்து மூன்று.
_TA_TENS_COMBINING = {20: "இருபத்து", 30: "முப்பத்து", 40: "நாற்பத்து", 50: "ஐம்பத்து",
                      60: "அறுபத்து", 70: "எழுபத்து", 80: "எண்பத்து", 90: "தொண்ணூற்று"}
_TA_HUNDREDS = {100: ["நூறு"], 200: ["இருநூறு"], 300: ["முந்நூறு", "முன்னூறு"],
                400: ["நானூறு"], 500: ["ஐந்நூறு", "ஐநூறு"], 600: ["அறுநூறு"],
                700: ["எழுநூறு"], 800: ["எண்ணூறு"], 900: ["தொள்ளாயிரம்"]}
_TA_HUNDREDS_COMBINING = {100: ["நூற்று"], 200: ["இருநூற்று"], 300: ["முந்நூற்று", "முன்னூற்று"],
                          400: ["நானூற்று"], 500: ["ஐந்நூற்று", "ஐநூற்று"], 600: ["அறுநூற்று"],
                          700: ["எழுநூற்று"], 800: ["எண்ணூற்று"], 900: ["தொள்ளாயிரத்து"]}
# Scale words and their common inflected forms (case endings).   # CONFIRM
_TA_SCALE_STEMS = {
    1000: (["ஆயிரம்"], ["ஆயிரத்"]),
    10**5: (["லட்சம்", "இலட்சம்", "லட்ச", "இலட்ச"], ["லட்சத்", "இலட்சத்"]),
    10**7: (["கோடி"], ["கோடி"]),
    10**6: (["மில்லியன்"], []),
    10**9: (["பில்லியன்"], []),
}
_TA_OBLIQUE_SUFFIXES = ["து", "தை", "துக்கு", "திற்கு", "தில்", "திலும்", "துடன்"]
_TA_KODI_SUFFIXES = ["யே", "யை", "க்கு", "யில்", "யும்", "யாக"]

_VOWEL_SIGNS = {"அ": "", "ஆ": "ா", "இ": "ி", "ஈ": "ீ", "உ": "ு", "ஊ": "ூ",
                "எ": "ெ", "ஏ": "ே", "ஐ": "ை", "ஒ": "ொ", "ஓ": "ோ"}


def ta_join(left: str, right: str) -> str:
    """Tamil sandhi for number compounds.

    A left part ending in the vowel sign ு loses it; if the right part starts
    with a vowel, that vowel becomes a vowel sign on the left's last consonant:
    இருபத்து + ஐந்து -> இருபத்தைந்து, இரண்டு + ஆயிரம் -> இரண்டாயிரம்.
    Otherwise the parts are simply joined: இருபத்து + மூன்று -> இருபத்துமூன்று.
    """
    first = right[:1]
    if left.endswith(TAMIL_U_SIGN) and first in _VOWEL_SIGNS:
        return left[:-1] + _VOWEL_SIGNS[first] + right[1:]
    return left + right


def _split_variants(s: str) -> list[str]:
    return [v for v in s.split("/") if v]


# Words that are also common non-number words. A lone weak word can still
# match a number in the other sentence, but on its own it raises no flag.
#   एक / one / ஒரு: also the article "a"
#   दो: also "give" (imperative of देना)
#   ஆறு: also "river";  இரு: also the verb root "be"
WEAK_FORMS = {"one", "एक", "दो", "ஒன்று", "ஒரு", "ஓர்", "ஆறு", "இரு"}  # CONFIRM


def _build() -> dict[str, list[Item]]:
    lex: dict[str, list[Item]] = {}

    def add(form: str, items: list[Item]) -> None:
        key = normalise(form)
        lex.setdefault(key, items)

    def num(v, weak=False) -> Item:
        return Item("num", F(v), weak=weak)

    # English
    for v, w in enumerate(_EN_UNITS):
        add(w, [num(v, weak=w in WEAK_FORMS)])
    for w, v in _EN_TENS.items():
        add(w, [num(v)])
    add("hundred", [Item("hundred", F(100))])
    for w, v in _EN_SCALES.items():
        add(w, [Item("scale", F(v))])

    # Hindi
    for v, forms in _HI_0_99.items():
        for w in _split_variants(forms):
            add(w, [num(v, weak=w in WEAK_FORMS)])
    for w in _HI_HUNDRED:
        add(w, [Item("hundred", F(100))])
    for forms, v in _HI_SCALES.items():
        for w in _split_variants(forms):
            add(w, [Item("scale", F(v))])
    for forms, v in _HI_SCALES_NEEDING_NUMBER.items():
        for w in _split_variants(forms):
            add(w, [Item("scale", F(v), needs_number=True)])
    for forms, v in _HI_FRACTION_VALUES.items():
        for w in _split_variants(forms):
            add(w, [num(v)])
    for forms, v in _HI_MODS.items():
        for w in _split_variants(forms):
            add(w, [Item("mod", v)])

    # Tamil: 1 to 99 standalone forms
    ta_1_99: dict[int, list[str]] = {}
    for v, w in _TA_UNITS.items():
        ta_1_99[v] = [w] + _TA_UNIT_VARIANTS.get(v, [])
    for v, w in _TA_TEENS.items():
        ta_1_99[v] = [w]
    for t, w in _TA_TENS.items():
        ta_1_99[t] = [w]
        comb = _TA_TENS_COMBINING[t]
        for u, uw in _TA_UNITS.items():
            ta_1_99[t + u] = [ta_join(comb, uw)]
    for v, forms in ta_1_99.items():
        for w in forms:
            add(w, [num(v, weak=w in WEAK_FORMS)])
    for v, forms in _TA_TEEN_VARIANTS.items():
        for w in forms:
            add(w, [num(v)])
    for v, forms in _TA_ADJ.items():
        for w in forms:
            add(w, [num(v, weak=w in WEAK_FORMS)])
    # Tens combining forms on their own (written with a space before the unit),
    # including the colloquial -த்தி / -ற்றி endings.             # CONFIRM
    for t, comb in _TA_TENS_COMBINING.items():
        add(comb, [num(t)])
        add(comb[:-1] + "ி", [num(t)])

    # Hundreds: standalone, combining, and fused with 1 to 99 (நூற்றைம்பது = 150)
    for h, forms in _TA_HUNDREDS.items():
        for w in forms:
            add(w, [num(h)])
    for h, forms in _TA_HUNDREDS_COMBINING.items():
        for comb in forms:
            add(comb, [num(h)])
            if comb.endswith(TAMIL_U_SIGN):
                add(comb[:-1] + "ி", [num(h)])
            for v, vforms in ta_1_99.items():
                for vw in vforms:
                    add(ta_join(comb, vw), [num(h + v)])

    # Half-forms: இரண்டரை = 2.5, ஒன்றரை = 1.5
    for v, forms in ta_1_99.items():
        for w in forms:
            add(ta_join(w, "அரை"), [num(F(v) + F(1, 2))])
    add("அரை", [num(F(1, 2))])

    # Scales and their inflected forms
    for v, (forms, oblique_stems) in _TA_SCALE_STEMS.items():
        for w in forms:
            add(w, [Item("scale", F(v))])
        for stem in oblique_stems:
            suffixes = _TA_KODI_SUFFIXES if stem == "கோடி" else _TA_OBLIQUE_SUFFIXES
            for suf in suffixes:
                add(stem + suf, [Item("scale", F(v))])
    add("ஆயிரமும்", [Item("scale", F(1000))])
    add("லட்சமும்", [Item("scale", F(10**5))])

    # Fused number + ஆயிரம்: இரண்டாயிரம் = 2 x 1000, இருபத்தைந்தாயிரம் = 25 x 1000.
    thousand_forms = ["ஆயிரம்", "ஆயிரத்து", "ஆயிரத்தை", "ஆயிரத்துக்கு", "ஆயிரத்திற்கு", "ஆயிரத்தில்"]
    for v, forms in ta_1_99.items():
        for w in forms:
            for tf in thousand_forms:
                add(ta_join(w, tf), [num(v), Item("scale", F(1000))])
    # Irregular fused thousands.                                   # CONFIRM
    for w, v in {"மூவாயிரம்": 3, "ஐயாயிரம்": 5, "நாலாயிரம்": 4}.items():
        add(w, [num(v), Item("scale", F(1000))])
        add(w[:-2] + "த்து", [num(v), Item("scale", F(1000))])  # மூவாயிரத்து

    return lex


LEXICON: dict[str, list[Item]] = _build()


def lookup(word: str) -> list[Item] | None:
    return LEXICON.get(normalise(word))
