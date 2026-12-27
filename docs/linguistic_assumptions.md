# Linguistic assumptions to confirm with native speakers

The Sprint 1 verifier makes the choices below. Each is marked `# CONFIRM` in the
code (`safe_mt/verifier/lexicons.py`, `numbers.py`, `script.py`). Please have a
Hindi speaker and a Tamil speaker go through this list, tick what is right and
correct what is not. Corrections go in the lexicon and get a test.

## Both languages

- [ ] Numbers are compared by exact value, so "2.5 crore", "25 million" and "ढाई करोड़" count as equal. Rounding ("about 1.5 million" vs "15.2 लाख") is flagged as a mismatch. Is that the behaviour the rubric wants, or should approximate numbers be a minor error?
- [ ] Commas are digit grouping only in the Western (1,000,000) or Indian (10,00,000) pattern; anything else is read as a list ("1,2,3").
- [ ] Placeholder severities: changed number = critical, dropped or added number = major, wrong script = critical, copied source = critical, other Indic script inside the output = major, heavy Latin inside Hindi or Tamil = minor. These must follow the rubric from the Week 1 checklist (`configs/default.toml`).
- [ ] "Weak" words are both numbers and common words, so alone they never raise a flag: एक and ஒரு / ஓர் ("a"), दो ("give"), ஆறு ("river"), இரு (the verb "be"), English "one". Are there others that cause false flags? Should எட்டு ("reach") be weak too?
- [ ] Latin letters above 30% of a Hindi or Tamil output are a minor flag (code-mixing is often fine), and below 50% target-script letters is a critical wrong-script flag.

## Hindi

- [ ] The 0 to 99 table in `lexicons.py`, including variant spellings (पंद्रह/पन्द्रह, उन्यासी/उनासी, सड़सठ/सरसठ, ...). Missing variants?
- [ ] Spelling normalisation: nukta is ignored (हज़ार = हजार, करोड़ = करोड) and chandrabindu is treated as anusvara (पाँच = पांच).
- [ ] Fractions: डेढ़ = 1.5, ढाई = 2.5, सवा X = X + 0.25, साढ़े X = X + 0.5, पौने X = X − 0.25, सवा लाख = 1.25 lakh, साढ़े तीन सौ = 350.
- [ ] अरब is read as 10^9 only after a number (तीन अरब), because alone it usually means "Arab".
- [ ] Plurals like हज़ारों, लाखों, करोड़ों ("thousands of") are vague and are not read as numbers.

## Tamil

- [ ] Units, teens, tens and their combining forms (இருபத்து, முப்பத்து, ..., தொண்ணூற்று) and the colloquial -த்தி / -ற்றி forms.
- [ ] Sandhi rule used to build compounds: a part ending in ு drops it and takes the next vowel as a vowel sign (இருபத்து + ஐந்து = இருபத்தைந்து, இரண்டு + ஆயிரம் = இரண்டாயிரம்); before a consonant the parts are just joined (இருபத்துமூன்று).
- [ ] Hundreds and their combining forms (இருநூற்று, முந்நூற்று/முன்னூற்று, ஐந்நூற்று/ஐநூற்று, தொள்ளாயிரத்து) and fused forms like நூற்றைம்பது = 150.
- [ ] Thousands: fused forms like இருபத்தைந்தாயிரம் = 25,000, irregular மூவாயிரம் = 3,000 and ஐயாயிரம் = 5,000.
- [ ] Half-forms: இரண்டரை = 2.5, ஒன்றரை = 1.5.
- [ ] Inflected scale words: லட்சத்து, லட்சத்துக்கு, கோடியே, கோடிக்கு, ஆயிரத்தில் and similar. Which common endings are missing?
- [ ] Not handled yet: case endings on number words (ஐந்தை, பத்தில்), words like இருவர் / மூவர் ("two people", "three people"), ordinals (ஐந்தாம், ஐந்தாவது), the old numerals ௰ ௱ ௲, கால் / முக்கால் (quarter, three quarters).

## Script and language

- [ ] A script check cannot tell Hindi from Marathi or Nepali. A language-ID model (GlotLID, IndicLID or fastText) can be plugged in through `ScriptCheck(language_id=...)`; which one to use is a Week 1 decision.
