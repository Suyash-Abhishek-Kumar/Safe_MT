from safe_mt.verifier.script import ScriptCheck, char_script, script_counts, script_runs


def run(src, tgt, src_lang="en", tgt_lang="hi", **kw):
    return ScriptCheck(**kw).run(src, tgt, src_lang, tgt_lang)


def cats(flags):
    return [f.category for f in flags]


def test_char_script():
    assert char_script("क") == "DEVANAGARI"
    assert char_script("ि") == "DEVANAGARI"   # vowel sign counts as a letter of its script
    assert char_script("த") == "TAMIL"
    assert char_script("a") == "LATIN"
    assert char_script("५") is None           # digits are left to the number check
    assert char_script("।") is None           # danda is punctuation


def test_script_counts_and_runs():
    counts = script_counts("मैं Delhi जा रहा हूँ")
    assert set(counts) == {"DEVANAGARI", "LATIN"}
    runs = script_runs("मैं Delhi जा")
    assert [r[0] for r in runs] == ["DEVANAGARI", "LATIN", "DEVANAGARI"]
    assert runs[1][1].text == "Delhi"


def test_correct_outputs_pass():
    assert run("The meeting is on Monday.", "बैठक सोमवार को है।") == []
    assert run("The meeting is on Monday.", "கூட்டம் திங்கட்கிழமை நடைபெறும்.", tgt_lang="ta") == []
    assert run("बैठक सोमवार को है।", "The meeting is on Monday.", src_lang="hi", tgt_lang="en") == []


def test_tamil_output_in_devanagari_is_wrong_script():
    flags = run("The loan is 2.5 lakh rupees.", "कर्ज़ ढाई लाख रुपये है।", tgt_lang="ta")
    assert cats(flags) == ["wrong_script"]
    assert flags[0].severity.value == "critical"
    assert flags[0].details["expected_script"] == "TAMIL"


def test_mostly_english_output_is_wrong_script():
    flags = run("Please submit the form online by Friday.", "कृपया form को online submit करें by Friday।")
    assert "wrong_script" in cats(flags)


def test_untranslated_english_is_wrong_script_and_copy():
    flags = run("The meeting is on Monday.", "The meeting is on Monday.")
    assert set(cats(flags)) == {"wrong_script", "source_copy"}


def test_english_name_inside_hindi_is_fine():
    assert run("I am going to Delhi with Ravi.", "मैं रवि के साथ Delhi जा रहा हूँ।") == []


def test_heavy_latin_inside_hindi_is_minor():
    flags = run("Please fill the form online by Friday.", "कृपया शुक्रवार तक form online भर दें।")
    assert cats(flags) == ["latin_span"]
    assert next(f for f in flags if f.category == "latin_span").severity.value == "minor"


def test_other_indic_script_inside_output_is_major():
    flags = run("The price is high.", "விலை अधिक அதிகமாக உள்ளது.", tgt_lang="ta")
    assert cats(flags) == ["foreign_script_span"]
    assert flags[0].target_spans[0].text == "अधिक"


def test_empty_output():
    assert cats(run("Hello.", "   ")) == ["empty_output"]
    assert run("", "") == []


def test_numbers_only_output_has_no_script_flag():
    assert run("2024", "२०२४") == []


def test_thresholds_are_configurable():
    src, tgt = "I am going to Delhi with Ravi.", "मैं रवि के साथ Delhi जा रहा हूँ।"
    assert "latin_span" in cats(run(src, tgt, max_latin_share=0.1))


def test_language_id_hook():
    flags = run("x", "मी घरी जात आहे.", language_id=lambda text: "mr")   # Marathi, same script
    assert cats(flags) == ["wrong_language"]
