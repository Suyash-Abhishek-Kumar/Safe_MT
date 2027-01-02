"""Sentence picking and the dev/test split (no real data needed)."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from safe_mt.data.split import (Sentence, SplitConfig, build_manifest, load_pool, make_split,
                                split_from_manifest, tag, text_sha256, verify_manifest)

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("text,kinds", [
    ("The loan of Rs 2.5 lakh is due on 15 March.", {"number", "date", "unit"}),
    ("Nobody from Chennai came to the meeting.", {"name", "negation"}),
    ("She did not take the 5 km route on Monday.", {"number", "date", "negation", "unit"}),
    ("May I come in?", set()),
    ("It rained for days.", set()),
    ("He was born in 1998 in Madurai.", {"number", "date", "name"}),
    ("Prices rose by 12% last year.", {"number", "unit"}),
    ("The doctor said five tablets, never more.", {"number", "negation"}),
    ("Take it at 9 am without food.", {"number", "date", "negation"}),
])
def test_tag(text, kinds):
    assert set(tag(text)) == kinds


def test_sentence_start_is_not_a_name():
    assert "name" not in tag("Rain fell on the quiet town all night long.")


CITIES = ["Chennai", "Lucknow", "Madurai", "Patna", "Pune", "Kochi"]
PEOPLE = ["Anita", "Ravi", "Meena", "Arjun", "Kavya", "Suresh"]
MONTHS = ["January", "March", "June", "October"]
ADJ = "quiet green wide dry wet old small bright dark empty cold warm long flat high low soft calm bare open".split()
NOUN = "hills trees huts roads ponds farms walls gates sheds paths".split()


def synthetic_pool(name: str, n: int, seed: int) -> list[Sentence]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        r = rng.random()
        city, person, month = rng.choice(CITIES), rng.choice(PEOPLE), rng.choice(MONTHS)
        k = rng.randint(2, 900)
        if r < 0.25:
            src = f"In {month} {person} paid {k} rupees for the ticket to {city}."
        elif r < 0.45:
            src = f"The clinic in {city} did not open for {k} days after the flood."
        elif r < 0.6:
            src = f"She was never told about the new rule at the office, {i}."
        elif r < 0.75:
            src = f"About {k} people waited near the old station that evening."
        else:
            src = (f"the rain kept falling softly over the {ADJ[i % len(ADJ)]} fields "
                   f"and the {NOUN[(i // len(ADJ)) % len(NOUN)]} near the river")
        out.append(Sentence(id=f"{name}-{i}", source=src, pool=name, refs={"hi": "x", "ta": "y"}))
    return out


def pool() -> list[Sentence]:
    return synthetic_pool("flores_dev", 400, 1) + synthetic_pool("in22_gen", 300, 2)


def test_sizes_and_no_overlap():
    cfg = SplitConfig(dev_size=40, test_size=80)
    s = make_split(pool(), cfg)
    assert len(s.dev) == 40 and len(s.test) == 80
    ids_dev, ids_test = {x.id for x in s.dev}, {x.id for x in s.test}
    assert not ids_dev & ids_test
    texts = [text_sha256(x.source) for x in s.dev + s.test]
    assert len(texts) == len(set(texts))


def test_same_seed_same_split_in_any_file_order():
    cfg = SplitConfig(dev_size=40, test_size=80)
    a = make_split(pool(), cfg)
    shuffled = pool()
    random.Random(9).shuffle(shuffled)
    b = make_split(shuffled, cfg)
    assert [x.id for x in a.dev] == [x.id for x in b.dev]
    assert [x.id for x in a.test] == [x.id for x in b.test]


def test_other_seed_other_split():
    a = make_split(pool(), SplitConfig(seed=1, dev_size=40, test_size=80))
    b = make_split(pool(), SplitConfig(seed=2, dev_size=40, test_size=80))
    assert {x.id for x in a.test} != {x.id for x in b.test}


def test_dense_controls_and_mix():
    cfg = SplitConfig(dev_size=40, test_size=80, control_share=0.15)
    s = make_split(pool(), cfg)
    chosen = s.dev + s.test
    controls = [x for x in chosen if not x.kinds]
    assert len(controls) == round(120 * 0.15)
    assert all(x.n_kinds >= 2 for x in chosen if x.kinds)
    # both pools reach both splits
    for part in (s.dev, s.test):
        assert {x.pool for x in part} == {"flores_dev", "in22_gen"}
    # dev and test have a similar share of controls
    assert abs(sum(not x.kinds for x in s.dev) / 40 - sum(not x.kinds for x in s.test) / 80) < 0.1


def test_require_refs_and_length_filters():
    sents = pool()
    sents[0].refs = {"hi": "x"}
    sents.append(Sentence("short-1", "Too short.", "flores_dev", {"hi": "x", "ta": "y"}))
    s = make_split(sents, SplitConfig(dev_size=10, test_size=20, require_refs=True))
    assert s.dropped["missing_refs"] == 1 and s.dropped["too_short"] >= 1
    assert "flores_dev-0" not in {x.id for x in s.dev + s.test}


def test_duplicate_ids_are_an_error():
    sents = pool()
    sents.append(Sentence(sents[0].id, "A different sentence about 5 things in Pune.", "x"))
    with pytest.raises(ValueError):
        make_split(sents, SplitConfig(dev_size=10, test_size=20))


def test_small_pool_is_reported():
    s = make_split(pool()[:30], SplitConfig(dev_size=40, test_size=80))
    assert len(s.dev) + len(s.test) <= 30
    assert s.notes


def write_pool(path: Path, sents: list[Sentence]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for x in sents:
            fh.write(json.dumps({"id": x.id, "source": x.source, "refs": x.refs}, ensure_ascii=False) + "\n")


def test_manifest_round_trip(tmp_path):
    a, b = tmp_path / "flores_dev.jsonl", tmp_path / "in22_gen.jsonl"
    write_pool(a, synthetic_pool("flores_dev", 400, 1))
    write_pool(b, synthetic_pool("in22_gen", 300, 2))
    files = {"flores_dev": a, "in22_gen": b}
    sents = load_pool(a) + load_pool(b)
    split = make_split(sents, SplitConfig(dev_size=40, test_size=80))
    m = build_manifest(split, files, "t")
    dumped = json.dumps(m, ensure_ascii=False)
    assert not any(x.source in dumped for x in sents)  # no sentence text in the manifest
    assert verify_manifest(m, load_pool(a) + load_pool(b), files) == []
    parts = split_from_manifest(m, load_pool(a) + load_pool(b))
    assert [x.id for x in parts["test"]] == [x.id for x in split.test]


def test_manifest_catches_a_changed_sentence(tmp_path):
    a = tmp_path / "flores_dev.jsonl"
    write_pool(a, synthetic_pool("flores_dev", 400, 1))
    split = make_split(load_pool(a), SplitConfig(dev_size=40, test_size=80))
    m = build_manifest(split, {"flores_dev": a}, "t")
    changed = load_pool(a)
    victim = {x.id for x in split.test}
    for x in changed:
        if x.id in victim:
            x.source += " Changed."
            break
    with pytest.raises(ValueError, match="differs"):
        verify_manifest(m, changed, {"flores_dev": a})


def test_cli_make_and_verify(tmp_path):
    a = tmp_path / "flores_dev.jsonl"
    write_pool(a, synthetic_pool("flores_dev", 400, 1))
    fresh = tmp_path / "fresh.txt"
    fresh.write_text("\n".join(f"On {d} March the Patna court did not sit for {d} hours."
                               for d in range(1, 40)) + "\n", encoding="utf-8")
    common = ["--pool", str(a), "--pool", f"fresh={fresh}"]
    mdir, tdir = tmp_path / "splits", tmp_path / "private"
    run = lambda *args: subprocess.run([sys.executable, str(ROOT / "scripts" / "make_split.py"), *args],
                                       capture_output=True, text=True)
    r = run("make", *common, "--name", "t", "--dev", "20", "--test", "40",
            "--manifest-dir", str(mdir), "--text-dir", str(tdir))
    assert r.returncode == 0, r.stderr
    assert (tdir / "t" / "test.jsonl").read_text(encoding="utf-8").count("\n") == 40
    r = run("verify", str(mdir / "t.manifest.json"), *common)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr
    # a draft is not replaced by accident, and a frozen manifest never is
    r = run("make", *common, "--name", "t", "--manifest-dir", str(mdir), "--text-dir", str(tdir))
    assert r.returncode == 2
    m = json.loads((mdir / "t.manifest.json").read_text(encoding="utf-8"))
    m["status"] = "frozen"
    (mdir / "t.manifest.json").write_text(json.dumps(m), encoding="utf-8")
    r = run("make", *common, "--name", "t", "--overwrite", "--manifest-dir", str(mdir), "--text-dir", str(tdir))
    assert r.returncode == 2 and "frozen" in r.stderr
