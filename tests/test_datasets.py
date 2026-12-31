import hashlib
import json
import zipfile

import pytest
from pydantic import ValidationError

from adrian.datasets import claims, public, sources, splits, synthetic
from adrian.datasets.claims import ClaimRecord, English, Origin, Split
from adrian.domain.models import ClaimType
from adrian.models.claim_type import load_seed, load_templates


def claim(number, text, writer="V01", **changes):
    values = {
        "claim_id": f"c{number}",
        "writer": writer,
        "text": text,
        "english": English.INDIAN,
        "origin": Origin.ROLE_PLAYED,
    }
    return ClaimRecord(**(values | changes))


def letters(seed):
    """Unrelated text without digits, which the privacy check could take for a phone number."""
    digest = hashlib.sha256(seed.encode()).hexdigest()
    return digest.translate(str.maketrans("0123456789", "ghijklmnop"))


def file_for(data, **changes):
    values = {"name": "a.bin", "url": "https://example.test/a", "bytes": len(data)}
    return sources.SourceFile(**(values | changes))


# --- downloads


def test_register_is_complete():
    for name, source in sources.load_sources().items():
        assert source.licence and source.page.startswith("https://"), name
        assert source.files or source.blocked, name


def test_wrong_content_is_refused_and_removed(tmp_path):
    item = file_for(b"good", sha256=hashlib.sha256(b"good").hexdigest())
    with pytest.raises(sources.BadFile):
        sources.download(
            tmp_path, item, fetch=lambda url, part, start, size: part.write_bytes(b"evil")
        )
    assert list(tmp_path.iterdir()) == []


def test_pieces_are_joined_in_order_after_a_dropped_line(tmp_path, monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sources, "_PIECE", 4)
    data, dropped = b"abcdefghij", []

    def fetch(url, part, start, size):
        have = part.stat().st_size if part.exists() else 0
        end = start + size
        if start == 4 and not dropped:
            dropped.append(True)
            part.write_bytes(data[4:6])
            raise OSError("line dropped")
        with part.open("ab") as out:
            out.write(data[start + have : end])

    item = file_for(data, connections=3, sha256=hashlib.sha256(data).hexdigest())
    assert sources.download(tmp_path, item, fetch=fetch) == item.sha256
    assert [p.name for p in tmp_path.iterdir()] == ["a.bin"]
    assert (tmp_path / "a.bin").read_bytes() == data


def test_file_name_cannot_leave_the_folder():
    with pytest.raises(ValidationError):
        file_for(b"x", name="../x")


# --- claims


@pytest.mark.parametrize("split", [Split.TEST, Split.VALIDATION])
def test_synthetic_claims_never_count_as_real_results(split):
    with pytest.raises(ValidationError):
        claim(1, "my cup is broken", "MODEL", origin=Origin.SYNTHETIC, split=split)


def test_human_claims_never_enter_the_synthetic_test_set():
    with pytest.raises(ValidationError):
        claim(1, "my cup is broken", split=Split.SYNTHETIC_TEST)


def test_synthetic_text_cannot_pass_as_human():
    with pytest.raises(ValidationError):
        claim(1, "my cup is broken", "MODEL")


def test_contact_details_are_refused():
    with pytest.raises(ValidationError):
        claim(1, "cup broken, call 9876543210")


def test_saving_and_loading_keeps_every_character(tmp_path):
    path = tmp_path / "claims.jsonl"
    records = [claim(1, "Paid ₹499, the “café” mug is broken 😡", english=English.OTHER)]
    claims.save(records, path)
    assert claims.load(path) == records
    claims.save(records * 2, path)
    with pytest.raises(ValueError, match="share an id"):
        claims.load(path)


# --- splits


def test_paused_datasets_are_not_downloaded(monkeypatch):
    item = file_for(b"x")
    paused = sources.Source(
        use="u", licence="l", page="https://p", synthetic=False, blocked="Paused", files=(item,)
    )
    monkeypatch.setattr(sources, "load_sources", lambda: {"old": paused})
    monkeypatch.setattr(sources, "download", lambda *args: pytest.fail("downloaded"))
    assert sources.main() == 0


def test_near_copies_are_dropped_and_human_text_wins():
    records = [
        claim(1, "My mug arrived broken!", "MODEL", origin=Origin.SYNTHETIC),
        claim(2, "my mug arrived broken"),
        claim(3, "The parcel never contained the second plate"),
    ]
    kept, dropped = splits.drop_near_copies(records)
    assert [r.claim_id for r in kept] == ["c2", "c3"]
    assert dropped == ["c1"]


def test_copies_of_held_out_text_are_found():
    train = ["Kal match dekha kya bhai", "nayi film bahut achhi hai"]
    assert splits.has_copy_in(train, ["kal match dekha kya, bhai!"]).tolist() == [True, False]


def test_hindi_words_differing_in_vowel_signs_are_not_copies():
    assert splits.near_copies(["मेरा मग टूटा हुआ आया है", "मेरी प्लेट नहीं मिली"]) == []


def test_writers_and_copies_never_cross_splits():
    records = [  # 64 unrelated texts, eight from each of eight writers
        claim(f"{w}-{i}", letters(f"{w}{i}"), f"V{w:02}") for w in range(1, 9) for i in range(8)
    ]
    records, dropped = splits.drop_near_copies(records)
    assert dropped == []
    records.append(claim("s", "keyboard arrived cracked", "MODEL", origin=Origin.SYNTHETIC))
    done = splits.assign_splits(records, test_claims=20)
    splits.check_splits(done)
    count = {s: sum(r.split is s for r in done) for s in Split}
    assert count[Split.TEST] >= 20 and count[Split.VALIDATION] > 0 and count[Split.TRAIN] == 1


def test_leaks_are_reported():
    a = claim(1, "my mug arrived broken", "V01", split=Split.TEST)
    copy = claim(2, "my mug arrived broken.", "V02", split=Split.VALIDATION)
    same_writer = claim(3, "wrong shirt was sent", "V01", split=Split.VALIDATION)
    for other in (copy, same_writer, claim(4, "charger is dead", "V03")):
        with pytest.raises(ValueError):
            splits.check_splits([a, other])


def test_agreement_counts_only_claims_labelled_twice():
    both = {"label": ClaimType.DAMAGED, "second_label": ClaimType.DAMAGED}
    differ = {"label": ClaimType.WRONG, "second_label": ClaimType.OTHER}
    records = [claim(1, "one one", **both), claim(2, "two two", **differ), claim(3, "three")]
    count, kappa = splits.agreement(records)
    assert count == 2 and 0 < kappa < 1


# --- public datasets


@pytest.mark.parametrize(
    "tweet, hidden",
    [
        ("@ someone123 kab karega post", "someone123"),
        ("RT @ its _ tani _ @ other wah", "tani"),
        ("@ Shining __ star77 Ohho", "star77"),
        ("jeet gaya … https // tco / 5RSlSbZNtt", "5RSlSbZNtt"),
        ("jeet gaya https // t . co / HmH8M7PTaK", "HmH8M7PTaK"),
    ],
)
def test_usernames_and_links_are_masked(tweet, hidden):
    assert hidden not in public.mask_tweet(tweet)


def test_ordinary_words_survive_masking():
    assert public.mask_tweet("@ a1 mera order kab aayega") == "[user] mera order kab aayega"


def test_tweets_are_read_whole_and_mended():
    twice = "मग 😅".encode().decode("latin-1")
    raw = f"meta\t7\tnegative\nmera\tHin\n{twice}\tO\n\nmeta\t8\tpositive\nwah\tHin\n"
    assert public._tweets(raw, mend=True) == {
        "7": ("mera मग 😅", "negative"),
        "8": ("wah", "positive"),
    }


def test_dynasent_skips_disagreement_and_other_files(tmp_path):
    lines = [
        {"sentence": "Lovely mug, mail a@b.com", "gold_label": "positive"},
        {"sentence": "Hard to say", "gold_label": None},
    ]
    (tmp_path / "dynasent").mkdir()
    with zipfile.ZipFile(tmp_path / "dynasent" / "dynasent.zip", "w") as archive:
        text = "\n".join(json.dumps(line) for line in lines)
        archive.writestr("dynasent-v1.1/dynasent-v1.1-round01-yelp-test.jsonl", text)
        archive.writestr("__MACOSX/dynasent-v1.1/._x-test.jsonl", "junk")
    rows = public.dynasent(tmp_path)
    assert rows == {"train": [], "dev": [], "test": [("Lovely mug, mail [email]", "positive")]}


# --- synthetic claims for testing


def test_synthetic_claims_are_balanced_and_do_not_leak():
    records = synthetic.load_eval()
    splits.check_splits(records)
    test = [r for r in records if r.split is Split.SYNTHETIC_TEST]
    assert len(test) == 300 and len(records) == 396
    for label in ClaimType:
        for english in English:
            assert sum(r.label is label and r.english is english for r in test) == 25


def test_baseline_never_trained_on_the_synthetic_test_claims():
    trained_on = load_seed()[0] + load_templates()[0]
    assert not splits.has_copy_in([r.text for r in synthetic.load_eval()], trained_on).any()
