"""The fine-tuned classifier's code and training data. A tiny random model stands in for the real
one, so nothing is downloaded and nothing here measures accuracy."""

import pytest
import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizer

from adrian.datasets.splits import has_copy_in, is_hinglish
from adrian.datasets.synthetic import load_eval
from adrian.domain.models import ClaimType
from adrian.models.fine_tuned import LABELS, FineTunedClassifier
from training.train_claim_type import training_claims


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "my", "mug", "is", "broken"]
    (folder / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    DistilBertTokenizer(str(folder / "vocab.txt")).save_pretrained(folder)
    torch.manual_seed(0)
    config = DistilBertConfig(
        vocab_size=len(words),
        dim=16,
        hidden_dim=16,
        n_layers=1,
        n_heads=2,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
    )
    DistilBertForSequenceClassification(config).save_pretrained(folder)
    return FineTunedClassifier(folder)


def test_gives_a_claim_type_and_a_probability(tiny):
    kind, sure = tiny.predict("my mug is broken")
    assert isinstance(kind, ClaimType)
    assert 1 / len(LABELS) <= sure <= 1


def test_probabilities_add_up_and_do_not_depend_on_the_batch(tiny):
    alone = tiny.scores(["my mug"])
    together = tiny.scores(["my mug", "my mug is broken is broken"])
    assert together.sum(-1).tolist() == pytest.approx([1, 1])
    assert alone[0].tolist() == pytest.approx(together[0].tolist(), abs=1e-5)


def test_empty_text_is_never_a_confident_claim(tiny):
    assert tiny.predict("  ") == (ClaimType.OTHER, 0.0)


def test_very_long_text_is_cut_not_refused(tiny):
    assert tiny.predict("broken " * 5000)[1] > 0


def test_missing_model_fails_loudly(tmp_path):
    with pytest.raises((OSError, ValueError)):
        FineTunedClassifier(tmp_path / "nothing")


def test_training_claims_are_english_and_cover_every_label():
    rows = training_claims()
    assert {label for _, label in rows} == set(LABELS)
    assert [text for text, _ in rows if is_hinglish(text)] == []


def test_hinglish_is_told_apart_from_indian_english():
    assert is_hinglish("maine blue manga tha, black aaya hai")
    assert is_hinglish("मेरा मग टूटा हुआ आया है")
    assert not is_hinglish("Yaar, kindly do the needful, the mug has come broken only")
    assert not any(is_hinglish(r.text) for r in load_eval())


def test_training_claims_hold_no_copy_of_an_evaluation_claim():
    rows = training_claims()
    leaks = has_copy_in([t for t, _ in rows], [r.text for r in load_eval()])
    assert [rows[i][0] for i in leaks.nonzero()[0]] == []
