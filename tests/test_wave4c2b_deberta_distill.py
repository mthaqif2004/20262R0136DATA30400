import numpy as np
import pytest
from scipy.special import softmax

from retrieval.data import file_hash
from retrieval.wave4c2b_deberta_distill import DB_FILE, LOCKED_FILES, load_teacher
from retrieval.wave4c2_train import active_slots


def test_only_deberta_targets_mask_padding_and_preserve_frozen_order(tmp_path, monkeypatch):
    ids = ["q0", "q1"]
    products = np.array([[1, 2, 3, -1, 1], [4, 5, -1, -1, 4]])
    valid = active_slots(products)
    logits = np.array([[4., 1., 3., 100., np.nan], [2., 2., np.inf, np.nan, 10.]])
    path = tmp_path / "teacher-deberta-train.npz"
    np.savez(path, query_ids=ids, products=products, active=valid, logits=logits,
             weights_sha256=LOCKED_FILES[DB_FILE])
    monkeypatch.setattr("retrieval.wave4c2b_deberta_distill.TEACHER_CACHE_SHA", file_hash(path))
    probabilities, info = load_teacher(path, ids, products, valid)
    active = logits[0, :3]
    np.testing.assert_allclose(probabilities[0, :3], softmax((active - active.mean()) / active.std() / 2))
    np.testing.assert_array_equal(probabilities[1], [.5, .5, 0., 0., 0.])
    np.testing.assert_array_equal(probabilities[~valid], 0.)
    assert info["train_top1_hits"] == 2 and info["scored_pairs_this_run"] == 0
    with pytest.raises(ValueError, match="archived training groups"):
        load_teacher(path, ids[::-1], products[::-1], valid[::-1])
    changed = products.copy()
    changed[0, 1] = 99
    with pytest.raises(ValueError, match="archived training groups"):
        load_teacher(path, ids, changed, valid)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_teacher(path, ids, products, valid)


@pytest.mark.parametrize("hits", [8, 9])
def test_teacher_accuracy_gate_includes_exactly_45_percent(tmp_path, monkeypatch, hits):
    ids = [f"q{i}" for i in range(20)]
    products = np.tile([1, 2], (20, 1))
    valid = active_slots(products)
    logits = np.tile([0., 1.], (20, 1))
    logits[:hits, 0] = 2.
    path = tmp_path / "teacher-deberta-train.npz"
    np.savez(path, query_ids=ids, products=products, active=valid, logits=logits, weights_sha256=LOCKED_FILES[DB_FILE])
    monkeypatch.setattr("retrieval.wave4c2b_deberta_distill.TEACHER_CACHE_SHA", file_hash(path))
    if hits == 9:
        assert load_teacher(path, ids, products, valid)[1]["train_top1_accuracy"] == .45
    else:
        with pytest.raises(ValueError, match="40.00% is below 45.00%"):
            load_teacher(path, ids, products, valid)
