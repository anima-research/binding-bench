"""Unit tests for unified split-tie credit, boot_ci empty guard, and score.py guards."""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any

import pytest
import torch

from binding_bench.binding import readers
from binding_bench.bindprobes import aggregate as bp_agg
from binding_bench.score import score_logprob_batch


class _FakeTokenizer:
    def __init__(self, mapping: dict[str, list[int]]):
        self._map = mapping
        self._inv = {ids[0]: text for text, ids in mapping.items() if ids}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if text in self._map:
            return list(self._map[text])
        return [1, 2]

    def decode(self, ids: list[int]) -> str:
        return self._inv.get(ids[0], f"tok{ids[0]}")


def test_split_tie_credit_dict_order_invariance():
    # Every permutation of a 3-way tie must award identical 1/3 credit
    cands = [("gold", -1.0), ("d1", -1.0), ("d2", -1.0), ("d3", -5.0)]
    for perm in itertools.permutations(cands):
        lps = dict(perm)
        assert readers.split_tie_credit(lps, "gold") == pytest.approx(1.0 / 3.0)
        assert readers._ok({"cand_lps": lps, "gold": "gold"}) == pytest.approx(1.0 / 3.0)

    # Set-binding split-tie credit: 2 of 3 tied candidates are in gold_set -> 2/3
    lps = {"a": -0.5, "b": -0.5, "c": -0.5, "d": -3.0}
    assert readers.split_tie_credit(lps, {"a", "b"}) == pytest.approx(2.0 / 3.0)
    assert readers.split_tie_credit(lps, {"d"}) == pytest.approx(0.0)
    assert readers.split_tie_credit({}, "a") == 0.0


def test_readers_joinlite_decomp_and_register_split_ties():
    # decomp with 2-way tie in both dict orders -> exact 0.5 accuracy
    rows_a = [{"variant": "third", "condition": "0shot", "gold": "cup", "candidates": ["cup", "pen"],
               "cand_lps": {"cup": -1.0, "pen": -1.0}}]
    rows_b = [{"variant": "third", "condition": "0shot", "gold": "cup", "candidates": ["cup", "pen"],
               "cand_lps": {"pen": -1.0, "cup": -1.0}}]
    assert readers.decomp(rows_a)["third/0shot"]["acc"] == pytest.approx(0.5)
    assert readers.decomp(rows_b)["third/0shot"]["acc"] == pytest.approx(0.5)

    # register set-binding hit1 with 2-way tie between one gold and one distractor -> 0.5
    reg_rows = [{
        "construct": "set", "register": "seen", "condition": "0shot", "base_id": "s0",
        "candidates": ["a", "b", "c", "d"], "gold_set": ["a", "b"],
        "cand_lps": {"c": -1.0, "a": -1.0, "b": -4.0, "d": -4.0},
    }]
    out = readers.register(reg_rows)
    assert out["set/seen/0shot"]["hit1"] == pytest.approx(0.5)
    assert out["set/seen/0shot"]["hit1_kappa"] == pytest.approx(0.0)


def test_boot_ci_empty_sequence_returns_nan():
    lo, hi = readers.boot_ci([])
    assert math.isnan(lo) and math.isnan(hi)


def test_bindprobes_aggregate_unified_split_tie_credit():
    def _tied_row(cand_lps: dict[str, float], gold: str = "cup", n_cand: int = 4) -> dict[str, Any]:
        return {
            "model": "m", "item_id": "a0", "family": "attr", "cell_key": "4/last",
            "condition": "3shot", "nshots": 3, "gold": gold, "n_candidates": n_cand,
            "gold_lp": cand_lps[gold], "margin": 0.0, "gold_rank_cand": 2,
            "gold_rank_full": 2, "entropy": 1.0, "prompt_tokens": 10,
            "cand_lps": cand_lps, "top": [], "multi_token_candidates": [],
            "pick": "pen", "error_type": "tie", "error_types": ["tie"],
        }

    # 2-way tie with gold: credit = 0.5 regardless of dict order
    r1 = _tied_row({"cup": -1.0, "pen": -1.0, "lamp": -4.0, "bell": -4.0})
    r2 = _tied_row({"pen": -1.0, "cup": -1.0, "lamp": -4.0, "bell": -4.0})
    m1 = bp_agg.cell_metrics([r1], ("wrong_binding",))
    m2 = bp_agg.cell_metrics([r2], ("wrong_binding",))
    assert m1["acc"] == pytest.approx(0.5)
    assert m2["acc"] == pytest.approx(0.5)
    assert m1["cc_acc"] == pytest.approx((0.5 - 0.25) / 0.75)
    assert m1["err_tie"] == pytest.approx(1.0)

    # Uniform 4-way tie across all 4 candidates -> acc == chance == 0.25 -> cc_acc == 0.0
    r_all = _tied_row({"cup": -1.0, "pen": -1.0, "lamp": -1.0, "bell": -1.0})
    assert bp_agg._acc([r_all]) == pytest.approx(0.25)
    assert bp_agg.cc_point([r_all]) == pytest.approx(0.0)
    pt, lo, hi = bp_agg.cc_acc([r_all, r_all])
    assert pt == pytest.approx(0.0) and lo == pytest.approx(0.0) and hi == pytest.approx(0.0)


def test_score_entropy_guards_neg_inf_logits():
    tok = _FakeTokenizer({"p": [1], " a": [2], " b": [3]})
    vocab = 5

    def logits_fn(batch: torch.Tensor) -> torch.Tensor:
        out = torch.full((batch.shape[0], batch.shape[1], vocab), float("-inf"), dtype=torch.float32)
        # Uniform probability 0.5 on token 2 and token 3; tokens 0, 1, 4 masked with -inf
        out[:, :, 2] = 0.0
        out[:, :, 3] = 0.0
        return out

    res = score_logprob_batch(logits_fn, tok, [{"id": "x", "prompt": "p", "candidates": [" a", " b"]}],
                              top_n=2, device="cpu")
    assert math.isfinite(res[0]["entropy"])
    assert res[0]["entropy"] == pytest.approx(math.log(2.0), abs=1e-6)


def test_score_empty_candidate_raises_value_error():
    tok = _FakeTokenizer({"p": [1], "": [], " a": [2]})

    def logits_fn(batch: torch.Tensor) -> torch.Tensor:
        return torch.zeros((batch.shape[0], batch.shape[1], 5), dtype=torch.float32)

    with pytest.raises(ValueError, match="tokenized to 0 tokens"):
        score_logprob_batch(logits_fn, tok, [{"id": "empty-cand", "prompt": "p", "candidates": ["", " a"]}],
                            top_n=0, device="cpu")


def test_score_warns_on_first_token_bpe_collision():
    tok = _FakeTokenizer({"p": [1], " apple": [2], " apples": [2, 4]})

    def logits_fn(batch: torch.Tensor) -> torch.Tensor:
        return torch.zeros((batch.shape[0], batch.shape[1], 6), dtype=torch.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = score_logprob_batch(logits_fn, tok,
                                  [{"id": "bpe-col", "prompt": "p", "candidates": [" apple", " apples"]}],
                                  top_n=0, device="cpu")
    assert len(res) == 1
    assert any("share first token id 2" in str(w.message) for w in caught)
