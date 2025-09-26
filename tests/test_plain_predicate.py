import polars as pl
from aces.config import PlainPredicateConfig
from datetime import datetime, timedelta

def _toy_df():
    timestamps = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(5)]
    return pl.DataFrame({
        "subject_id": [1,1,2,2,3],
        "timestamp":  timestamps,
        "code": ["LAB//50912//mg/dL","LAB//52546//mg/dL","LAB//50912//mg/dL","OTHER","LAB//52546//mg/dL"],
        "numeric_value": [1.2, 1.4, 1.5, 9.9, 1.29],
    })

def test_single_code_with_range():
    df = _toy_df()
    pred = PlainPredicateConfig("LAB//52546//mg/dL", value_min=1.3, value_min_inclusive=False)
    mask = pred.MEDS_eval_expr()
    out = df.select(mask.alias("hit"))["hit"].to_list()
    # Only the row with code 52546 at 1.4 should be True
    assert out == [False, True, False, False, False]

def test_any_with_range_matches_explicit_or():
    df = _toy_df()
    # any + range
    any_pred = PlainPredicateConfig(
        code={"any": ["LAB//50912//mg/dL","LAB//52546//mg/dL"]},
        value_min=1.3, value_min_inclusive=False
    )
    any_mask = any_pred.MEDS_eval_expr()
    any_out = df.select(any_mask.alias("hit"))["hit"].to_list()

    # explicit per-code OR of leaves (equivalent)
    p1 = PlainPredicateConfig("LAB//50912//mg/dL", value_min=1.3, value_min_inclusive=False).MEDS_eval_expr()
    p2 = PlainPredicateConfig("LAB//52546//mg/dL", value_min=1.3, value_min_inclusive=False).MEDS_eval_expr()
    or_out = df.select(pl.any_horizontal([p1, p2]).alias("hit"))["hit"].to_list()

    assert any_out == or_out == [False, True, True, False, False]

def test_code_null_range_only():
    df = _toy_df()
    # range-only: should ignore code and just threshold numeric_value
    pred = PlainPredicateConfig(code=None, value_min=1.3, value_min_inclusive=False)
    out = df.select(pred.MEDS_eval_expr().alias("hit"))["hit"].to_list()
    assert out == [False, True, True, True, False]  # 1.4, 1.5, 9.9

def test_regex_code():
    df = _toy_df()
    pred = PlainPredicateConfig(code={"regex": r"^LAB//\d+//mg/dL$"})
    out = df.select(pred.MEDS_eval_expr().alias("hit"))["hit"].to_list()
    assert out == [True, True, True, False, True]

