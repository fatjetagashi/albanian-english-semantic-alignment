import pytest

from scripts.analyze_predictions import summarize


def test_analysis_reconciles_gained_and_lost_hits_and_rejects_stale_ranks():
    rows = [
        {
            "source": "same", "gold": "same",
            "procrustes_rank": "2", "rcsls_rank": "1",
            "procrustes_top5": "other | same", "rcsls_top5": "same | other",
        },
        {
            "source": "shqip", "gold": "english | alternative",
            "procrustes_rank": "1", "rcsls_rank": "6",
            "procrustes_top5": "english | other",
            "rcsls_top5": "other | word | third | fourth | fifth",
        },
    ]
    result = summarize(rows)
    assert result["new_top_one_hits"] == result["lost_top_one_hits"] == 1
    assert result["all"]["queries"] == 2
    assert result["identical_source_is_gold"]["rcsls"]["hits_1"] == 1
    assert result["multiple_gold"]["procrustes"]["hits_1"] == 1
    rows[0]["rcsls_rank"] = "2"
    with pytest.raises(ValueError, match="inconsistent displayed rank"):
        summarize(rows)
