"""The summary view of the workflow listing (#2009)."""

from dw.server.catalog_shape import SUMMARY_VIEW_LIMIT, project_listing


def _details():
    return {
        "a": {
            "summary": "word " * 40,
            "shape": "image",
            "traits": ["chained"],
            "cost": [{"device": "cuda", "minutes": 1}],
        },
        "b": {"summary": "short", "shape": "audio"},
    }


def test_summary_view_is_summary_and_shape_cut_at_the_limit():
    listing = project_listing(_details(), view="summary")
    assert set(listing["a"]) == {"summary", "shape"}
    assert len(listing["a"]["summary"]) <= SUMMARY_VIEW_LIMIT
    assert listing["a"]["summary"].endswith("…")
    assert listing["b"] == {"summary": "short", "shape": "audio"}


def test_compact_view_keeps_the_full_summary():
    listing = project_listing(_details(), view="compact", shape="image")
    assert listing["a"]["summary"] == ("word " * 40)


def test_an_unknown_view_is_refused():
    try:
        project_listing(_details(), view="tiny")
    except ValueError as e:
        assert "summary" in str(e)
    else:
        raise AssertionError("expected ValueError")
