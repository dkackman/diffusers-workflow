# ruff: noqa: F811 - pytest fixtures imported from test_ledger and test_ledger_revised
"""The single-item add (#1977): a request write that sends `item` in place of
`items` appends one new item and keeps every stored item as stored."""

import copy

import pytest

from dw import ledger
from dw.server.api_models_requests import RequestWrite

from .test_ledger import URL, item, plan, refused, server, workspace_root, write  # noqa: F401
from .test_ledger_revised import (  # noqa: F401 - fixtures
    ARGS,
    NEW_ARGS,
    WF,
    Ledger,
    by_key,
    clock,
    items,
    take,
)


def add(revision, new, why="add sfx", **fields):
    return {"item": new, "revision": revision, "why": why, **fields}


def stored(root, request_id="cats"):
    return ledger._load(str(root))[request_id]


@pytest.fixture
def planned(tmp_path):
    """A request at revision 1 with items a and b (b depends on a)."""
    write(tmp_path, plan())
    return tmp_path


# --- the add --------------------------------------------------------------


def test_the_new_item_is_appended_last(planned):
    view = write(planned, add(1, item("sfx", ["a"])))
    assert [i["key"] for i in view["items"]] == ["a", "b", "sfx"]
    assert view["revision"] == 2
    assert [i["key"] for i in stored(planned)["items"]] == ["a", "b", "sfx"]


def test_stored_items_are_kept_byte_for_byte(planned):
    before = copy.deepcopy(stored(planned)["items"])
    write(planned, add(1, item("sfx")))
    assert stored(planned)["items"][:2] == before


def test_title_goal_state_and_prompt_are_kept(tmp_path):
    write(tmp_path, plan(prompt="three cats"))
    before = stored(tmp_path)
    write(tmp_path, add(1, item("sfx")))
    after = stored(tmp_path)
    for field in ("title", "goal", "state", "prompt", "notes", "close_proposal"):
        assert after.get(field) == before.get(field), field


def test_the_new_item_goes_through_item_normalization(planned):
    view = write(planned, add(1, item("sfx", workflow=WF, arguments=ARGS)))
    new = by_key(view)["sfx"]
    assert new["workflow"] == WF
    assert new["arguments"] == ARGS
    assert new["status"] == "planned"
    assert stored(planned)["items"][-1]["changed_at"]


def test_the_add_lands_after_a_dropped_item(tmp_path, clock):
    led = Ledger(tmp_path)
    led.put(items())
    led.jobs.append(take(item_key="b"))
    led.put([items()[0]])  # b has a take: kept as dropped
    view = write(tmp_path, add(led.revision, item("sfx")))
    assert [i["key"] for i in stored(tmp_path)["items"]] == ["a", "b", "sfx"]
    assert by_key(view)["b"]["status"] == "dropped"


def test_no_basis_is_stamped_on_another_revised_accepted_item(tmp_path, clock):
    """Re-running a stored item through normalization would stamp a fresh
    `accepted_basis` and clear its `revised`: the add must not touch it."""
    led = Ledger(tmp_path)
    led.put(items())
    led.jobs.append(take(created=10))
    clock.at(50)
    led.put(items(accepted={"job": "j1"}))
    clock.at(100)
    led.put(items(a_args=NEW_ARGS, accepted={"job": "j1"}))
    before = led.stored("a")
    assert by_key(led.read())["a"]["status"] == "revised"

    clock.at(200)
    write(
        tmp_path,
        add(led.revision, item("sfx")),
        linked_jobs=lambda rid, key: [j for j in led.jobs if j["item"] == key],
        jobs_for=lambda rid: list(led.jobs),
    )
    assert led.stored("a") == before
    assert by_key(led.read())["a"]["status"] == "revised"


def test_depends_on_an_existing_key_passes(planned):
    view = write(planned, add(1, item("sfx", ["a", "b"])))
    assert by_key(view)["sfx"]["depends_on"] == ["a", "b"]


def test_depends_on_an_unknown_key_is_refused(planned):
    before = stored(planned)
    with pytest.raises(ledger.LedgerError) as e:
        write(planned, add(1, item("sfx", ["nope"])))
    assert "nope" in str(e.value)
    assert stored(planned) == before


def test_agent_wrote_at_is_stamped(planned, clock):
    clock.at(500)
    write(planned, add(1, item("sfx")))
    assert stored(planned)["agent_wrote_at"] == ledger._now()


def test_history_names_the_added_item(planned):
    write(planned, add(1, item("sfx"), why="add the sfx bed"))
    entry = stored(planned)["history"][-1]
    assert entry["revision"] == 2
    assert entry["by"] == "agent"
    assert entry["why"] == "add the sfx bed"
    assert entry["at"]
    assert entry["changed"] == {"sfx": ["added"]}


# --- refusals ---------------------------------------------------------------


def test_a_stale_revision_is_409_with_the_current_one(planned):
    e = refused(planned, add(0, item("sfx")), code="stale_revision")
    assert e.status == 409
    assert e.detail()["current_revision"] == 1


def test_a_missing_request_is_404_and_never_created(tmp_path):
    e = refused(tmp_path, add(0, item("sfx")), code="unknown_request")
    assert e.status == 404
    assert "cats" not in ledger._load(str(tmp_path))


def test_a_closed_request_is_422(planned):
    write(planned, plan(revision=1, state="done"), by="user")
    e = refused(planned, add(2, item("sfx")), code="request_closed")
    assert e.status == 422


def test_a_live_key_already_stored_is_422(planned):
    e = refused(planned, add(1, item("a")), code="item_exists")
    assert e.status == 422


def test_a_dropped_key_already_stored_is_422(tmp_path, clock):
    led = Ledger(tmp_path)
    led.put(items())
    led.jobs.append(take(item_key="b"))
    led.put([items()[0]])
    e = refused(tmp_path, add(led.revision, item("b")), code="item_exists")
    assert e.status == 422


@pytest.mark.parametrize(
    "field, value",
    [
        ("title", "x"),
        ("goal", "x"),
        ("state", "open"),
        ("prompt", "x"),
        ("notes", []),
        ("close_proposal", None),
        ("purge", ["a"]),
        ("items", [item("c")]),
    ],
)
def test_any_other_field_is_422(planned, field, value):
    before = stored(planned)
    e = refused(planned, add(1, item("sfx"), **{field: value}))
    assert e.status == 422
    assert field in str(e)
    assert stored(planned) == before


def test_a_dropped_item_is_refused(planned):
    e = refused(planned, add(1, item("sfx", dropped=True)))
    assert e.status == 422


def test_neither_item_nor_items_is_422(planned):
    e = refused(planned, {"revision": 1, "why": "nothing", "title": "t", "goal": "g"})
    assert e.status == 422


def test_max_items_counts_the_new_one(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "MAX_ITEMS", 2)
    write(tmp_path, plan())
    before = stored(tmp_path)
    with pytest.raises(ledger.LedgerError) as e:
        write(tmp_path, add(1, item("sfx")))
    assert "at most 2" in str(e.value)
    assert stored(tmp_path) == before


def test_the_file_size_cap_holds(planned, monkeypatch):
    monkeypatch.setattr(ledger, "MAX_FILE_BYTES", 10)
    e = refused(planned, add(1, item("sfx")), code="ledger_too_large")
    assert e.status == 413


# --- over REST ----------------------------------------------------------------


def test_request_write_takes_item_alone():
    body = RequestWrite(item={"key": "sfx", "title": "s"}, revision=1, why="w")
    assert body.model_dump(exclude={"by"}, exclude_unset=True) == {
        "item": {"key": "sfx", "title": "s"},
        "revision": 1,
        "why": "w",
    }


class TestRoute:
    def test_put_with_item_appends(self, server):
        with server() as client:
            assert client.put(f"{URL}/cats", json=plan()).status_code == 200
            r = client.put(f"{URL}/cats", json=add(1, item("sfx", ["a"])))
            assert r.status_code == 200, r.text
            assert [i["key"] for i in r.json()["items"]] == ["a", "b", "sfx"]

    def test_put_with_an_existing_key_is_item_exists(self, server):
        with server() as client:
            client.put(f"{URL}/cats", json=plan())
            r = client.put(f"{URL}/cats", json=add(1, item("a")))
            assert r.status_code == 422
            assert "item_exists" in r.text

    def test_put_with_item_on_a_missing_request_is_404(self, server):
        with server() as client:
            r = client.put(f"{URL}/cats", json=add(0, item("sfx")))
            assert r.status_code == 404
            assert "unknown_request" in r.text

    @pytest.mark.parametrize(
        "body",
        [
            {**plan(), "item": item("sfx")},  # both
            {"revision": 1, "why": "w", "title": "t", "goal": "g"},  # neither
            add(1, item("sfx"), title="t"),  # a whole-plan field
        ],
    )
    def test_put_refuses_a_mixed_or_empty_body(self, server, body):
        with server() as client:
            client.put(f"{URL}/cats", json=plan())
            r = client.put(f"{URL}/cats", json=body)
            assert r.status_code == 422, r.text


# --- a list of new items (#2084) -----------------------------------------------


def test_a_list_appends_every_item_at_one_revision_in_order(planned):
    view = write(planned, add(1, [item("x"), item("y", ["x"]), item("z", ["a"])]))
    assert view["revision"] == 2
    assert [i["key"] for i in view["items"]] == ["a", "b", "x", "y", "z"]
    after = stored(planned)
    assert [i["key"] for i in after["items"]] == ["a", "b", "x", "y", "z"]
    entry = after["history"][-1]
    assert entry["revision"] == 2
    assert entry["changed"] == {"x": ["added"], "y": ["added"], "z": ["added"]}
    assert len(after["history"]) == 2


def test_a_key_twice_in_the_list_is_refused_and_nothing_is_written(planned):
    before = stored(planned)
    e = refused(planned, add(1, [item("x"), item("x")]), code="duplicate_item")
    assert e.status == 422
    assert "'x'" in str(e)
    assert stored(planned) == before


def test_a_stored_key_in_the_list_is_refused_and_nothing_is_written(planned):
    before = stored(planned)
    e = refused(planned, add(1, [item("x"), item("b")]), code="item_exists")
    assert e.status == 422
    assert "'b'" in str(e)
    assert stored(planned) == before


def test_a_bad_item_in_the_list_writes_nothing(planned):
    before = stored(planned)
    refused(planned, add(1, [item("x"), item("y", ["nope"])]))
    assert stored(planned) == before


@pytest.mark.parametrize("value", [[], ["x"], [item("x"), 3]])
def test_an_empty_list_or_a_non_object_is_refused(planned, value):
    before = stored(planned)
    e = refused(planned, add(1, value))
    assert e.status == 400
    assert stored(planned) == before


def test_a_one_item_list_is_the_same_as_one_object(tmp_path):
    one, listed = tmp_path / "one", tmp_path / "listed"
    for root, new in ((one, item("sfx")), (listed, [item("sfx")])):
        root.mkdir()
        write(root, plan())
        write(root, add(1, new))

    def strip(r):
        return [{k: v for k, v in i.items() if k != "changed_at"} for i in r["items"]]

    assert strip(stored(one)) == strip(stored(listed))


def test_request_write_takes_a_list_of_items():
    body = RequestWrite(item=[{"key": "x"}, {"key": "y"}], revision=1, why="w")
    assert body.model_dump(exclude={"by"}, exclude_unset=True)["item"] == [
        {"key": "x"},
        {"key": "y"},
    ]


class TestRouteList:
    def test_put_with_a_list_appends_them_all(self, server):
        with server() as client:
            assert client.put(f"{URL}/cats", json=plan()).status_code == 200
            r = client.put(f"{URL}/cats", json=add(1, [item("x"), item("y")]))
            assert r.status_code == 200, r.text
            assert r.json()["revision"] == 2
            assert [i["key"] for i in r.json()["items"]] == ["a", "b", "x", "y"]

    def test_put_with_a_repeated_key_is_duplicate_item(self, server):
        with server() as client:
            client.put(f"{URL}/cats", json=plan())
            r = client.put(f"{URL}/cats", json=add(1, [item("x"), item("x")]))
            assert r.status_code == 422
            assert "duplicate_item" in r.text
            assert client.get(f"{URL}/cats").json()["revision"] == 1
