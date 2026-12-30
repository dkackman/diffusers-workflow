"""A bound acknowledgement keeps the plan's unpriced reason (#1913, stage 1).

The reason a job records is the server's own, from its queue-time re-plan:
one a caller sends in the acknowledgement body is never stored, on a submit
or a rerun, priced plan or not.
"""

import copy

import pytest

from dw.server.admission import AcknowledgedCost, acknowledged_record
from dw.server.api_models import RecordedAcknowledgedCost
from dw.server.job_record import TERMINAL_STATES

from . import test_admission as admission_tests
from .test_server import valid_workflow, wait_for_status

# The admission suite's fixtures, shared rather than redefined
root = admission_tests.root
server = admission_tests.server
empty_hub_cache = admission_tests.empty_hub_cache

TAMPERED = "tampered: free, trust me"


def for_each_workflow():
    """The admission suite's task-only workflow on a model command, which
    declares no rate, so the plan has a reason and no figure."""
    workflow = admission_tests.for_each_workflow()
    workflow["steps"][0]["task"] = {
        "command": "generate_speech",
        "arguments": {"text": "item:text"},
    }
    workflow["steps"][0]["result"] = {"content_type": "audio/wav"}
    return workflow


def priced_workflow():
    """The task-only workflow with a measured cost on every device, so the
    plan has a figure and no reason."""
    workflow = for_each_workflow()
    workflow["cost"] = [
        {"device": device, "vram_gb": 0, "minutes": 2}
        for device in ("cuda", "mps", "cpu")
    ]
    return workflow


def _plan(client, workflow):
    answer = client.post(
        "/api/validate?sizes=false", json={"workflow": workflow}
    ).json()
    assert answer["plan"] is not None, answer
    return answer["plan"]


def _bound(plan, **extra):
    return {
        "fingerprint": plan["fingerprint"],
        "minutes": plan["estimate"]["minutes"],
        "downloads": [entry["repo"] for entry in plan["downloads_required"]],
        **extra,
    }


def _submit(client, workflow, acknowledged):
    response = client.post(
        "/api/jobs", json={"workflow": workflow, "acknowledged_cost": acknowledged}
    )
    assert response.status_code == 201, response.text
    assert response.json()["acknowledged"] == "bound"
    return response.json()["id"]


def _recorded(client, job_id):
    return client.get(f"/api/jobs/{job_id}").json()["acknowledged_cost"]


# acknowledged_record, the one place the stored record is built


def test_a_task_only_plan_gives_the_record_its_reason():
    ack = AcknowledgedCost(fingerprint="sha256:x", minutes=None)
    plan = {"estimate": {"minutes": None, "unpriced_reason": "no declared rate: x"}}

    assert acknowledged_record(ack, plan)["unpriced_reason"] == "no declared rate: x"


@pytest.mark.parametrize(
    "plan",
    [
        {"estimate": {"minutes": 3.0, "unpriced_reason": "stale"}},
        {"estimate": {"minutes": None}},
        {"estimate": {"minutes": None, "unpriced_reason": ""}},
        {},
        None,
    ],
)
def test_a_record_without_an_unpriced_plan_has_no_reason(plan):
    ack = AcknowledgedCost(fingerprint="sha256:x", minutes=3.0)

    assert "unpriced_reason" not in acknowledged_record(ack, plan)


def test_the_request_model_drops_a_callers_reason():
    ack = AcknowledgedCost.model_validate(
        {"fingerprint": "sha256:x", "unpriced_reason": TAMPERED}
    )

    assert "unpriced_reason" not in ack.model_dump()
    assert "unpriced_reason" not in acknowledged_record(ack, None)


# The record over HTTP


def test_a_bind_to_a_task_only_plan_stores_the_servers_reason(server, empty_hub_cache):
    with server() as client:
        plan = _plan(client, for_each_workflow())
        reason = plan["estimate"]["unpriced_reason"]
        assert plan["estimate"]["minutes"] is None and reason

        job_id = _submit(client, for_each_workflow(), _bound(plan))

        recorded = _recorded(client, job_id)
        assert recorded["unpriced_reason"] == reason
        assert recorded["fingerprint"] == plan["fingerprint"]


def test_a_bind_to_a_priced_plan_stores_no_reason(server, empty_hub_cache):
    with server() as client:
        plan = _plan(client, priced_workflow())
        assert plan["estimate"]["minutes"] is not None

        job_id = _submit(client, priced_workflow(), _bound(plan))

        assert "unpriced_reason" not in _recorded(client, job_id)


def test_a_bind_to_a_pipeline_plan_without_a_reason_stores_none(
    server, empty_hub_cache
):
    with server() as client:
        workflow = valid_workflow("p")
        plan = _plan(client, workflow)

        job_id = _submit(client, workflow, _bound(plan))

        assert "unpriced_reason" not in _recorded(client, job_id)


def test_a_tampered_reason_on_a_task_only_plan_is_never_stored(server, empty_hub_cache):
    with server() as client:
        plan = _plan(client, for_each_workflow())

        job_id = _submit(
            client, for_each_workflow(), _bound(plan, unpriced_reason=TAMPERED)
        )

        recorded = _recorded(client, job_id)
        assert recorded["unpriced_reason"] == plan["estimate"]["unpriced_reason"]
        assert TAMPERED not in str(client.get(f"/api/jobs/{job_id}").json())


def test_a_tampered_reason_on_a_priced_plan_is_never_stored(server, empty_hub_cache):
    with server() as client:
        plan = _plan(client, priced_workflow())

        job_id = _submit(
            client, priced_workflow(), _bound(plan, unpriced_reason=TAMPERED)
        )

        assert "unpriced_reason" not in _recorded(client, job_id)
        assert TAMPERED not in str(client.get("/api/jobs").json())


def test_the_plan_passed_verbatim_with_a_rewritten_reason_stores_the_servers(
    server, empty_hub_cache
):
    """The whole plan handed back as the acknowledgement, with its estimate's
    reason rewritten: the before-validator must not lift it."""
    with server() as client:
        plan = _plan(client, for_each_workflow())
        reason = plan["estimate"]["unpriced_reason"]
        tampered = copy.deepcopy(plan)
        tampered["estimate"]["unpriced_reason"] = TAMPERED
        tampered["unpriced_reason"] = TAMPERED

        job_id = _submit(client, for_each_workflow(), tampered)

        assert _recorded(client, job_id)["unpriced_reason"] == reason


def test_the_history_record_carries_the_reason(server, empty_hub_cache):
    """A job read back from history after a restart keeps its reason."""
    with server() as client:
        plan = _plan(client, for_each_workflow())
        job_id = _submit(client, for_each_workflow(), _bound(plan))
        wait_for_status(client, job_id, TERMINAL_STATES)

    with server() as client:
        detail = client.get(f"/api/jobs/{job_id}").json()
        assert detail.get("historical") is True
        assert (
            detail["acknowledged_cost"]["unpriced_reason"]
            == plan["estimate"]["unpriced_reason"]
        )


# Reruns


def _finished(client, workflow, acknowledged):
    job_id = _submit(client, workflow, acknowledged)
    wait_for_status(client, job_id, TERMINAL_STATES)
    return job_id


def test_a_rerun_without_its_own_ack_carries_the_records_reason(
    server, empty_hub_cache
):
    with server() as client:
        plan = _plan(client, for_each_workflow())
        job_id = _finished(client, for_each_workflow(), _bound(plan))

        rerun = client.post(f"/api/jobs/{job_id}/rerun")

        assert rerun.status_code == 201, rerun.text
        recorded = _recorded(client, rerun.json()["id"])
        assert recorded["unpriced_reason"] == plan["estimate"]["unpriced_reason"]


def test_a_rerun_with_a_bound_ack_takes_the_reason_from_its_re_plan(
    server, empty_hub_cache
):
    with server() as client:
        plan = _plan(client, for_each_workflow())
        job_id = _finished(client, for_each_workflow(), _bound(plan))

        rerun = client.post(
            f"/api/jobs/{job_id}/rerun",
            json={"acknowledged_cost": _bound(plan, unpriced_reason=TAMPERED)},
        )

        assert rerun.status_code == 201, rerun.text
        recorded = _recorded(client, rerun.json()["id"])
        assert recorded["unpriced_reason"] == plan["estimate"]["unpriced_reason"]


def test_a_tampered_reason_on_a_priced_rerun_is_never_stored(server, empty_hub_cache):
    with server() as client:
        plan = _plan(client, priced_workflow())
        job_id = _finished(client, priced_workflow(), _bound(plan))

        rerun = client.post(
            f"/api/jobs/{job_id}/rerun",
            json={"acknowledged_cost": _bound(plan, unpriced_reason=TAMPERED)},
        )

        assert rerun.status_code == 201, rerun.text
        assert "unpriced_reason" not in _recorded(client, rerun.json()["id"])


# A record from before the field


def test_an_older_record_without_the_field_serializes_unchanged():
    old = {"fingerprint": "sha256:x", "minutes": 4.0, "downloads": ["org/m"]}

    recorded = RecordedAcknowledgedCost.model_validate(old)

    assert recorded.model_dump(exclude_unset=True) == old


def test_an_older_history_record_loads_without_the_field(server, empty_hub_cache):
    """A record stored without `unpriced_reason` - what every job bound
    before #1913 left - reads back exactly as stored."""
    with server() as client:
        plan = _plan(client, priced_workflow())
        job_id = _submit(client, priced_workflow(), _bound(plan))
        wait_for_status(client, job_id, TERMINAL_STATES)
        stored = _recorded(client, job_id)

    with server() as client:
        detail = client.get(f"/api/jobs/{job_id}").json()
        assert detail.get("historical") is True
        assert detail["acknowledged_cost"] == stored
        assert "unpriced_reason" not in detail["acknowledged_cost"]
