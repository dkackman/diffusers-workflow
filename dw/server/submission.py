"""Submission: where a job may run, and recording and queuing one.

`Submission` is a mixin of `JobManager` (`dw/server/jobs.py`), as `Dispatcher`
and `Reruns` are: its methods read the manager's slots, lock and queue. The
fit and affinity rules it delegates to are `dw/server/pool.py`'s. Admission
happens first (`dw/server/admission.py`); `submit` does not re-check.
"""

import os
import logging

from ..worker_protocol import workflow_identity
from ..security import (
    validate_output_path,
)
from . import pool
from .job_record import (
    ACK_NONE,
    QUEUED,
    Job,
)

logger = logging.getLogger("dw")


class SubmissionRefused(Exception):
    """The server is not taking jobs right now (a dw update is replacing the
    engine); a route answers it with 409."""


def _request_spec(workflow_path, workflow, base_dir, admitted):
    """The request as its caller made it, the start of a job's spec: kept
    for a rerun (which admits afresh) and for `definition()`."""
    if workflow_path is not None:
        return {"workflow_path": workflow_path, "source": "path"}
    # Without one, the directory admission resolved relative paths against -
    # the synthetic file_spec's own - kept so a rerun admits against the same
    # directory
    return {
        "workflow": workflow,
        "base_dir": base_dir or os.path.dirname(admitted.file_spec),
        "source": "inline",
    }


class Submission:
    """JobManager's routing, fit checks and submit."""

    # ------------------------------------------------------------- affinity

    @staticmethod
    def identity_of(source, file_spec, definition):
        """The workflow identity a worker caches by - the worker's own rule,
        `worker_protocol.workflow_identity`."""
        return workflow_identity(source, file_spec, definition)

    def _job_identity(self, job):
        spec = job.spec
        return self.identity_of(
            spec.get("source"), spec.get("file_spec"), spec.get("definition")
        )

    def slot_for(self, device):
        """The slot running `device` ('cuda:1'), or raise ValueError naming
        the cards this server has (pool.slot_for)."""
        return pool.slot_for(self.slots, device)

    def pin_for(self, device):
        """The card ('cuda:1') a request's `device` pins its job to, in
        the form `slot.ordinal()` gives, or None when it names none.
        Raises ValueError - a 400 at the route - naming the server's
        cards for a card it has no worker on, or a string that is no
        device (pool.slot_for)."""
        if device is None or not str(device).strip():
            return None
        return self.slot_for(str(device).strip()).ordinal()

    def route(self, identity=None, need=None, device=None):
        """The slot a job with `identity` and VRAM `need` (admission's
        `vram_need`) would be dispatched to now: a free card it fits when
        there is one, else the card it would wait for. What a cache probe
        and a plan's estimate ask about. `device` - a card `pin_for`
        normalized - is the one a pinned job runs on, so it is the answer
        whatever else is free (#2062); an unknown card raises ValueError
        naming the cards (pool.slot_for)."""
        if device is not None:
            return self.slot_for(device)
        need = pool.dispatch_need(self.slots, need)
        with self._lock:
            fitting = [slot for slot in self.slots if slot.fits(need)] or self.slots
            free = [slot for slot in fitting if slot.current_job_id is None]
            return pool.choose_slot(free or fitting, identity)

    # ------------------------------------------------------------- VRAM fit

    def largest_ceiling(self):
        """(GB, label) of the largest card here (pool.largest_ceiling)."""
        return pool.largest_ceiling(self.slots)

    def smallest_card_gb(self):
        """The smallest card here, in GB, or None (pool.smallest_card_gb)."""
        return pool.smallest_card_gb(self.slots)

    def largest_ceiling_gb(self):
        """The most VRAM any card here can be held to, or None
        (pool.largest_ceiling_gb)."""
        return pool.largest_ceiling_gb(self.slots)

    def _unfit_message(self, need):
        """Why no card here can ever run a job needing `need`, or None
        (pool.unfit_message)."""
        return pool.unfit_message(self.slots, need)

    def check_fits(self, admission, device=None):
        """Raise ValueError - a 400 at the route - for a request that is
        not admissible, or too big for every card here, or for the card
        `device` pins it to (pool.check_fits)."""
        pool.check_fits(self.slots, admission, device=device)

    def pinned_refusal(self, admission, device):
        """Why the card `device` pins the job to cannot run it, or None
        (pool.pinned_refusal)."""
        return pool.pinned_refusal(self.slots, admission, device)

    # ------------------------------------------------------------- submission

    def _check_submission(self, workflow_path, workflow):
        """Refuse a submission while jobs are refused (SubmissionRefused) or
        one naming neither or both of a path and a definition (ValueError)."""
        refusal = self.submission_refusal() if self.submission_refusal else None
        if refusal:
            raise SubmissionRefused(refusal)
        if (workflow_path is None) == (workflow is None):
            raise ValueError("Provide exactly one of workflow_path or workflow")

    def _job_spec(
        self,
        admitted,
        *,
        workflow_path,
        workflow,
        arguments,
        base_dir,
        workflow_dir,
        output_dir,
        asset_dir,
        workspace,
        catalog_name,
        acknowledged,
        acknowledged_cost,
        warnings,
        device,
        preferences,
        note,
        rerun_of,
        overrides,
        request,
        item,
    ):
        """The job's recorded spec: the admitted snapshot plus the request."""

        confinement = workflow_dir or self.workflow_dir
        job_output_dir = (
            validate_output_path(output_dir, None) if output_dir else self.output_dir
        )
        os.makedirs(job_output_dir, exist_ok=True)

        spec = _request_spec(workflow_path, workflow, base_dir, admitted)
        # The snapshot admission checked: what the worker builds and runs
        spec["definition"] = admitted.workflow_definition
        spec["file_spec"] = admitted.file_spec
        spec["workflow_name"] = admitted.name
        spec["arguments"] = arguments
        spec["workflow_dir"] = confinement

        # Which workspace this job runs in, and the roots that follow from
        # it - recorded on the job so history, the worker command and a
        # rerun all agree without re-deriving them
        spec["workspace"] = workspace
        spec["catalog_name"] = catalog_name
        # The acknowledgement form travels with the job so history can say
        # whether this run was consented to at its actual size (#85)
        spec["acknowledged"] = acknowledged
        if acknowledged_cost is not None:
            spec["acknowledged_cost"] = acknowledged_cost
        spec["output_dir"] = job_output_dir
        spec["warnings"] = list(warnings or [])
        # Each recorded only when given
        optional = dict(asset_dir=asset_dir, note=note, rerun_of=rerun_of)
        optional["device"] = device
        optional["overrides"] = overrides
        optional["preferences"] = preferences
        if request and item:  # admission checked it; a rerun's, `rerun` warns on
            optional.update(request=request, item=item)
        spec.update({key: value for key, value in optional.items() if value})
        return spec

    def _enqueue_record(
        self,
        spec,
        *,
        vram_need,
        host_ram_need,
        repos_named,
        preferred_device,
        device,
    ):
        """Open the job's row and register its needs; the job, not yet queued."""
        job = Job(spec)
        job.host_ram_need = host_ram_need
        job.repos_named = list(repos_named or [])
        job.server_instance = self.instance
        # Its row before anyone can see it: no outcome is written first (#1220)
        self._record_open(job)
        with self._lock:
            self.jobs[job.id] = job
            # A pinned job's need is read against its card alone: a soft
            # figure that card misses must not strand it there
            cards = [self.slot_for(device)] if device else self.slots
            self._needs[job.id] = pool.dispatch_need(cards, vram_need)
            if host_ram_need:
                self._host_needs[job.id] = host_ram_need[0]
            if preferred_device:
                self._preferred[job.id] = preferred_device
            if device:
                self._pinned[job.id] = device
        return job

    def submit(
        self,
        *,
        admitted,
        workflow_path=None,
        workflow=None,
        arguments=None,
        base_dir=None,
        workflow_dir=None,
        output_dir=None,
        asset_dir=None,
        workspace=None,
        catalog_name=None,
        acknowledged=ACK_NONE,
        acknowledged_cost=None,
        warnings=None,
        vram_need=None,
        host_ram_need=None,
        repos_named=None,
        preferences=None,
        preferred_device=None,
        device=None,
        note=None,
        rerun_of=None,
        overrides=None,
        request=None,
        item=None,
    ):
        """Record a job request and queue it.

        Callers admit first (`dw.server.admission.admit`) and pass the
        admitted Workflow as `admitted`. submit records and queues; it does
        not re-check. The job carries admission's snapshot - its definition,
        file_spec and name - and the worker runs that, so a file edited
        while the job waits runs as it was admitted. Raises ValueError only
        when the request names neither or both of `workflow_path` and
        `workflow`.

        `workflow_dir` overrides this job's confinement root for a workflow
        that lives outside the writable directory - an example or a builtin,
        which the caller has already resolved against the search path. The
        worker confines the job's file_spec to whatever this job records, so
        the override travels with the job rather than widening the manager.

        `output_dir`, `asset_dir` and `workspace` name which workspace this
        job runs in. They travel with the job for the same reason: one
        server holds several workspaces, and the process-wide roots would
        make every job belong to whichever one was configured at startup.

        `catalog_name` is the listing name the caller resolved `workflow_path`
        from, kept for history; None for an inline definition.

        `acknowledged` is the form of cost acknowledgement the caller gave
        (none/boolean/bound) and `acknowledged_cost` the bound object - both
        recorded, neither checked here; the route checks (#85).

        `warnings` are the admission's (`Admission.warnings`) - every warning
        /api/validate reports for this request - recorded on the job.

        `vram_need` is the admission's (`Admission.vram_need`): the job
        starts only on a card with that much VRAM (`check_fits` has already
        refused one no card here holds).

        `host_ram_need` is the admission's (`Admission.host_ram_need`): the
        host RAM the run is projected to hold at its peak, kept on the job
        as `job.host_ram_need` (#869). The job waits to start while the
        host cannot hold it beside the running jobs (`_host_ram_wait`).

        `repos_named` is the admission's (`Admission.repos_named`): the Hub
        repos the run names, stamped in dw/model_use.py when its run starts
        (`_run_on`, #1445). A job cancelled while queued stamps none.

        `preferences` is the admission's (`Admission.preferences`): what each
        'preference:' step resolved to, by pin key. The worker replays it
        rather than resolving again, and a rerun carries it (dw/preferences.py).

        `preferred_device` is the card ('cuda:1') the job goes to when that
        card is free and fits it - a rerun's original card (`rerun`).
        `device` is the card the job is pinned to (`pin_for`, #2062): it
        starts only there, waiting for it even while another card is free,
        and the pin outranks `preferred_device` and a warm worker. Kept in
        the spec, so a rerun copies it.

        `note` is the run's note, already cleaned (`admitted_note`): kept on
        the job and written into the run directory when the run opens.
        `request` and `item` link the job to a requests-ledger item (#1458).

        `rerun_of` is the job this one reruns, recorded so the list can say so;
        `overrides` the variables the rerun changed, recorded beside it.

        `workflow_path`, `workflow` and `base_dir` are the request as the
        caller made it, kept for a rerun (which admits afresh) and for
        `definition()`; the snapshot is not persisted.
        """
        self._check_submission(workflow_path, workflow)
        spec = self._job_spec(
            admitted,
            workflow_path=workflow_path,
            workflow=workflow,
            arguments=arguments or {},
            base_dir=base_dir,
            workflow_dir=workflow_dir,
            output_dir=output_dir,
            asset_dir=asset_dir,
            workspace=workspace,
            catalog_name=catalog_name,
            acknowledged=acknowledged,
            acknowledged_cost=acknowledged_cost,
            warnings=warnings,
            device=device,
            preferences=preferences,
            note=note,
            rerun_of=rerun_of,
            overrides=overrides,
            request=request,
            item=item,
        )
        job = self._enqueue_record(
            spec,
            vram_need=vram_need,
            host_ram_need=host_ram_need,
            repos_named=repos_named,
            preferred_device=preferred_device,
            device=device,
        )
        job.add_event({"event": "job_status", "status": QUEUED})
        with self._wake:
            self._pending.append(job.id)
            self._wake.notify()
        logger.info(f"Queued job {job.id} for workflow {job.workflow_name}")
        self._changed(job)
        return job
