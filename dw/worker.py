"""
Persistent worker process for workflow execution.
Keeps models loaded in GPU memory across multiple runs.
"""

import os
import sys
import queue
import logging
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Dict, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dw import workflow_probes
from dw import workflow_run
from dw.workflow import workflow_from_snapshot
from dw.step_cache import step_cache
from dw.assets import activate_asset_dir, asset_library, deactivate_asset_dir
from dw import preferences
from dw.path_redaction import redact_event, redact_paths
from dw.log_setup import setup_logging, set_log_level
from dw.settings import load_settings, resolve_path
from dw.events import RunContext, WorkflowCancelled
from dw import (
    clear_library_tensor_caches,
    configure_torch,
    device_memory_stats,
    empty_device_cache,
    get_device_type,
    torch_flags_report,
)
from dw.worker_protocol import (
    poisons_cuda_context,
    Cancelled,
    Failed,
    MemoryCleared,
    CommittedPeak,
    MemoryInfo,
    MemoryStatusReply,
    Output,
    ProbeCacheReply,
    Progress,
    Succeeded,
    WorkerCrashed,
    WorkflowLoaded,
    workflow_identity,
)
from dw.host_memory import (
    host_memory_fields,
    host_memory_stats,
    pinned_host_memory_fields,
    release_host_caches,
    CommittedPeakSampler,
)


def _mb(value):
    """A host memory reading for a message, or 'unknown' where the platform
    could not take one."""
    return f"{value:.0f} MB" if value is not None else "unknown"


def _job_scoped_peak_rss_mb(info, baseline_peak_mb, baseline_rss_mb, running_max_mb):
    """The peak this job added on top of what the worker already held (#272),
    as a running max across the job's readings (#457).

    `host_memory_peak_rss_mb` is `ru_maxrss` - process-lifetime, never reset.
    `baseline_peak_mb` is that figure and `baseline_rss_mb` the worker's
    resident size, both read at this job's first phase boundary. Only when
    the job raises the mark did the process provably reach it during this
    job, and the job's figure is then the new mark minus that starting
    resident size - not minus the old mark, which an earlier job left and
    which made the same job report less in a used worker (#1754). The
    resident size itself is left out: in a warm worker it is the cached
    models, which the host-RAM gate already sees as used RAM (#1288). A job
    that never raises the mark has no peak to report: it returns
    `running_max_mb` unchanged (None when nothing grew), and a null peak is
    left out of the projection. `running_max_mb` is the highest value this
    function has returned for this job so far; a peak must not fall between
    readings.
    """
    peak = info.get("host_memory_peak_rss_mb")
    if peak is None or baseline_peak_mb is None or baseline_rss_mb is None:
        return running_max_mb
    if peak <= baseline_peak_mb:
        return running_max_mb
    candidate = peak - baseline_rss_mb
    if running_max_mb is None or candidate > running_max_mb:
        return candidate
    return running_max_mb


logger = logging.getLogger("dw.worker")

# Memory management constants
MEMORY_GROWTH_THRESHOLD_MB = 500  # Warn if GPU memory grows by more than this

# How often (in seconds) the main loop wakes up to check whether the parent
# process is still alive when no command has arrived. Short enough that an
# orphaned worker exits promptly, long enough to avoid busy-waiting.
COMMAND_POLL_TIMEOUT_SECONDS = 5


@dataclass
class _Job:
    """What one _handle_execute has built so far. Each field is bound before
    the phase that fills it, so the failure path reads whatever the run got
    as far as setting."""

    workflow: Any = None
    context: Optional[RunContext] = None
    asset_token: Any = None
    preference_token: Any = None
    baseline_peak_rss_mb: Optional[float] = None
    baseline_rss_mb: Optional[float] = None
    job_peak_rss_mb: Optional[float] = None


class WorkflowWorker:
    """
    Persistent worker that keeps workflows and models loaded in memory.
    Monitors workflow file for changes and reloads when necessary.
    """

    def __init__(self, command_queue, result_queue, log_level="INFO"):
        """
        Initialize the worker with communication queues.

        Args:
            command_queue: Queue for receiving commands from the parent process
            result_queue: Queue for sending results back to the parent process
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.command_queue = command_queue
        self.result_queue = result_queue

        # Capture the parent PID at startup so the main loop can detect
        # orphaning (parent died/was killed without sending "shutdown") and
        # exit cleanly instead of blocking forever on the command queue.
        self.parent_pid = os.getppid()

        # Log to the same file the rest of dw uses - the worker is a separate
        # process, and ConcurrentRotatingFileHandler exists to share it safely
        settings = load_settings()
        setup_logging(resolve_path(settings.log_filename), log_level)

        # The PyTorch settings (TF32, cuDNN) belong to this process, and
        # startup() runs only in the parent, which runs no pipeline - so
        # the worker applies them itself, before it loads anything (#1229),
        # for the card it is pinned to
        self.settings = settings
        configure_torch(settings, get_device_type())
        # Whether this process has narrated the flags it ran a job with yet
        self.torch_flags_reported = False

        # Workflow state. Identity (path, or id for inline definitions) decides
        # when the model cache is dropped wholesale - switching workflows frees
        # the old one's models before the new one loads
        self.workflow_identity = None
        self.pending_shutdown = False

        # Pipeline cache - persists across runs
        self.loaded_pipelines = {}
        self.shared_components = {}
        # Last run's step name -> pipeline cache key. Carried across commands
        # so a rerun of the SAME workflow whose arguments changed what a step
        # loads (a different LoRA scale, canvas or step count all change the
        # identity) releases the old stack before the new one loads. Held on
        # the worker rather than on the Workflow because a command builds a
        # fresh Workflow every time, which is why the release never fired
        # between jobs (#150)
        self.prior_step_keys = {}

        # Memory tracking
        self.run_count = 0
        self.last_memory_mb = 0

        logger.info("Worker process initialized")

    def run(self):
        """
        Main worker loop - processes commands until shutdown.
        """
        logger.info("Worker entering command loop")

        try:
            while True:
                command = None
                try:
                    # Wait for a command from the parent process, but poll with a
                    # timeout rather than blocking forever. If nothing
                    # arrives, check whether the parent process is still
                    # alive - if it has died (e.g. crashed or was killed)
                    # without sending "shutdown", we'd otherwise sit here
                    # forever as an orphaned, unkillable-by-normal-means
                    # child. Exit cleanly instead.
                    try:
                        command = self.command_queue.get(
                            timeout=COMMAND_POLL_TIMEOUT_SECONDS
                        )
                    except queue.Empty:
                        if self._parent_is_dead():
                            logger.info(
                                f"Parent process (pid {self.parent_pid}) is gone - "
                                "worker exiting"
                            )
                            break
                        continue

                    command_type = command.get("type")

                    logger.debug(f"Received command: {command_type}")

                    if command_type == "execute":
                        self._handle_execute(command)
                        if self.pending_shutdown:
                            self._handle_shutdown()
                            break
                    elif command_type == "cancel":
                        # Nothing running - a cancel that raced the run's end
                        logger.debug("Ignoring cancel with no workflow running")
                    elif command_type == "shutdown":
                        self._handle_shutdown()
                        break
                    elif command_type == "clear_memory":
                        self._handle_clear_memory(command)
                    elif command_type == "memory_status":
                        self._handle_memory_status(command)
                    elif command_type == "probe_cache":
                        self._handle_probe_cache(command)
                    else:
                        self._reply(
                            Failed(message=f"Unknown command type: {command_type}")
                        )

                except KeyboardInterrupt:
                    logger.info("Worker interrupted by keyboard")
                    break
                except Exception as e:
                    logger.error(f"Error processing command: {e}", exc_info=True)
                    # Echoes a request's id, so a request whose handler
                    # raised is answered rather than left to time out
                    self._reply(
                        Failed(
                            message=f"Command processing error: {str(e)}",
                            traceback=traceback.format_exc(),
                            request_id=(
                                command.get("request_id")
                                if isinstance(command, dict)
                                else None
                            ),
                        )
                    )

        finally:
            logger.info("Worker shutting down")
            self._cleanup_all()

    def _handle_execute(self, command: Dict[str, Any]):
        """
        Execute a workflow, reusing loaded models if possible.

        The command carries the snapshot admission checked - the definition,
        the file_spec it resolved and whether it came from a file (source
        "path") or inline - and the worker runs exactly that: it neither
        re-reads the file nor re-checks the definition. Models stay cached
        between runs of the same workflow identity; pipelines are cached by
        what they load, so an edited workflow keeps every pipeline whose
        definition is unchanged. A {"type": "cancel"} command sent during
        execution stops the run at the next step boundary or diffusion step.

        Four phases, in order: _activate_job (log level and the job's asset
        root), _prepare_workflow (build from the snapshot, switch identity),
        _run_job (run it under the cancel watcher) and _report_success. The
        failure and cancellation replies are built here, from the _Job the
        phases filled in as far as they got.

        Args:
            command: Dictionary with definition, file_spec, source,
                workflow_dir, arguments, output_dir, log_level, and optionally
                asset_dir - the workspace library 'asset:' resolves against
        """
        # Bound before the load, so a failure or a cancellation still reports
        # whatever the run had written by then (job.workflow), the failure
        # path evicts against what the run touched (job.context), and the
        # outermost finally can always deactivate whatever this execute
        # activated (job.asset_token), however far it got
        job = _Job()

        try:
            self._activate_job(command, job)
            # A reading at job start (#1296): until the first phase
            # boundary the server would otherwise keep serving the
            # previous job's post-run reading as the card's current one.
            # Not the job-scoped baseline - that stays the first phase's
            self._reply(MemoryInfo(info=self._get_memory_info()))
            self._prepare_workflow(command, job)
            self._run_job(command, job)
            self._report_success(job)

        except WorkflowCancelled:
            self._cleanup_between_runs()
            self._reply(
                Cancelled(
                    message="Workflow run cancelled",
                    manifest=getattr(job.workflow, "manifest", []),
                )
            )
        except Exception as e:
            logger.error(f"Error executing workflow: {e}", exc_info=True)
            # The log keeps the paths; the reply reaches API and MCP
            # callers, who address files by reference (GHSA-fwg5-jfjg-fxpf)
            redact = self._failure_redactor(command)
            failure = Failed(
                message=redact(
                    f"Workflow execution error: {workflow_run.failed_step_label(e)}{e}"
                ),
                traceback=redact(traceback.format_exc()),
                # The files the steps before the failure wrote are on
                # disk; reporting them is what keeps a run that died at
                # step five from looking like one that produced nothing
                manifest=getattr(job.workflow, "manifest", []),
            )
            # The exception's traceback reaches every frame between here and
            # the failure, and those frames hold whatever a half-finished load
            # had built - so a collection that runs while the exception is
            # still live frees none of it. The report above is a formatted
            # string by now, so nothing is lost by letting the traceback go
            e.__traceback__ = None
            del e
            # Success and cancellation both reclaim; failure did neither, so a
            # half-loaded pipeline and any variant the attempt superseded
            # stayed resident and the next attempt loaded on top of them
            self._evict_untouched_pipelines(job.context)
            self._cleanup_between_runs()
            self._reply(failure)
            if poisons_cuda_context(failure.message, failure.traceback):
                # A device-side assert leaves the context unusable: every
                # later job on this card fails with the sticky error. Exit
                # after the reply so the manager respawns a clean process
                logger.error("CUDA context is poisoned - worker will restart")
                self.pending_shutdown = True
        finally:
            if job.preference_token is not None:
                preferences.deactivate(job.preference_token)
            if job.asset_token is not None:
                deactivate_asset_dir(job.asset_token)

    @staticmethod
    def _failure_redactor(command: Dict[str, Any]):
        """What rewrites a failure reply's (or a run event's) paths under this job's asset
        search path and output directory as references - called while the
        job's asset root is still active, so the search path is its own.
        A search path that cannot be built leaves the asset roots out
        rather than failing the failure report."""
        try:
            asset_roots = [
                root.root for root in asset_library(command.get("asset_dir")).roots()
            ]
        except Exception:
            logger.debug("No asset search path to redact against", exc_info=True)
            asset_roots = [command["asset_dir"]] if command.get("asset_dir") else []
        output_dir = command.get("output_dir")
        return lambda text: redact_paths(text, asset_roots, output_dir)

    def _activate_job(self, command: Dict[str, Any], job: "_Job"):
        """Phase 1: the job's log level and its asset root, before anything
        that could resolve an 'asset:' reference (B8)."""
        set_log_level(command.get("log_level", "INFO"))

        # Which workspace's assets this job's 'asset:' references resolve
        # against. A server holds several workspaces and each has its own
        # library, so the root travels with the job rather than being
        # pinned in the environment the way the shared prompt library is.
        # Active for the whole run, so every step that resolves an
        # asset: reference reads this job's own library
        job.asset_token = (
            activate_asset_dir(command["asset_dir"])
            if command.get("asset_dir")
            else None
        )
        # The resolutions admission pinned: every 'preference:' step runs
        # the target it was admitted with, whatever the store says now
        job.preference_token = preferences.activate(
            preferences.Session(pinned=dict(command.get("preferences") or {}))
        )

    def _prepare_workflow(self, command: Dict[str, Any], job: "_Job"):
        """Phase 2: build the Workflow from the snapshot and announce it,
        freeing the previous workflow's models first when the identity
        changed."""
        job.workflow, identity = self._load_workflow(command, command["output_dir"])

        # A refusal leaves the warm cache where it was
        workflow_probes.require_trusted_pipelines(
            job.workflow, command.get("arguments")
        )

        # Switching to a different workflow frees the old one's models
        # before the new one loads - on one accelerator, holding both is
        # what runs out of memory
        if identity != self.workflow_identity:
            if self.workflow_identity is not None:
                keep = self._keys_worth_keeping(command, job.workflow)
                if keep:
                    self._reply(
                        Output(
                            message=f"Workflow changed - keeping {len(keep)} warm "
                            "model(s) the new workflow loads, releasing the rest..."
                        )
                    )
                else:
                    self._reply(
                        Output(message="Workflow changed - releasing cached models...")
                    )
                self._reply(Output(message=self._cleanup_all(keep=keep)))
            self.workflow_identity = identity

        self._reply(WorkflowLoaded(workflow_name=job.workflow.name))
        self._reply(Output(message=f"Executing workflow: {job.workflow.name}"))

    def _keys_worth_keeping(self, command, workflow):
        """The resident pipeline keys the next workflow loads anyway. Any
        failure to prepare the definition answers the empty set - the run
        itself will report what is wrong, and a full release is the safe
        default on a card that cannot hold two stacks."""
        try:
            wanted = workflow_probes.pipeline_keys(
                workflow, command.get("arguments") or {}
            )
        except Exception as e:
            logger.debug(f"Could not take the next workflow's pipeline keys: {e}")
            return set()
        return wanted & set(self.loaded_pipelines)

    def _run_job(self, command: Dict[str, Any], job: "_Job"):
        """Phase 3: run the workflow, streaming its events, then reclaim."""
        workflow = job.workflow

        # Progress events stream to the client as they happen; the
        # watcher thread keeps the command queue live so cancel works
        # mid-run. Each phase boundary also gets its own memory_info
        # message (#273), so get_memory answers freshly mid-run instead
        # of refusing with job_running for the run's whole duration; the
        # first such reading is this job's baseline for the job-scoped
        # peak field carried on every memory_info from here on (#272)
        # A warning or log line names what a step was handed, and an
        # 'asset:' reference has been resolved to an absolute path by then
        # (GHSA-cr8g-q9j9-j68g) - rewritten as the failure reply is
        redact = self._failure_redactor(command)

        def _on_event(event):
            self._reply(Progress(event=redact_event(event, redact)))
            if event.get("event") == "phase":
                memory_info = self._get_memory_info()
                if job.baseline_peak_rss_mb is None:
                    job.baseline_peak_rss_mb = memory_info.get(
                        "host_memory_peak_rss_mb"
                    )
                    job.baseline_rss_mb = memory_info.get("host_memory_rss_mb")
                job.job_peak_rss_mb = _job_scoped_peak_rss_mb(
                    memory_info,
                    job.baseline_peak_rss_mb,
                    job.baseline_rss_mb,
                    job.job_peak_rss_mb,
                )
                memory_info["host_memory_job_peak_rss_mb"] = job.job_peak_rss_mb
                self._reply(MemoryInfo(info=memory_info))

        job.context = RunContext(on_event=_on_event)
        # Again at each job start: cheap, and undoes anything an earlier
        # job's imports set on these process-wide flags (#1229)
        configure_torch(self.settings, get_device_type())
        watcher = self._watch_commands(job.context)
        # What a step holds between those boundary readings (#2235)
        sampler = CommittedPeakSampler(
            lambda mb: self._reply(CommittedPeak(mb=mb))
        ).start()
        try:
            workflow.run(
                command["arguments"],
                self.loaded_pipelines,
                context=job.context,
                prior_step_keys=self.prior_step_keys,
            )
        finally:
            sampler.stop()
            self._record_step_keys(workflow)
            watcher.stop()

        self._report_torch_flags(job.context)

        self._evict_untouched_pipelines(job.context)

        self.run_count += 1

        # Aggressive memory cleanup after execution
        self._cleanup_between_runs()

    def _report_torch_flags(self, context):
        """Narrate the PyTorch flags on this worker's first finished job, once
        per process (#1229). Read back from torch.backends after the run, so
        after its pipelines loaded: a dependency that overrode dw's settings
        shows here rather than hiding behind what settings.json asked for."""
        if self.torch_flags_reported:
            return
        self.torch_flags_reported = True
        message = torch_flags_report()
        logger.info(message)
        context.emit("log", message=message)

    def _report_success(self, job: "_Job"):
        """Phase 4: the job's final memory reading, then the success reply.

        The reading carries the same job-scoped figure the phase-boundary
        readings do (#272). A run with no phase events at all (no baseline
        ever set) reports host_memory_job_peak_rss_mb as null rather than
        guessing a baseline after the fact."""
        memory_info = self._get_memory_info()
        memory_info["host_memory_job_peak_rss_mb"] = _job_scoped_peak_rss_mb(
            memory_info,
            job.baseline_peak_rss_mb,
            job.baseline_rss_mb,
            job.job_peak_rss_mb,
        )
        self._reply(MemoryInfo(info=memory_info))

        self._reply(
            Succeeded(
                message="Workflow completed successfully",
                run_count=self.run_count,
                manifest=getattr(job.workflow, "manifest", []),
            )
        )

    def _load_workflow(self, command: Dict[str, Any], output_dir: str):
        """The admitted Workflow a command carries, and its cache identity:
        the file_spec for a job from a file, the definition's id inline."""
        definition = command["definition"]
        file_spec = command["file_spec"]
        workflow = workflow_from_snapshot(
            definition, output_dir, file_spec, command.get("workflow_dir")
        )
        return workflow, workflow_identity(command.get("source"), file_spec, definition)

    def _reply(self, reply):
        """Put one typed reply on the result queue, as its wire dict."""
        self.result_queue.put(reply.to_wire())

    def _watch_commands(self, context):
        """Watch the command queue during a run so cancel and shutdown still
        work.

        Returns an object with stop(); anything that is not cancel or
        shutdown is refused, since one workflow runs at a time.
        """
        stop_event = threading.Event()
        worker = self

        def watch():
            while not stop_event.is_set():
                try:
                    command = worker.command_queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                command_type = command.get("type")
                if command_type == "cancel":
                    logger.info("Cancel requested")
                    context.cancel()
                    worker._reply(Output(message="Cancelling..."))
                elif command_type == "shutdown":
                    # Stop the run, then let the main loop see the shutdown
                    context.cancel()
                    worker.pending_shutdown = True
                else:
                    worker._reply(
                        Failed(
                            message=f"Cannot handle '{command_type}' while a "
                            "workflow is running",
                            request_id=command.get("request_id"),
                        )
                    )

        thread = threading.Thread(target=watch, daemon=True, name="command-watcher")
        thread.start()

        class _Watcher:
            def stop(self):
                stop_event.set()
                thread.join()

        return _Watcher()

    def _handle_shutdown(self):
        """Handle graceful shutdown request."""
        logger.info("Shutdown requested")
        self._cleanup_all()

    def _handle_clear_memory(self, command: Dict[str, Any]):
        """Handle explicit memory clear request."""
        logger.info("Memory clear requested")
        self._cleanup_all()
        self._reply(
            MemoryCleared(
                request_id=command.get("request_id"), info=self._get_memory_info()
            )
        )

    def _handle_memory_status(self, command: Dict[str, Any]):
        """Report current memory usage."""
        self._reply(
            MemoryStatusReply(
                request_id=command.get("request_id"), info=self._get_memory_info()
            )
        )

    def _handle_probe_cache(self, command: Dict[str, Any]):
        """Which steps the step cache would serve for a run of this command
        - the plan's cached_steps (#85). Same fields as an execute command:
        builds the candidate admission checked, executes nothing. A failure
        answers cached: null with the reason rather than an error message, since
        an unknown answer is a valid plan and a crashed probe is not. The
        command's request_id is echoed so a reply that arrives after its
        caller gave up is not read as the answer to the next request.
        """
        request_id = command.get("request_id")
        try:
            workflow, identity = self._load_workflow(command, command["output_dir"])
            # The run's identity switch (_prepare_workflow) clears the step
            # cache before the job starts, so a different warm identity
            # means nothing would be served (#911)
            if (
                self.workflow_identity is not None
                and identity != self.workflow_identity
            ):
                self._reply(ProbeCacheReply(request_id=request_id, cached=[]))
                return
            asset_token = (
                activate_asset_dir(command["asset_dir"])
                if command.get("asset_dir")
                else None
            )
            try:
                cached = workflow_probes.cache_hits(
                    workflow, command.get("arguments") or {}
                )
            finally:
                if asset_token is not None:
                    deactivate_asset_dir(asset_token)
            self._reply(ProbeCacheReply(request_id=request_id, cached=cached))
        except Exception as e:
            logger.debug(f"Cache probe failed: {e}")
            self._reply(
                ProbeCacheReply(request_id=request_id, cached=None, error=str(e))
            )

    def _record_step_keys(self, workflow):
        """Remember which pipeline each step loaded, for the next command.

        Merged rather than replaced: a run that failed at step two never
        reached step five, and forgetting step five's key would leave the
        variant it loaded last time with nothing to release it. Merged means
        never pruned, though, so this map outlives the workflow that wrote a
        given entry - a name here can belong to an earlier, different job's
        step. A stale entry is harmless because Workflow.create_step_action
        judges "still shared" on the running steps' CURRENT keys
        (Workflow.pipeline_ownership.running), never on this map's other
        entries: a key is held only while another step of the executing run
        loads under it now. A name this map remembers from another workflow
        is not a running step, and a sibling whose key moved with this one's
        no longer claims the old key, so neither saves it from release.
        """
        keys = getattr(
            getattr(workflow, "pipeline_ownership", None), "keys_by_step", None
        )
        if keys:
            self.prior_step_keys.update(keys)

    def _evict_untouched_pipelines(self, context):
        """Drop cached pipelines this run no longer touched.

        An edited workflow that removed or redefined a step leaves those
        behind, and so does a failed attempt whose superseded variant nothing
        will ever load again. A run that failed before it had a context
        touched nothing this can be judged against, so nothing is dropped -
        the caller's own cleanup still runs.
        """
        if context is None:
            return
        for cache_key in list(self.loaded_pipelines):
            if cache_key not in context.touched_pipelines:
                logger.info("Evicting cached pipeline no longer in workflow")
                del self.loaded_pipelines[cache_key]

    def _cleanup_between_runs(self):
        """
        Aggressive memory cleanup between workflow runs.
        Keeps models loaded but cleans up intermediate tensors and garbage.
        """
        import gc

        logger.debug("Performing inter-run memory cleanup")

        # Force garbage collection
        gc.collect()

        # Clean up GPU cache if available (CUDA or MPS). Don't synchronize
        # here as it's expensive and unnecessary.
        try:
            empty_device_cache()
        except Exception as e:
            logger.warning(f"Could not clean GPU cache: {e}")

        # release_host_caches() only touches blocks nothing is using - the
        # pinned-host staging buffers of a step's group_offload and the
        # glibc arenas a released pipeline's weights were read into - so it
        # is safe here even though loaded_pipelines/shared_components are
        # still warm for the next run. Without it those two caches are the
        # gap between what a job's own cleanup releases and what an explicit
        # clear_memory does (#368): a released pipeline's GPU memory drops at
        # `release_pipeline`, but the host arenas it staged through, plus any
        # SDNQ/group_offload residue from steps that never released at all
        # because the job ended first, stay resident until something calls
        # this.
        released = release_host_caches()
        if released:
            logger.info(f"Inter-run cleanup returned {released:.0f} MB to the OS")

        # Check for memory growth
        current_memory = self._get_gpu_memory_mb()
        if current_memory > 0:
            if self.last_memory_mb > 0:
                growth = current_memory - self.last_memory_mb
                if growth > MEMORY_GROWTH_THRESHOLD_MB:
                    logger.warning(
                        f"GPU memory grew by {growth:.1f}MB "
                        f"({self.last_memory_mb:.1f}MB -> {current_memory:.1f}MB)"
                    )
            self.last_memory_mb = current_memory

        logger.debug("Inter-run cleanup complete")

    def _cleanup_all(self, keep=frozenset()):
        """
        Complete cleanup - clear all cached models and components.
        Called when workflow changes or on shutdown. Pipelines whose key is
        in `keep` survive; with `keep` empty everything goes.

        Returns:
            One line saying what host memory looks like on the other side of
            it. The caller decides whether that reaches the client: on a
            workflow switch it is the answer to "what did the last job leave
            behind", which is the question a later OOM is asked (#98).
        """
        import gc
        from .tasks.model_cache import clear_model_cache

        logger.info("Performing full cleanup")

        # Clear pipeline cache and any models task handlers cached
        kept = {k: v for k, v in self.loaded_pipelines.items() if k in keep}
        dropped = len(self.loaded_pipelines) - len(kept)
        # Cleared and refilled in place, so the kept entries keep their
        # identity
        self.loaded_pipelines.clear()
        self.loaded_pipelines.update(kept)
        # Every run republishes shared components from the pipelines it hits
        # (workflow.py: publish_shared_components on a cache hit)
        self.shared_components.clear()
        # A step's prior key addresses an entry that is now gone - unless it
        # was kept, in which case a redefinition next run still releases it
        self.prior_step_keys = {
            name: key for name, key in self.prior_step_keys.items() if key in kept
        }
        clear_model_cache()
        # Drop cached step results too - stale results would otherwise
        # survive a memory clear and keep getting served for steps whose
        # models/components were just evicted
        step_cache.clear()
        # Tensors the libraries memoized outlive the models that made them
        clear_library_tensor_caches()

        # Reset state
        self.run_count = 0
        self.last_memory_mb = 0

        # Force garbage collection multiple times
        for _ in range(3):
            gc.collect()

        # Aggressive GPU cleanup (CUDA or MPS) - empty cache and synchronize
        # to ensure all operations complete before we go on to reset stats.
        try:
            empty_device_cache(synchronize=True)

            # Try to reset CUDA memory stats - no MPS equivalent exists
            if get_device_type() == "cuda":
                import torch

                try:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.reset_accumulated_memory_stats()
                except (RuntimeError, AttributeError) as e:
                    logger.debug(f"Could not reset memory stats: {e}")

        except Exception as e:
            logger.warning(f"Could not perform GPU cleanup: {e}")

        # Dropping the references above frees the weights inside this
        # process; it does not hand the arenas they were read into back to
        # the kernel. On a template that needs 96% of host RAM the residue of
        # the *previous* job is what the OOM killer arrives for, minutes into
        # a run that is itself perfectly legal (#98) - so ask for it back
        # here, where a different model family is about to be loaded, and say
        # what came back rather than leaving it to be inferred from a later
        # reading
        released = release_host_caches()
        stats = host_memory_stats()
        summary = (
            f"Released cached models: host RSS {_mb(stats.get('rss_mb'))}, "
            f"{_mb(stats.get('available_mb'))} available"
            + (f" ({released:.0f} MB returned to the OS)" if released else "")
            + (f", kept {len(kept)} warm" if kept else "")
        )

        logger.info(f"Full cleanup complete ({dropped} pipeline(s) dropped). {summary}")
        return summary

    def _parent_is_dead(self) -> bool:
        """
        Check whether the process that spawned this worker is still around.

        On POSIX, a process gets reparented to init (traditionally pid 1,
        though some systems use a subreaper) once its original parent exits,
        so a changed getppid() is the standard signal that we've been
        orphaned.

        Returns:
            True if the parent appears to be gone, False otherwise.
        """
        current_ppid = os.getppid()
        return current_ppid != self.parent_pid or current_ppid == 1

    def _get_gpu_memory_mb(self) -> float:
        """
        Get current GPU memory usage in MB.

        Returns:
            Memory usage in MB, or 0 if not available
        """
        try:
            return device_memory_stats()["allocated_mb"]
        except (RuntimeError, AttributeError) as e:
            logger.debug(f"Could not get GPU memory: {e}")
        return 0.0

    def _get_memory_info(self) -> Dict[str, Any]:
        """
        Get detailed memory information.

        Returns:
            Dictionary with memory statistics
        """
        info = {
            "run_count": self.run_count,
            "gpu_available": False,
            "gpu_memory_allocated_mb": 0.0,
            "gpu_memory_reserved_mb": 0.0,
            "gpu_memory_free_mb": 0.0,
            "gpu_device_name": None,
        }

        # Host memory beside the device figures: the offloading these
        # workflows use keeps weights in RAM by design, so a leak - or a run
        # that simply has not let go of a model - shows here and nowhere
        # else. Measured inside the worker, so the process figures are the
        # worker's own
        info.update(host_memory_fields())
        # And what torch's pinned-host allocator is sitting on, which
        # `rss_mb` includes without saying so: on a group-offloaded workflow
        # it is GB of staging buffers, and it is the half of a worker's host
        # residency no figure named before (#98)
        info.update(pinned_host_memory_fields())

        try:
            stats = device_memory_stats()
            info["gpu_available"] = stats["available"]
            info["gpu_device_name"] = stats["device_name"]
            info["gpu_memory_allocated_mb"] = stats["allocated_mb"]
            info["gpu_memory_reserved_mb"] = stats["reserved_mb"]
            # free/total are only ever None when CUDA's mem_get_info call
            # itself failed - leave gpu_memory_free_mb at its 0.0 default and
            # gpu_memory_total_mb unset in that case, same as before.
            if stats["free_mb"] is not None:
                info["gpu_memory_free_mb"] = stats["free_mb"]
            if stats["total_mb"] is not None:
                info["gpu_memory_total_mb"] = stats["total_mb"]
        except (ImportError, RuntimeError, AttributeError) as e:
            logger.debug(f"Could not access GPU: {e}")

        # The step cache's own eviction accounting (#418) - otherwise a
        # phantom-bytes regression in it has no symptom short of the cache
        # collapsing to one entry, thousands of stale drops away
        info["step_cache"] = step_cache.stats()

        return info


def worker_main(command_queue, result_queue, log_level="INFO"):
    """
    Entry point for worker process.

    Args:
        command_queue: Queue for receiving commands
        result_queue: Queue for sending results
        log_level: Logging level
    """
    try:
        worker = WorkflowWorker(command_queue, result_queue, log_level)
        worker.run()
    except Exception as e:
        logger.error(f"Worker crashed: {e}", exc_info=True)
        try:
            result_queue.put(
                WorkerCrashed(
                    message=str(e), traceback=traceback.format_exc()
                ).to_wire()
            )
        except (OSError, RuntimeError) as queue_error:
            logger.error(f"Failed to send crash notification to queue: {queue_error}")
        sys.exit(1)


if __name__ == "__main__":
    # For testing - won't normally be run directly
    import multiprocessing

    # Set spawn method for CUDA compatibility
    if multiprocessing.get_start_method(allow_none=True) != "spawn":
        multiprocessing.set_start_method("spawn", force=True)

    cmd_queue = multiprocessing.Queue()
    res_queue = multiprocessing.Queue()

    print("Starting worker in test mode...")
    worker_main(cmd_queue, res_queue, "DEBUG")
