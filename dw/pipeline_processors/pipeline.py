import torch
import contextlib
import copy
import gc
import importlib
import inspect
import logging
import traceback
from .config_objects import (
    get_quantization_configuration,
    get_cache_configuration,
)
from .adapters import (
    active_loras,
    apply_adapter_settings,
    load_ip_adapter,
    load_loras,
)
from .components import (
    apply_scheduler_shift,
    apply_sdnq_optimizations,
    configure_components,
    enable_cache_on_transformer,
    get_component,
    load_and_configure_scheduler,
    load_component,
    refuse_unknown_declared,
    captured_mag_calibration,
    drops_step_list_mag_cache,
    stateful_cache_context,
)
from .placement import (
    apply_mps_rope_precision,
    apply_attention_slicing,
    kept_off_by_pipeline,
    place_component,
)
from .h3_rules import (
    REFINE_TILES_INPUT,
)
from .h3_tiles import run_tiled_refine, run_without_decode, skips_decode
from .modular_arguments import call_arguments
from .pipeline_h3 import H3Arguments, latent_anchor_source  # noqa: F401 - re-exported
from .progress import reported_blocks, reported_progress_bars
from .timing import denoise_start_hook, first_pass_field, is_compiled, mark
from .remote import remote_text_encoder
from ..component_switch import ENABLED_KEY, has_switch, not_a_boolean
from ..trust import (
    require_trusted_block,
    require_trusted_call_arguments,
    require_trusted_pre_load_modules,
)
from .. import empty_device_cache, resolve_device
from diffusers import attention_backend

# dw.prompt_weighting (transformers) and diffusers.hooks (peft, bitsandbytes) are
# imported where they are used - at module scope they add seconds to every startup

from ..events import (
    WorkflowCancelled,
    emit_log,
    emit_phase,
    emit_warning,
    get_context,
)
from ..step_passes import step_list_passes
from ..output_extraction import attach_video_frame_rate
from ..output_integrity import guard_postprocess
from ..step_cache import component_names, copy_containers
from ..sparse_attention import (
    SPARSE_BACKEND,
    apply_sparse_settings,
    install_sparse_for_call,
    sparse_call,
)
from .pipeline_outputs import (  # noqa: F401 - re-exported
    _component_sample_rate,
    _denoiser,
    _diagnose_image_crf_error,
    attach_audio_sample_rate,
    non_finite_context,
    refuse_non_finite_output,
    warn_if_safety_checker_blanked,
)

logger = logging.getLogger("dw")

optional_component_names = [
    "controlnet",
    "transformer",
    "transformer_2",
    "vae",
    "unet",
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "tokenizer",
    "tokenizer_2",
    "tokenizer_3",
    "image_encoder",
    "feature_extractor",
    "prompt_enhancer_head",
    "model",
]

# Pipeline-definition keys that can never name a component
_NON_COMPONENT_KEYS = {
    "configuration",
    "from_pretrained_arguments",
    "arguments",
    "scheduler",
    "loras",
    "ip_adapter",
    "seed",
    "remote_text_encoder",
}


def declared_component_names(pipeline_definition):
    """The component names a pipeline definition can load or configure.

    The known names plus any other key shaped like a component - a dict carrying
    'from_pretrained_arguments' (a scheduler carries 'from_config_args' instead).
    Diffusers grows new component names faster than the list above; a workflow
    naming one gets it loaded rather than silently dropped.
    """
    names = list(optional_component_names)
    for key, value in pipeline_definition.items():
        if (
            key not in names
            and key not in _NON_COMPONENT_KEYS
            and isinstance(value, dict)
            and "from_pretrained_arguments" in value
        ):
            logger.info(f"Treating '{key}' as a component definition")
            names.append(key)
    return names


def _loading_copy(pipeline_definition):
    """The copy of a step's pipeline definition a Pipeline works on.

    Loading edits what it reads: group offload replaces device names with
    torch.device objects and drops the stream flags off CUDA, load_loras and
    load_ip_adapter pop their keys, and load sets 'generator' on the argument
    template. The definition belongs to the workflow - the step cache
    snapshots it, embedded metadata records it, a deferred step loads from it
    later - so none of that may reach it.

    Every edit load makes is to a container - a key assigned or popped - and
    none to a leaf in place, so the containers are copied and the leaves are
    shared: a realized type or dtype, or media, is the object the workflow
    holds, not a duplicate of it. 'arguments' is copied one level only; its
    values may be realized media, and the generator is set at its top.
    """
    copied = {}
    for key, value in pipeline_definition.items():
        if key == "arguments":
            copied[key] = dict(value) if isinstance(value, dict) else value
        else:
            copied[key] = copy_containers(value)
    return copied


def apply_runtime_settings(pipeline_definition, model):
    """Set what a pipeline definition states that changes no weights -
    scheduler and audio_scheduler shift, LoRA scales and alphas - on a model
    that already holds those weights.

    Takes the definition as the workflow holds it, never a Pipeline's
    loading copy: load_loras pops each entry's model_name from that copy,
    and an entry without one reads as switched off and would be skipped.
    """
    apply_scheduler_shift(pipeline_definition.get("scheduler"), model)
    apply_scheduler_shift(
        pipeline_definition.get("audio_scheduler"), model, "audio_scheduler"
    )
    apply_adapter_settings(pipeline_definition.get("loras"), model)
    apply_sparse_settings(pipeline_definition.get("configuration", {}), model)


class Pipeline(H3Arguments):
    """
    Manages pipeline initialization, configuration, and execution.
    Handles loading of models, schedulers, and adapters.
    """

    def __init__(
        self,
        pipeline_definition,
        default_seed,
        device,
        pipeline=None,
        output_dir=None,
        file_prefix=None,
        base_dir=None,
    ):
        """
        Initialize pipeline with configuration and device settings.

        Args:
            pipeline_definition: Dictionary containing pipeline configuration
            default_seed: Seed value for reproducibility
            device: Device to run pipeline on (e.g., 'cuda', 'mps', 'cpu') - the
                configuration's own 'device' takes precedence over it
            pipeline: Optional existing pipeline to use
            output_dir: The workflow's output directory - where a chained run
                with save_segments writes its segment files
            file_prefix: Naming prefix for those files, matching the step's
                result naming (workflow id + step name)
            base_dir: The workflow file's directory - what a relative media path
                in a call argument resolves against at run time
        """
        self.pipeline_definition = _loading_copy(pipeline_definition)
        self.default_seed = default_seed
        # A step can pin itself to a device, overriding the one dw is running on. It
        # becomes the default for this pipeline's components as well, and is
        # translated to a backend this machine has so the workflow travels
        self.device = resolve_device(self.configuration.get("device", device))
        self.pipeline = pipeline
        self.output_dir = output_dir
        self.file_prefix = file_prefix
        self.base_dir = base_dir
        # What a chained run calls the segment it is on, so progress can say
        # which one the denoise counter belongs to - it restarts per segment
        self.segment_label = None
        # Where a chain's injected `latent_anchor` frames came from ("segment
        # 1"), so the job log can name the anchor's source (#1181)
        self.latent_anchor_source = None
        # The component blocks this step's definition loaded itself (a declared
        # transformer, vae...), by name - set by populate_from_pretrained_arguments
        self.declared_components = ()
        logger.debug(f"Initialized pipeline with device: {self.device}")

    @property
    def configuration(self):
        return self.pipeline_definition.get("configuration", {})

    @property
    def name(self):
        return self.from_pretrained_arguments.get("model_name", "")

    @property
    def from_pretrained_arguments(self):
        return self.pipeline_definition.get("from_pretrained_arguments", {})

    @property
    def argument_template(self):
        return self.pipeline_definition["arguments"]

    def component_names(self, key):
        """The component names one of the sharing lists holds.

        Args:
            key: 'shared_components' or 'reused_components'

        Returns:
            List of component names
        """
        return component_names(self.pipeline_definition, key)

    def resolve_reused_components(self, shared_components):
        """The components an earlier step shared that this one asks to reuse.

        Args:
            shared_components: Dictionary of components shared between pipelines

        Returns:
            Dict of component name to the component itself

        Raises:
            ValueError: If a name was never shared by an earlier step
        """
        reused = {}
        for name in self.component_names("reused_components"):
            if name not in shared_components:
                raise ValueError(
                    f"Cannot reuse component '{name}' - no earlier step shared it. "
                    f"Shared so far: {sorted(shared_components) or 'nothing'}"
                )
            logger.debug(f"Reusing component: {name}")
            reused[name] = shared_components[name]
        return reused

    def populate_from_pretrained_arguments(self, device, shared_components):
        """
        Prepare arguments for pipeline creation, including shared components.

        The loaded components go into a copy, not into the definition they were read
        from. The definition belongs to the workflow and outlives every step, so a
        component stored there is a component the run holds until it ends: releasing
        the pipeline frees nothing, and a workflow that loads a second large model
        after releasing the first runs out of memory holding both. Copying also
        leaves the definition intact for a second load - load_component consumes
        'model_name' out of the arguments it is handed.

        Args:
            device: Device to run pipeline on
            shared_components: Dictionary of components shared between pipelines
        """
        logger.debug("Populating from_pretrained arguments")
        from_pretrained_arguments = dict(self.from_pretrained_arguments)

        # Load optional components (controlnet, vae, unet, etc.), including any
        # component-shaped key outside the known names. Their names are kept so
        # load_component can register them on a modular pipeline, which ignores
        # a component handed to its from_pretrained. A name the modular type has
        # no spec for is refused before any block's weights load
        names = declared_component_names(self.pipeline_definition)
        refuse_unknown_declared(
            self.configuration.get("component_type"),
            [n for n in names if self.pipeline_definition.get(n) is not None],
            self.from_pretrained_arguments,
        )
        self.declared_components = tuple(
            component_name
            for component_name in names
            if self.load_optional_component(
                component_name, from_pretrained_arguments, device
            )
        )

        # Handle remote text encoder configuration by setting local text_encoder to None
        if self.pipeline_definition.get("remote_text_encoder", None):
            logger.info("Configuring remote text encoder")
            from_pretrained_arguments["text_encoder"] = None

        return from_pretrained_arguments

    def check_trusted(self):
        """Refuse an untrusted definition before anything says a load began.

        The gates themselves live inside load() and load_component(), which is
        where they have to be - that is the last point before the bytes are
        fetched. But `load()` is entered under a 'loading' phase event, so a
        run refused by them emitted the same marker as one that loaded a model
        and then failed, and job events could no longer tell the two apart
        (#137). This runs the same checks over the definition first, so the
        caller emits 'loading' only once a load can actually begin. It is a
        pre-flight, not the boundary: the in-load checks stay.

        Raises:
            UntrustedWorkflowError: If untrusted and the definition reaches
                for remote code
        """
        require_trusted_pre_load_modules(self.configuration.get("pre_load_modules", []))
        # Walk the whole definition rather than the component names this class
        # knows: a gate that only covers what it remembers to enumerate stops
        # covering a block added later
        require_trusted_block(self.pipeline_definition, "pipeline")

    def apply_runtime_settings(self):
        """Re-apply what a run may have changed without changing the weights:
        scheduler and audio_scheduler shift, LoRA scales and alphas. The
        pipeline cache keys on weights_identity, so a hit can carry any of
        these at a new value; load() applies the same values on its way
        through, so a cold load and a hit end in the same state. Only for a
        wrapper that has not loaded (a hit): load() pops from this copy."""
        apply_runtime_settings(self.pipeline_definition, self.pipeline)

    def load(self, shared_components):
        """
        Load and configure the pipeline with all components.

        Args:
            shared_components: Dictionary of components shared between pipelines
        """
        logger.debug(f"Loading pipeline: {self.name}")

        # Import modules that need to register with diffusers/transformers before loading
        # (e.g., sdnq registers its quantization method on import). This runs
        # arbitrary python at import time, so an untrusted workflow is refused
        # here unless --trust-workflows was passed - see docs/SECURITY.md
        pre_load_modules = self.configuration.get("pre_load_modules", [])
        require_trusted_pre_load_modules(pre_load_modules)
        for module_name in pre_load_modules:
            logger.info(f"Pre-loading module: {module_name}")
            importlib.import_module(module_name)

        # A load that raises partway has already built some of what it was
        # asked for - the pipeline itself, its quantized weights, a placement
        # half applied - and none of that is reachable from the caller, which
        # never received a pipeline. Left alone it stays resident until the
        # exception is handled and something else happens to collect, so a
        # retry loads its own copy on top of the last attempt's: three failures
        # is three pipelines' worth of dead weight. Tear the attempt down here
        # instead, then let the failure carry on
        try:
            # Prepare arguments and load pipeline
            from_pretrained_arguments = self.populate_from_pretrained_arguments(
                self.device, shared_components
            )
            reused_components = self.resolve_reused_components(shared_components)

            # Adapters add weights to the components they attach to, and an offloading
            # hook only streams the weights that existed when it was installed - so a
            # pipeline that loads any is placed after they are on it, not at load
            adapters_to_load = bool(
                active_loras(self.pipeline_definition.get("loras", []))
            ) or (self.pipeline_definition.get("ip_adapter", None) is not None)

            # Load and configure the main pipeline
            self.pipeline = load_component(
                "pipeline",
                self.configuration,
                from_pretrained_arguments,
                self.device,
                reused_components,
                defer_placement=adapters_to_load,
                declared_components=self.declared_components,
            )

            # Attention slicing trades speed for memory - automatic on MPS, where
            # it is often the faster path too (see attention_slicing_requested)
            apply_attention_slicing(self.pipeline, self.configuration, self.device)

            # configure components that are not shared
            self.configure_loaded_components()

            # Apply SDNQ quantized matmul optimization to specified components
            sdnq_optimize = self.configuration.get("sdnq_optimize", [])
            if sdnq_optimize:
                apply_sdnq_optimizations(self.pipeline, sdnq_optimize)

            self._enable_transformer_cache()

            # Configure the schedulers if specified - a pipeline that denoises two
            # modalities against two schedules configures each of them separately
            load_and_configure_scheduler(
                self.pipeline_definition.get("scheduler", None), self.pipeline
            )
            load_and_configure_scheduler(
                self.pipeline_definition.get("audio_scheduler", None),
                self.pipeline,
                "audio_scheduler",
            )

            self.publish_shared_components(shared_components)

            # Load and configure LoRA models
            load_loras(self.pipeline_definition.get("loras", []), self.pipeline)

            # Load and configure IP-Adapter
            load_ip_adapter(
                self.pipeline_definition.get("ip_adapter", None), self.pipeline
            )

            # The adapters are on the pipeline now, so its offloading hooks can be
            # installed over the weights they added
            if adapters_to_load:
                self.pipeline = place_component(
                    self.pipeline,
                    "pipeline",
                    self.configuration,
                    self.device,
                    # A modular pipeline's manager owns its placement, and the manager
                    # load_component gave it is the one it holds
                    getattr(self.pipeline, "_components_manager", None),
                )

            # Place the components the pipeline loaded itself, once everything that alters
            # them - dtypes, adapters, quantized matmuls - has been applied. Offloading hooks
            # installed before those would be fighting them
            configure_components(
                self.pipeline, self.configuration, self.device, reused_components
            )
            apply_mps_rope_precision(self.pipeline, self.device)

            # Set up random generator if needed - no_generator is a boolean, so an
            # explicit false still gets a generator
            if not self.configuration.get("no_generator", False):
                logger.debug("Setting up random generator")
                self.argument_template["generator"] = torch.Generator(
                    self.device
                ).manual_seed(self.pipeline_definition.get("seed", self.default_seed))

            # Hand the first run a clean allocator. Loading churns the device even
            # when little of the pipeline stays there - a quantization pass with
            # 'quantization_device' set works on the accelerator and returns the
            # weights to the host, and group offloading moves components off it
            # again - and the cached blocks left behind are the wrong shape for
            # inference. workflow.py does this between steps; a one-step workflow
            # would otherwise run its only step on top of the loading debris
            gc.collect()
            empty_device_cache()
        except BaseException:
            self._discard_failed_load(shared_components)
            raise

        logger.debug("Pipeline loaded successfully")

    def _enable_transformer_cache(self):
        """Enable diffusers built-in cache acceleration on the transformer. A
        mag cache on a fixed step-list sampler is dropped with a warning: it
        is keyed on num_inference_steps, which such a sampler does not take
        (#1430)."""
        cache_config = (
            None
            if drops_step_list_mag_cache(
                self.configuration.get("cache"),
                self.pipeline,
                self.pipeline_definition,
            )
            else get_cache_configuration(self.configuration)
        )
        if cache_config is not None:
            enable_cache_on_transformer(
                self.pipeline,
                cache_config,
                distilled_explicit="is_guidance_distilled"
                in self.configuration["cache"],
            )

    def _discard_failed_load(self, shared_components):
        """Drop everything a load that raised had built, and reclaim it.

        Unpublishes as well as releases: a component shared before the failure
        would otherwise be handed to a later step as a component of a pipeline
        that does not exist. A name this pipeline reused rather than loaded
        stays published - that entry belongs to the earlier pipeline that put
        it there, which is still alive.
        """
        logger.info(f"Load of pipeline '{self.name}' failed - releasing what it built")
        reused = set(self.component_names("reused_components"))
        for shared_component_name in self.component_names("shared_components"):
            if shared_component_name not in reused:
                shared_components.pop(shared_component_name, None)
        self.pipeline = None
        self.argument_template.pop("generator", None)
        gc.collect()
        empty_device_cache()

    def publish_shared_components(self, shared_components):
        """Store components that will be shared with other pipelines.

        Called from load, and again by the workflow when a cached pipeline is
        reused - a cache hit skips load entirely, and the shared_components
        dict is fresh every run, so a warm sharing step must republish or a
        later reusing step finds nothing. get_component rather than getattr -
        a modular pipeline registers a component it did not load as None, and
        sharing that None silently would surface as a missing-component error
        inside the step that reused it.
        """
        for shared_component_name in self.component_names("shared_components"):
            component = get_component(self.pipeline, shared_component_name)
            if component is None:
                raise ValueError(
                    f"Cannot share component '{shared_component_name}' - "
                    f"{type(self.pipeline).__name__} registers it but has not "
                    f"loaded it"
                )
            logger.debug(f"Storing shared component: {shared_component_name}")
            shared_components[shared_component_name] = component

    @torch.inference_mode()
    def run(self, arguments, previous_pipelines={}):
        """
        Execute the pipeline with given arguments.

        Args:
            arguments: Dictionary of arguments for pipeline execution
            previous_pipelines: Dictionary of previously created pipelines

        Returns:
            Pipeline output or dictionary containing special outputs
        """
        if self.pipeline is None:
            logger.error("Pipeline not initialized")
            raise ValueError(
                "Pipeline has not been initialized. Call load(device_identifier, shared_components) first."
            )

        logger.debug(f"Running pipeline with arguments: {arguments}")

        # Every way in - generate(), invert(), a chain, a plain call - gets
        # these arguments, some of them computed since the definition was
        # checked
        require_trusted_call_arguments(arguments, "pipeline")

        try:
            # Handle inversion pipeline
            if self.configuration.get("inversion", False):
                logger.debug("Running inversion pipeline")
                invert_arguments = copy.deepcopy(arguments)
                invert_arguments.pop("generator", None)
                inverted_latents, image_latents, latent_image_ids = (
                    self.pipeline.invert(**invert_arguments)
                )
                return {
                    "inverted_latents": inverted_latents,
                    "image_latents": image_latents,
                    "latent_image_ids": latent_image_ids,
                }

            # Handle generation pipeline
            if self.configuration.get("generate", False):
                logger.debug("Running generation pipeline")
                return {"generated_ids": self.pipeline.generate(**arguments)}

            chain_definition = self.pipeline_definition.get("chain", None)
            if chain_definition is not None:
                from .chain import run_chain

                logger.debug("Running chained pipeline")
                return run_chain(self, chain_definition, arguments)

            return self._run_once(arguments)

        except WorkflowCancelled:
            logger.info("Pipeline run cancelled")
            raise
        except Exception as e:
            diagnosed = _diagnose_image_crf_error(e, arguments)
            if diagnosed is not None:
                logger.error(f"{type(e).__name__} running pipeline: {e}", exc_info=True)
                raise diagnosed from e
            # One log line with the full traceback - every error class was
            # logged and re-raised identically
            logger.error(f"{type(e).__name__} running pipeline: {e}", exc_info=True)
            raise

    def _run_once(self, arguments):
        """Run one standard pipeline invocation with fully resolved arguments.

        This is the whole per-call execution path - prompt encoding, the
        pipeline call itself, and output normalization - shared by the single
        run and every segment of a chained run.
        """
        if self.pipeline_definition.get("remote_text_encoder", None) is not None:
            logger.info("Invoking remote text encoder")
            remote_config = self.pipeline_definition["remote_text_encoder"]
            prompt_embeds = remote_text_encoder(
                arguments.pop("prompt"),
                remote_config.get("url"),
                device=self.device,
            )
            arguments["prompt_embeds"] = prompt_embeds
        elif self.configuration.get("prompt_weighting", False):
            from ..prompt_weighting import apply_prompt_weighting

            # The step's device override travels with the call - embeddings
            # must land where the transformer runs
            apply_prompt_weighting(self.pipeline, arguments, self.device)

        # Run standard pipeline
        logger.debug("Running standard pipeline")
        # The default `pil` output is checked as diffusers postprocesses it,
        # before NaN becomes black; a float output after the call (#2018).
        # Both run before anything is saved, cached or encoded from it
        with guard_postprocess(self.pipeline, non_finite_context(self)):
            output = self._execute_pipeline(arguments)
        refuse_non_finite_output(self, output, arguments)

        # A raw tensor result - latents, embeddings - is held for the rest of the
        # workflow, so it rests in system memory instead of occupying the
        # accelerator that the next step needs. Pipelines consuming it place it back
        # on their own device.
        if hasattr(output, "to"):
            logger.debug("Moving tensor output to system memory")
            output = output.to("cpu")

        attach_audio_sample_rate(self.pipeline, output)
        output = attach_video_frame_rate(
            self.pipeline, output, requested=arguments.get("output")
        )
        warn_if_safety_checker_blanked(output)

        return output

    def _execute_pipeline(self, arguments):
        """Execute the pipeline inside the optional attention backend context."""
        attn_backend = self.configuration.get("attention_backend", None)
        return self._call_pipeline(arguments, attn_backend)

    def _call_pipeline(self, arguments, attn_backend):
        """Call the pipeline with optional attention backend and cache contexts.

        A modular pipeline is called without its None arguments, so a block's
        own default applies (diffusers 0.43 keeps an explicit None); a classic
        pipeline gets them as given (#1315, modular_arguments.py).
        """
        arguments = self._with_step_callback(arguments)
        self._check_refine(arguments)
        self._check_selflift(arguments)
        self._load_face_anchor(arguments)
        arguments = self._with_mask(arguments)
        arguments = self._with_held_audio(arguments)
        arguments = self._with_guides(arguments)
        arguments = self._with_guide_noise(arguments)
        arguments = self._with_latent_anchor(arguments)
        arguments = self._with_keyframes(arguments)
        # The experimental TST correction (#1196), installed for this call only
        arguments, tst = self._take_tst(arguments)
        # The experimental keystone attention re-split (#1391), likewise
        arguments, keystone_attention = self._take_keystone_attention(arguments, tst)
        # The turbo adapter held at 0 for the call's first N evaluations (#1326)
        arguments, lead_in = self._take_lead_in(arguments)
        # The load is over and the denoise loop is starting. Pipelines whose
        # signature has no step callback report nothing else at all, so this
        # is the only thing that distinguishes running from still loading
        emit_phase("generating", detail=self.segment_label or self.name)
        denoiser = _denoiser(self.pipeline)
        mark("call_started", compiled=is_compiled(denoiser))
        label = self.segment_label or self.name
        with contextlib.ExitStack() as stack:
            if attn_backend == SPARSE_BACKEND:
                # dw's own processor, never a diffusers backend (#931)
                install_sparse_for_call(self.pipeline, self.configuration, stack, label)
            elif attn_backend is not None:
                logger.info(f"Using attention backend: {attn_backend}")
                emit_log(
                    f"Using attention backend: {attn_backend}",
                    attention_backend=str(attn_backend),
                )
                stack.enter_context(attention_backend(attn_backend))
            # Entered after the uninstall callbacks are pushed, so it closes
            # (and reports a fallback) while the processors are still on
            stack.enter_context(sparse_call(self.pipeline, label))
            if tst is not None:
                from .h3_tst import step_list_refusal, tst_call

                skipped = step_list_refusal(self.pipeline, arguments)
                if skipped:
                    emit_warning(f"{label}: {skipped}")
                    tst = None
            if tst is not None:
                stack.enter_context(
                    tst_call(
                        self.pipeline,
                        tst,
                        arguments.get("num_inference_steps"),
                        label,
                    )
                )
            if keystone_attention is not None:
                from .h3_keystone_attention import keystone_attention_call

                stack.enter_context(
                    keystone_attention_call(self.pipeline, keystone_attention, label)
                )
            if lead_in is not None:
                from .h3_lead_in import evaluations, lead_in_call

                stack.enter_context(
                    lead_in_call(
                        self.pipeline,
                        lead_in,
                        evaluations(self.pipeline, arguments),
                        label,
                    )
                )

            stack.enter_context(captured_mag_calibration(self.pipeline, arguments))
            stack.enter_context(
                stateful_cache_context(self.pipeline, segment=self.segment_label)
            )
            if self._takes_step_callback():
                # Encode ends where the denoiser first runs
                stack.enter_context(denoise_start_hook(denoiser))
            else:
                # A modular pipeline takes no step callback at all, so this
                # is the only per-step signal it has: the denoise blocks
                # drive a tqdm bar, and a bar that reports each advance is
                # the difference between a slow run and a hung one
                stack.enter_context(reported_progress_bars(self.pipeline))
                # The bar only covers the denoise loop; the blocks around it
                # are where the lead-in's minutes go (#95)
                stack.enter_context(
                    reported_blocks(self.pipeline, self.segment_label or self.name)
                )

            try:
                if arguments.get(REFINE_TILES_INPUT) is not None:
                    output = run_tiled_refine(
                        self.pipeline, arguments, self.segment_label or self.name
                    )
                elif skips_decode(self.pipeline, arguments):
                    # An H3 refine whose output asks for no decoded media
                    # leaves the decode blocks out (#1377)
                    output = run_without_decode(
                        self.pipeline,
                        call_arguments(self.pipeline, arguments),
                        self.segment_label or self.name,
                    )
                else:
                    # A modular call drops its None arguments (the None
                    # rule, dw/pipeline_processors/modular_arguments.py)
                    output = self.pipeline(**call_arguments(self.pipeline, arguments))
            except IndexError as e:
                cache = self.configuration.get("cache")
                if (
                    isinstance(cache, dict)
                    and cache.get("type") == "faster"
                    and not cache.get("is_guidance_distilled")
                    and "faster_cache" in "".join(traceback.format_tb(e.__traceback__))
                ):
                    raise ValueError(
                        f"The faster cache failed ({e}). It "
                        f"assumes a cond/uncond batch of 2; a guidance-distilled "
                        f"model (FLUX.1-dev) needs cache.is_guidance_distilled: true"
                    ) from e
                raise
            mark("call_ended")
            return output

    def _takes_step_callback(self):
        """Whether this pipeline names `callback_on_step_end` in its own
        signature. Only a pipeline that names the parameter explicitly gets
        one - a **kwargs signature is no promise the pipeline honors it, and
        a ModularPipeline (H3, LTX-2, Qwen-Image) has no such parameter at
        all, which is why it needs the progress-bar route instead."""
        try:
            parameters = inspect.signature(self.pipeline.__call__).parameters
        except (TypeError, ValueError):
            return False
        return "callback_on_step_end" in parameters

    def _with_step_callback(self, arguments):
        """Inject a callback_on_step_end that reports per-step progress to the
        active run context and raises when the run has been cancelled.

        Workflow JSON cannot express a callable, so this is the only way a
        diffusion-step callback ever reaches a pipeline call.
        """
        if not self._takes_step_callback():
            return arguments

        run_context = get_context()
        # A fixed step list runs len - 1 passes and takes no
        # num_inference_steps (#1316, dw/step_passes.py)
        num_steps = step_list_passes(self.pipeline, arguments) or arguments.get(
            "num_inference_steps", None
        )

        def on_step_end(pipe, step_index, timestep, callback_kwargs):
            mark("pass_ended")
            total = getattr(pipe, "_num_timesteps", None) or num_steps
            run_context.emit(
                "pipeline_step",
                step=step_index + 1,
                total_steps=total,
                **first_pass_field(),
            )
            # Past the last step the pipeline still has to decode the latents,
            # which on video is minutes with the bar sitting at 100%
            if total is not None and step_index + 1 >= total:
                emit_phase("decoding")
            run_context.check_cancelled()
            return callback_kwargs

        return {**arguments, "callback_on_step_end": on_step_end}

    def load_optional_component(
        self, component_name, from_pretrained_arguments, default_device
    ):
        """Load an optional component if specified in pipeline definition.

        Returns:
            True when the component was loaded into from_pretrained_arguments
        """
        component_definition = self.pipeline_definition.get(component_name, None)

        if component_definition is not None:
            if has_switch(component_name, component_definition):
                # a boolean switch was applied before the run reached a load
                raise ValueError(
                    not_a_boolean(component_name, component_definition[ENABLED_KEY])
                )
            logger.info(f"Loading component: {component_name}")
            component_configuration = component_definition.get("configuration", None)
            if component_configuration is not None:
                # A copy for the same reason the pipeline's own arguments are copied:
                # what goes in here is consumed by load_component, and the definition
                # is the workflow's, not this load's
                component_from_pretrained_arguments = dict(
                    component_definition["from_pretrained_arguments"]
                )

                # Handle quantization configuration
                quantization_configuration = get_quantization_configuration(
                    component_definition
                )
                if quantization_configuration is not None:
                    logger.debug(f"Adding quantization config for {component_name}")
                    component_from_pretrained_arguments["quantization_config"] = (
                        quantization_configuration
                    )

                device = resolve_device(
                    component_configuration.get("device", default_device)
                )

                component = load_component(
                    component_name,
                    component_configuration,
                    component_from_pretrained_arguments,
                    device,
                    kept_off=kept_off_by_pipeline(
                        self.configuration,
                        component_name,
                        component_configuration,
                        device,
                    ),
                )

                logger.debug(f"Loaded optional component: {component_name}")
                from_pretrained_arguments[component_name] = component
                return True
        return False

    def configure_loaded_components(self):
        # Configure VAE settings
        vae = self.configuration.get("vae", {})
        if vae.get("enable_slicing", False):
            logger.debug("Enabling VAE slicing")
            self.pipeline.vae.enable_slicing()
        if vae.get("enable_tiling", False):
            logger.debug("Enabling VAE tiling")
            self.pipeline.vae.enable_tiling()
        if vae.get("channels_last", False):
            logger.debug("Setting VAE memory format")
            self.pipeline.vae.to(memory_format=torch.channels_last)

        # Configure UNet settings
        unet = self.configuration.get("unet", {})
        if unet.get("enable_forward_chunking", False):
            logger.debug("Enabling UNet forward chunking")
            self.pipeline.unet.enable_forward_chunking()
        if unet.get("channels_last", False):
            logger.debug("Setting UNet memory format")
            self.pipeline.unet.to(memory_format=torch.channels_last)

        # Configure UNet attention processor
        if unet.get("attn_processor_type", None) is not None:
            logger.debug("Enabling UNet custom attention processor")
            attn_processor = unet["attn_processor_type"]()
            self.pipeline.unet.set_attn_processor(attn_processor)

        # Configure transformer settings
        transformer = self.configuration.get("transformer", {})
        if transformer.get("attn_processor_type", None) is not None:
            logger.debug("Enabling transformer custom attention processor")
            attn_processor = transformer["attn_processor_type"]()
            self.pipeline.transformer.set_attn_processor(attn_processor)

        # configure optional components
        for component_name in declared_component_names(self.pipeline_definition):
            component_configuration = self.configuration.get(component_name, None)
            if component_configuration is None:
                continue

            # get_component() raises on a genuinely missing attribute (a typo) and
            # returns None for one that is registered but unloaded - both cases are
            # unconfigurable, so both are skipped here exactly as a plain missing
            # component always was
            try:
                component = get_component(self.pipeline, component_name)
            except ValueError:
                component = None

            if component is not None:
                logger.debug(f"Configuring optional component: {component_name}")
                torch_dtype = component_configuration.get("torch_dtype", None)
                if torch_dtype is not None:
                    logger.debug(f"Setting {component_name} torch dtype: {torch_dtype}")
                    component.to(torch_dtype)
