"""LoRA candidates from the Hugging Face Hub - the one place dw searches the
Hub on its own, and only when `recommend_loras` asks.

Exact base: the search is `list_models(filter="base_model:adapter:<repo>")`,
so an adapter declared for another revision of a family never appears.
Nothing is downloaded: the file list and card come with the listing
(`expand=`), and the weight file's safetensors header is a range read, which
is enough to tell a `load_lora_weights` layout from one that will not load
(the FastH3 full-weight diff, #585). A repo holding only pickle `.bin`
weights is dropped - dw does not offer to load pickles.

Whether a layout loads depends on the base's diffusers LoRA mixin, so the
warning is judged per base (#2040 stage 2). `MEASURED_LOADERS` names the
bases whose mixin stage 1 measured (`bench/records/aitoolkit-lora-load.md`)
and the mixin it is; `tests/test_lora_hub.py` pins each claim below to that
mixin's own converter, so a diffusers that changes it fails a test:
- full-weight `.diff`/`.diff_b` keys: MiniMax-H3's converter raises on them
  (`will_not_load`); Klein's and LTX-2.5's pass them through and peft loads
  only the LoRA factors (`full_weight_dropped`). A file with no LoRA factors
  beside them loads nothing anywhere, and dw refuses a load that matched
  nothing (`will_not_load`).
- LoKr (`lokr_w1`/`lokr_w2`): none of the three converts it (`will_not_load`);
  diffusers converts it for other families (Z-Image, FLUX.2), so an
  unmeasured base gets the `lokr` label and no warning.
- a peft dump (peft's `.default.` infix, no component prefix: lightx2v's
  turbo LoRAs, over diffusers or original module names): MiniMax-H3's mixin
  re-keys it under `transformer.` and it loads; Klein's and LTX-2.5's leave
  it unrouted and dw's re-keying refuses `.default.` (`will_not_load`).
  An unmeasured base gets the `peft_dump` label and no warning.
- lowercase `lora_a`/`lora_b` and keys with no component prefix that are not
  all peft factors (DMAD's): no mixin maps them, so nothing loads
  (`will_not_load`). A file whose keys are all bare peft factors is the one
  dw re-keys itself (`dw/pipeline_processors/lora_keys.py`): `bare_keys`.

What comes back is a candidate to trial, never a recommendation: download
counts are the only quality signal the Hub has.
"""

import logging
import threading

from .lora_catalog import is_repo_id
from .pipeline_processors.lora_keys import has_component_prefix, is_bare_key

logger = logging.getLogger("dw")

HUB_TIMEOUT = 20.0
HEADER_TIMEOUT = 5.0
SEARCH_EXPAND = [
    "downloads",
    "likes",
    "lastModified",
    "gated",
    "cardData",
    "sha",
    "siblings",
]
SAFETENSORS = ".safetensors"
KOHYA_PREFIXES = ("lora_unet_", "lora_te")
FULL_WEIGHT_SUFFIXES = (".diff", ".diff_b")
DIFFUSERS_MARKERS = ("lora_A", "lora_B")
KOHYA_MARKERS = ("lora_down", "lora_up")
LOKR_MARKER = ".lokr_"
# The adapter-name infix peft's own state dict carries (`lora_A.default.weight`)
PEFT_INFIX = ".default."
# peft's factor names spelt lowercase, as a whole dotted segment (TaoMate's)
LOWERCASE_FACTORS = frozenset({"lora_a", "lora_b"})
# The original checkpoint's module names, as ai-toolkit and the LTX trainer
# write them; the mixins convert these themselves
ORIGINAL_PREFIXES = ("diffusion_model.", "model.diffusion_model.")
# Formats no mixin loads on any base
NEVER_LOADS = ("lowercase", "unprefixed")
# Bases stage 1 of #2040 measured, by the diffusers LoRA mixin that loads them
MEASURED_LOADERS = {
    "MiniMaxAI/MiniMax-H3": "MiniMaxH3LoraLoaderMixin",
    "black-forest-labs/flux-3-image-klein": "Flux3LoraLoaderMixin",
    "black-forest-labs/flux-3-image-klein-pup": "Flux3LoraLoaderMixin",
    "Lightricks/LTX-2.5-Diffusers": "LTX2LoraLoaderMixin",
}
# Mixins whose converter raises on a full-weight key rather than passing it on
REFUSES_FULL_WEIGHT = frozenset({"MiniMaxH3LoraLoaderMixin"})
# Mixins that re-key an unprefixed peft dump under their transformer themselves
READS_PEFT_DUMP = frozenset({"MiniMaxH3LoraLoaderMixin"})
CARD_TEXT_LIMIT = 200
MAX_SEARCH_TERMS = 4
BUSY_ERROR = "A Hub search is already running on this server; try again shortly"
# one Hub search per server, released when the worker finishes (not at the timeout),
# so a hung search cannot stack threads.
_IN_FLIGHT = threading.Lock()


def classify_format(keys):
    """Which layout a LoRA's tensor names are in. A full-weight diff is
    checked first, whatever else the file holds, then LoKr and Kohya; peft
    factors are `original` under the checkpoint's own prefix, `lowercase`
    when spelt `lora_a`, `bare_keys` when every key is a bare peft factor,
    `peft_dump` when no key names a component and they carry peft's
    `.default.` infix, `unprefixed` when no key names a component, else
    `diffusers`."""
    keys = list(keys)
    if any(key.endswith(FULL_WEIGHT_SUFFIXES) for key in keys):
        return "full_weight"
    if any(LOKR_MARKER in key for key in keys):
        return "lokr"
    if any(key.startswith(KOHYA_PREFIXES) for key in keys):
        return "kohya"
    if any(marker in key for key in keys for marker in KOHYA_MARKERS):
        return "kohya"
    if any(LOWERCASE_FACTORS.intersection(key.split(".")) for key in keys):
        return "lowercase"
    if not any(marker in key for key in keys for marker in DIFFUSERS_MARKERS):
        return "unknown"
    if any(key.startswith(ORIGINAL_PREFIXES) for key in keys):
        return "original"
    if is_bare_key(keys):
        return "bare_keys"
    if not any(has_component_prefix(key) for key in keys):
        if any(PEFT_INFIX in key for key in keys):
            return "peft_dump"
        return "unprefixed"
    return "diffusers"


def load_warning(form, keys, base):
    """The warning a `form` file earns on `base`, or None when it loads."""
    loader = MEASURED_LOADERS.get(base)
    if form == "full_weight":
        factors = any(m in key for key in keys for m in DIFFUSERS_MARKERS)
        if loader in REFUSES_FULL_WEIGHT or not factors:
            return "will_not_load"
        return "full_weight_dropped"
    if form in NEVER_LOADS or (form == "lokr" and loader is not None):
        return "will_not_load"
    if form == "peft_dump" and loader not in READS_PEFT_DUMP and loader is not None:
        return "will_not_load"
    if form == "unknown":
        return "unknown_format"
    return None


def _card_value(card, key):
    if card is None:
        return None
    value = card.get(key) if hasattr(card, "get") else getattr(card, key, None)
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, str):
        value = value[:CARD_TEXT_LIMIT]
    return value


def _searches(query, terms):
    """The search strings to run: the request as typed, then each term (up to
    MAX_SEARCH_TERMS to prevent unbounded amplification). No terms (a stop-word
    or empty query) is one unfiltered search."""
    if not terms:
        return [None]
    searches = []
    for search in [(query or "").strip()] + terms[:MAX_SEARCH_TERMS]:
        if search and search not in searches:
            searches.append(search)
    return searches


def _inspect(api, info, base, base_modified):
    """One listing row as a candidate, or None for a repo with no
    safetensors weights. A repo with several weights is judged by the first
    by name, and offers no `as_lora`: which file to load is the caller's."""
    weights = sorted(
        s.rfilename for s in info.siblings or [] if s.rfilename.endswith(SAFETENSORS)
    )
    if not weights:
        return None
    warnings = []
    weight = weights[0] if len(weights) == 1 else None
    if weight is None:
        warnings.append("multiple_weights")
    form = "unknown"
    try:
        header = api.parse_safetensors_file_metadata(
            info.id, weights[0], revision=info.sha, timeout=HEADER_TIMEOUT
        )
        keys = list(header.tensors.keys())
        form = classify_format(keys)
        warning = load_warning(form, keys, base)
        if warning:
            warnings.append(warning)
    except Exception as error:  # one candidate's failure is its warning
        logger.info(f"LoRA header for {info.id} unreadable: {error}")
        warnings.append("header_unreadable")
    card = info.card_data
    license_id = _card_value(card, "license")
    if not license_id:
        warnings.append("no_license")
    if info.gated:
        warnings.append("gated")
    if base_modified and info.last_modified and info.last_modified < base_modified:
        warnings.append("stale")
    candidate = {
        "source": "hub",
        "status": "candidate",
        "model_name": info.id,
        "trigger": _card_value(card, "instance_prompt"),
        "license": license_id,
        "gated": bool(info.gated),
        "downloads": info.downloads or 0,
        "likes": getattr(info, "likes", 0) or 0,
        "last_modified": info.last_modified.isoformat() if info.last_modified else None,
        "format": form,
        "warnings": warnings,
    }
    if weight is None:
        candidate["weights"] = weights
    else:
        candidate["as_lora"] = {
            "model_name": info.id,
            "weight_name": weight,
            "revision": info.sha,
            "scale": 1.0,
        }
    return candidate


def hub_candidates(bases, query, terms, limit, rejected, api):
    """Up to `limit` candidates for `bases`, most downloaded first, plus a
    `rejected` row for each catalog-rejected repo the search turned up."""
    found, base_of = {}, {}
    for base in bases:
        for search in _searches(query, terms):
            for info in api.list_models(
                filter=f"base_model:adapter:{base}",
                search=search,
                sort="downloads",
                limit=limit * 3,
                expand=SEARCH_EXPAND,
            ):
                if not is_repo_id(info.id) or info.id in found:
                    continue
                found[info.id] = info
                base_of[info.id] = base
    base_modified = {}
    for base in bases:
        try:
            base_modified[base] = api.model_info(base).last_modified
        except Exception as error:
            logger.info(f"Base {base} last-modified unreadable: {error}")
    results, offered = [], 0
    for info in sorted(found.values(), key=lambda i: -(i.downloads or 0)):
        if offered >= limit:
            break
        if info.id in rejected:
            results.append(
                {
                    "source": "hub",
                    "status": "rejected",
                    "model_name": info.id,
                    "reason": rejected[info.id],
                }
            )
            continue
        base = base_of[info.id]
        candidate = _inspect(api, info, base, base_modified.get(base))
        if candidate is not None:
            results.append(candidate)
            offered += 1
    return results


def _failure(error):
    """The `hub_error` for an exception: its type, or the HTTP status when it
    carries a response. Never its text - an OSError from the HF cache names
    the server's home directory - so the log keeps the full error."""
    logger.warning(f"Hub search failed: {type(error).__name__}: {error}")
    status = getattr(getattr(error, "response", None), "status_code", None)
    detail = f"HTTP {status}" if isinstance(status, int) else type(error).__name__
    return f"Hub search failed ({detail})"


def search_hub(bases, query, terms, limit, rejected, api=None, timeout=HUB_TIMEOUT):
    """`(results, hub_error)`. Never raises: an unreachable, rate-limited or
    slow Hub is reported, and the caller still answers with the catalog. A
    second concurrent call answers BUSY_ERROR."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    if not _IN_FLIGHT.acquire(blocking=False):
        return [], BUSY_ERROR
    outcome = {}

    def run():
        try:
            outcome["results"] = hub_candidates(
                bases, query, terms, limit, rejected, api
            )
        except Exception as error:
            outcome["error"] = _failure(error)
        finally:
            _IN_FLIGHT.release()

    # A daemon thread: a hung Hub request must not hold up server shutdown
    try:
        worker = threading.Thread(target=run, name="lora-hub-search", daemon=True)
        worker.start()
    except Exception as error:
        _IN_FLIGHT.release()
        return [], _failure(error)
    except BaseException:
        _IN_FLIGHT.release()
        raise
    worker.join(timeout)
    if worker.is_alive():
        return [], f"Hub search timed out after {timeout:g} s"
    if "error" in outcome:
        return [], outcome["error"]
    return outcome["results"], None
