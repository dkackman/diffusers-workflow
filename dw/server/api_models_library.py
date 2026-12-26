"""Response models for the library routes: workspaces, workflows, prompts, enhancer
presets, LoRAs, the asset library, and one gallery file's marks and request links.
The requests ledger's models live in `api_models_requests.py`. Part of the UI response
contract `api_models.py` re-exports."""

from typing import Any, Literal

from pydantic import (
    ConfigDict,
    Field,
)

from .api_models_base import ApiModel, OutputKind, sometimes
from ..lora_catalog import STATUS_ORDER
from .catalog_shape import SHAPES, TRAITS

Origin = Literal["workspace", "common", "examples", "builtin"]
Shape = Literal[SHAPES]
Trait = Literal[TRAITS]
InputKind = Literal["image", "video", "audio", "file"]


class LibraryRoot(ApiModel):
    root: str
    origin: Origin
    writable: bool


class ShadowedEntry(ApiModel):
    name: str
    origin: Origin
    shadowed_by: Origin


class DiskUsage(ApiModel):
    files: int
    bytes: int


class Dated(ApiModel):
    mtime: float = sometimes("Epoch seconds its file last changed; times=true only.")
    created: float = sometimes("Birth time, if the filesystem has it; times=true only.")


class WorkspaceInfo(Dated):
    mtime: float = sometimes(
        "The newest mtime of its folders and their direct entries; times=true only."
    )
    name: str
    default: bool
    root: str | None
    workflows: str
    assets: str | None
    outputs: str
    prompts: str | None
    common_assets: str | None
    usage: DiskUsage = sometimes("Roughly how much disk it holds; listings only.")
    note: str = sometimes("The workspace's note, when it has one; listings only.")
    folder: str = sometimes(
        "The sidebar folder it is filed in; '' when it was taken out of one. "
        "Absent when it was never placed; listings only."
    )


class WorkspaceList(ApiModel):
    workspace_root: str | None
    default: str
    workspaces: list[WorkspaceInfo]


class WorkspaceFolders(ApiModel):
    placed: dict[str, str] = Field(
        description="Every placed workspace's folder; '' is outside every folder."
    )


class WorkspaceDeleted(ApiModel):
    name: str
    deleted: bool
    contents: dict[str, DiskUsage] = Field(description="What it held, per folder.")


class CopiedItems(ApiModel):
    runs: list[str] = Field(description="`<workflow>/<run id>` of each run copied.")
    assets: list[str] = Field(
        description="Library-relative path of each asset file copied."
    )


class WorkspaceCopied(ApiModel):
    """What a copy between workspaces did (`POST /api/workspaces/{name}/copy`)."""

    source: str
    destination: str
    copied: CopiedItems
    already_present: list[str] = Field(
        description="Runs the destination already held (`<workflow>/<run id>`) and "
        "assets it held with identical bytes (library-relative path) - skipped."
    )
    renumbered: dict[str, dict[str, int]] = Field(
        description="Runs whose `vN` changed, `<workflow>/<run id>` to `{from, to}`."
    )
    warnings: dict[str, Any] = Field(
        description="`unresolved_output_refs`, `absolute_paths`, `no_jobs`: where each applies."
    )
    bytes_linked: int
    bytes_copied: int


class WorkflowCost(ApiModel):
    """A measured run, as the workflow's own `cost` block declares it."""

    model_config = ConfigDict(extra="allow")

    device: str
    name: str = sometimes()
    vram_gb: int | float
    minutes: int | float


class WorkflowCard(Dated):
    """One workflow in the full listing; `view=compact` answers a smaller shape."""

    kinds: list[str]
    steps: int
    variables: int
    variable_names: list[str]
    description: str
    configures: str = sometimes(
        "For a model config: the template it is a tuned instance of; '' for a "
        "template. Absent when the file could not be read."
    )
    configures_missing: str = sometimes("A `configures` that names no workflow.")
    prompt_refs: list[str]
    inputs: dict[str, InputKind] = sometimes(
        "Each variable feeding a media argument, and its kind; inputs=true only."
    )
    shape: Shape = Field(description="What the workflow makes, derived by the server.")
    traits: list[Trait] = Field(
        description="Sorted facts about how the output is made or what it needs."
    )
    summary: str = Field(
        description="The description's first sentence, clipped - what a card shows."
    )
    lists: dict[str, Any]
    constraints: dict[str, Any]
    cost_drivers: dict[str, Any]
    cost: list[WorkflowCost] | None = Field(
        description="Measured runs, one per device the maintainer measured on; null "
        "means unknown, never derived."
    )
    observed: dict[str, Any] = sometimes("This box's own history for it.")
    origin: Origin
    writable: bool = Field(
        description="False for a read-only source: offer save-a-copy, not delete."
    )


class BuiltinWorkflows(ApiModel):
    workflows: list[str] = Field(
        description="Packaged fragments, each as a step names it after `builtin:`."
    )


class WorkflowList(ApiModel):
    workspace: str
    libraries: list[LibraryRoot] = Field(
        description="The search path in order; the writable workspace root is where "
        "a save lands, whatever library a workflow was read from."
    )
    workflows: list[str]
    details: dict[str, WorkflowCard]
    shadowed: list[ShadowedEntry]
    cost_basis: str


class WorkflowSaved(ApiModel):
    name: str
    workspace: str
    origin: Origin
    warnings: list[str]
    shape: Shape
    traits: list[Trait]
    summary: str


class WorkflowDeleted(ApiModel):
    name: str
    workspace: str
    origin: Origin
    deleted: bool


class PromptCard(Dated):
    description: str
    intended_model: str
    tags: list[str]
    text: str = sometimes("Absent when the listing was asked for without text.")
    text_chars: int = sometimes("The text's length, in place of `text`.")
    origin: Origin = Field(
        description="Which library the prompt came from, and whether a save can "
        "reach it."
    )
    writable: bool


class PromptList(ApiModel):
    libraries: list[LibraryRoot]
    prompts: list[str]
    details: dict[str, PromptCard]
    shadowed: list[ShadowedEntry]


class PromptSaved(ApiModel):
    name: str


class Deleted(ApiModel):
    name: str
    deleted: bool


class EnhancerPreset(ApiModel):
    key: str
    label: str
    default_model: str
    models: list[str]
    intended_models: list[str]
    placeholder: str


class EnhancerPresets(ApiModel):
    presets: list[EnhancerPreset]


# The LoRA catalog listing (GET /api/loras): a row is a stored catalog entry
# (dw/lora_catalog_schema.json) plus where it came from. Every field the schema allows
# is declared, so the strict suite fails on a key the model lacks rather than the route
# dropping it; numbers are `int | float`, so a stored `1` goes out as `1`, not `1.0`.


class LoraScale(ApiModel):
    default: int | float
    range: list[int | float] = sometimes("`[low, high]`, when the entry states one.")


class LoraEvidence(ApiModel):
    note: str
    job: str = sometimes()
    issue: int = sometimes()


class LoraRow(ApiModel):
    name: str = Field(description="The entry's catalog name: its path under loras/.")
    origin: Origin = Field(description="Which library root the entry came from.")
    writable: bool
    model_name: str = Field(description="The LoRA's Hub repo (owner/name).")
    base_models: list[str] = Field(description="The base repos it was made for.")
    description: str
    use_when: str
    status: Literal[tuple(STATUS_ORDER)]
    weight_name: str = sometimes(
        "The .safetensors file in the repo, when it has several."
    )
    revision: str = sometimes("The commit or branch the entry pins.")
    workflow: str | list[str] | None = sometimes(
        "The base's workflow partition(s) the LoRA fits; null or absent for any."
    )
    trigger: str = sometimes("Words the prompt needs for the LoRA to act.")
    scale: LoraScale = sometimes("The scale the entry states; absent on some entries.")
    stacks_with: list[str] = sometimes()
    evidence: list[LoraEvidence] = sometimes()
    license: str = sometimes()
    tags: list[str] = sometimes()


class ResolvedBase(ApiModel):
    repo: str
    workflow: str | None


class LoraList(ApiModel):
    libraries: list[LibraryRoot]
    resolved: list[ResolvedBase] = sometimes(
        "The bases `model` resolved to; only when `model` was given."
    )
    loras: list[LoraRow] = Field(
        description="Matching entries, rejected ones included, sorted by name."
    )


# An asset library entry may also be a .cube colour lookup table
AssetKind = Literal["image", "video", "audio", "text", "lut", "font"]


# Assets have no packaged (builtin) library
AssetOrigin = Literal["workspace", "common", "examples"]


class AssetLibraryRoot(ApiModel):
    root: str
    origin: AssetOrigin
    writable: bool


class AssetFile(ApiModel):
    name: str
    reference: str
    folder: str
    kind: AssetKind
    size: int
    mtime: int | float
    origin: AssetOrigin = Field(
        description="Which library it came from: this workspace's own, the `common` "
        "one every workspace shares, or a read-only examples tree - why a delete "
        "can answer 403."
    )
    writable: bool
    url: str
    absolute_url: str = sometimes()
    used_by: list[str] = sometimes(
        "This workspace's own workflows that name it in an `asset:` reference, "
        "when any do"
    )
    note: str = sometimes("The asset's note, when it has one.")
    duration_seconds: int | float | None = sometimes(
        "An audio or video asset's length, with `media=true`."
    )


class ShadowedAsset(ApiModel):
    name: str
    reference: str
    folder: str
    kind: AssetKind
    size: int
    mtime: int | float
    origin: AssetOrigin
    writable: bool
    shadowed_by: AssetOrigin


class AssetList(ApiModel):
    workspace: str
    libraries: list[AssetLibraryRoot]
    assets: list[AssetFile]
    folders: list[str]
    shadowed: list[ShadowedAsset]
    total: int = sometimes("Assets matching the prefix, before `limit` cut them")
    shadowed_total: int = sometimes("Shadowed names matching, before `limit`")


class Uploaded(ApiModel):
    reference: str
    workspace: str
    url: str
    absolute_url: str = sometimes()
    shared: bool


class Kept(ApiModel):
    reference: str
    name: str
    workspace: str
    linked: bool
    shared: bool


class AssetDeleted(ApiModel):
    name: str
    workspace: str
    reference: str
    deleted: bool
    origin: AssetOrigin


# ------------------------------------- a gallery file's marks and links


class GalleryLinkedJob(ApiModel):
    """A job linked to a request item that published the file - wrote it or
    republished it from the step cache."""

    id: str
    request: str
    item: str | None
    attempt: int | None = Field(
        description="The job's 1-based place among the item's attempts; null "
        "when the request no longer lists it."
    )


class StarSet(ApiModel):
    name: str
    starred: bool


class NoteSet(ApiModel):
    target: str
    note: str | None = Field(description="The effective note after the write.")
    note_source: Literal["file", "run"] | None = Field(
        description="Whose note `note` is; null for a workspace or no note."
    )


class NoteRead(ApiModel):
    target: str
    note: str | None = Field(
        description="The target's own note, never the run's a file falls back to."
    )
    etag: str = Field(
        description="What `If-Match` on PUT /api/notes names to replace only this note."
    )


class GalleryFile(ApiModel):
    name: str
    folder: str
    subfolder: str = Field(
        description="What followed the run id in the file's path - the `final` / "
        "`intermediate` a step's `result.subfolder` chose, `''` for none."
    )
    run_id: str = Field(
        description="The run that wrote the file, `''` under the flat layout."
    )
    version: int | None = Field(
        description="That run's ordinal among the workflow's runs - what the grid "
        "shows as `v4`. Never renumbered, so a deleted sibling leaves a gap. Null "
        "when there is no run."
    )
    url: str
    absolute_url: str = sometimes()
    kind: OutputKind
    size: int
    mtime: int | float
    label: str
    duration_seconds: int | float | None = sometimes(
        "An audio or video file's length, with `media=true`."
    )
    role: Literal["final", "intermediate"] | None = sometimes(
        "`final` for a deliverable, `intermediate` for a file a later step or "
        "run consumed; null under the flat layout or when no manifest lists the file."
    )
    note: str = sometimes("The effective note: the file's own, else its run's.")
    starred: bool = sometimes("True when the file is starred; absent otherwise.")


class GalleryList(ApiModel):
    files: list[GalleryFile] = Field(description="Newest first.")
    total: int
    offset: int
    limit: int
    folders: list[str]
    subfolders: list[str]
    workspace: str
    prompts: dict[str, str] = sometimes(
        "Run id -> the `prompt` argument its job was submitted with, "
        "with `prompts=true`."
    )


class OutputDeleted(ApiModel):
    name: str
    deleted: bool
    run_swept: str | None = Field(
        description="The run directory the delete emptied and removed, if any."
    )


# ---- preferences (dw/server/routes/preferences.py)
PreferenceSource = Literal["shipped", "server"]
PreferenceTier = Literal["draft", "standard", "best"]


class PreferenceResolution(ApiModel):
    """This host's pick at one tier, or why there is none."""

    target: str = sometimes("The workflow this host resolves the tier to.")
    skipped: list[Any] = sometimes(
        "Each earlier target passed over, with the reason (mps-only, ...). "
        "With `error`, when no target fits this host: every target, each "
        "with why it was passed over."
    )
    notes: list[str] = sometimes()
    line: str = sometimes("The line a validate plan prints for this pick.")
    error: str = sometimes("The refusal validate would give at this tier.")


class PreferenceContract(ApiModel):
    """The arguments every target of a key takes, from the shipped file."""

    required: list[str] = Field(description="Arguments each target must take.")
    optional: list[str] = Field(description="Arguments a target may take.")


class PreferenceEntry(ApiModel):
    source: PreferenceSource = Field(
        description="`server` when this server's overlay replaces the shipped key."
    )
    etag: str = Field(
        description="What `If-Match` on PUT or DELETE /api/preferences/{key} names."
    )
    ladder: dict[str, Any] = Field(
        description="Tier -> the ordered targets, first that fits this host wins."
    )
    resolutions: dict[str, PreferenceResolution] = sometimes(
        "With `resolve=true`: this host's pick per tier."
    )
    used_by: list[str] = sometimes(
        "With `resolve=true&full=true`: the catalog workflows that reach this "
        "key, directly or through composed workflows, sorted."
    )
    contract: PreferenceContract = sometimes(
        "With `resolve=true&full=true`, when the shipped file has one: the "
        "arguments the key's targets take."
    )


class PreferencesRead(ApiModel):
    default_tier: PreferenceTier = Field(
        description="The tier a `preference:` reference without `tier` resolves at."
    )
    etag: str = Field(
        description="What `If-Match` on PUT /api/preferences names, over `default_tier`."
    )
    preferences: dict[str, PreferenceEntry]


class PreferenceSet(ApiModel):
    """The key as PUT stored it. Its own model, not a PreferenceEntry: PUT
    never sets `used_by` or `contract`."""

    key: str
    source: PreferenceSource = Field(
        description="`server` when this server's overlay replaces the shipped key."
    )
    etag: str = Field(
        description="What `If-Match` on PUT or DELETE /api/preferences/{key} names."
    )
    ladder: dict[str, Any] = Field(
        description="Tier -> the ordered targets, first that fits this host wins."
    )
    resolutions: dict[str, PreferenceResolution] = sometimes(
        "This host's pick per tier."
    )


class PreferenceReset(ApiModel):
    key: str
    removed: bool = Field(
        description="True when the key was the server's own and is now gone."
    )
    source: PreferenceSource = sometimes()
    etag: str = sometimes()
    ladder: dict[str, Any] = sometimes()
    resolutions: dict[str, PreferenceResolution] = sometimes()


class DefaultTierWrite(ApiModel):
    default_tier: PreferenceTier


class DefaultTierSet(ApiModel):
    default_tier: PreferenceTier
    etag: str


class PreferenceCheckRequest(ApiModel):
    ladder: dict[str, Any] = Field(
        description="The unsaved ladder: tier -> an ordered list of targets."
    )
    # default_factory leaves `default` out of the schema, so the generated
    # client type is `full?: boolean`
    full: bool = Field(
        default_factory=bool,
        description="Probe gated access and downloads as admission does (Hub "
        "calls); false reads only what is on this box.",
    )
    known_blocked: list[str] = Field(
        default_factory=list,
        description="With `full=false`: targets the last full check found "
        "gated for this box, skipped without asking the Hub.",
    )


class PreferenceTierCheck(ApiModel):
    """What saving the ladder would give at one tier."""

    target: str = sometimes("The workflow this host would resolve the tier to.")
    skipped: list[Any] = sometimes(
        "Each earlier target passed over, with the reason. With `error`, when "
        "no target fits this host: every target, each with why."
    )
    notes: list[str] = sometimes()
    after: list[str] = sometimes(
        "The targets after the pick: fallbacks, not checked here."
    )
    error: str = sometimes("The refusal validate would give at this tier.")
    target_errors: dict[str, str] = sometimes(
        "Target -> why saving the ladder would refuse it."
    )
    warnings: dict[str, list[str]] = sometimes(
        "Target -> each argument the key's contract requires that it does not take."
    )


class PreferenceCheck(ApiModel):
    tiers: dict[str, PreferenceTierCheck] = Field(
        description="Per tier in the ladder, in tier order."
    )
