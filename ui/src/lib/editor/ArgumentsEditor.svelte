<script lang="ts">
  import {
    Button,
    FormHelperText,
    FormLabel,
    Select,
    SelectItem,
    TextArea,
    TextInput,
  } from 'carbon-components-svelte'
  import Suggest from '../ui/Suggest.svelte'
  import { SvelteMap } from 'svelte/reactivity'
  import { PROMPT, reference } from '../references'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import ExpandingText from './ExpandingText.svelte'
  import ReferenceField from '../ui/ReferenceField.svelte'
  import type { FieldKind } from '../referenceField'
  import {
    classDescription,
    displayValue,
    isReference,
    widgetFor,
  } from '../editor'
  import { addedArgument, commitArgument, keepsNull } from './commit'
  import {
    mediaKindFor,
    mediaLocation,
    withMediaLocation,
  } from '../mediaArguments'
  import { promptLibrary } from '../promptlib.svelte'
  import { promptTooltip } from '../prompts'
  import { referenceCompletions } from '../refcomplete.svelte'
  import ClampedText from '../ui/ClampedText.svelte'
  import { latestOnly } from '../latest'
  import { sleep } from '../poll'
  import type { PipelineDescription, StepArguments } from '../types'
  import { resource } from '../resource.svelte'

  let {
    args = $bindable(),
    componentType,
    target = 'call',
    hide = [],
    suggestions = [],
    earlier = () => [],
  }: {
    // Absent on a step that sets none; the first one added creates it
    args?: StepArguments
    componentType: string
    target?: 'call' | 'init' | 'load' | 'task'
    hide?: string[]
    suggestions?: readonly string[]
    // The earlier steps' results a media argument of `kind` can take
    earlier?: (kind?: FieldKind) => string[]
  } = $props()

  // Element ids are per instance: two steps both taking 'prompt' would
  // otherwise share id="arg-prompt", and a label click would focus the
  // wrong step's field
  const uid = $props.id()

  let showAll = $state(false)

  // Debounced: the class name arrives keystroke by keystroke, and every
  // prefix would otherwise fire (and cache) a doomed lookup. A class's
  // description never changes while the server runs, so it watches nothing
  const typing = latestOnly()
  const lookup = resource(
    async () => {
      const [wanted, kind] = [componentType, target]
      const current = typing()
      if (!wanted) return null
      await sleep(300)
      if (!current()) return null
      const found = await classDescription(wanted, kind)
      if (found && current()) recommit(found)
      return found
    },
    { watch: [] },
  )
  const description = $derived(
    lookup.status === 'ready' ? (lookup.data ?? null) : null,
  )

  const parameters = $derived(
    new Map((description?.parameters ?? []).map((p) => [p.name, p])),
  )
  const absent = $derived(
    (description?.parameters ?? []).filter(
      (p) => !(p.name in (args ?? {})) && !hide.includes(p.name),
    ),
  )
  // A task's required argument gets its row, marked, before it has a value:
  // behind the button nothing says the step is missing it (#2177). The row
  // writes nothing until the person edits it
  const missing = $derived(
    target === 'task' ? absent.filter((p) => p.required) : [],
  )
  const unused = $derived(absent.filter((p) => !missing.includes(p)))
  const shownKeys = $derived([
    ...Object.keys(args ?? {}).filter((key) => !hide.includes(key)),
    ...missing.map((p) => p.name),
  ])

  /** Writes on the person's edit only: a mount that wrote an empty object
   * would mark the document unsaved */
  function write(key: string, value: unknown) {
    if (args) args[key] = value
    else args = { [key]: value }
  }

  function update(key: string, raw: string) {
    const previous = args?.[key]
    write(key, commitArgument(parameters.get(key), raw, previous, key))
    if (!description) holdEarly(key, raw, previous)
  }

  // Edits typed before the signature arrived, committed again by the lookup
  // once it does (#1708). Each holds the arguments object, so it still lands
  // if the editor has closed
  type Early = {
    held: StepArguments
    raw: string
    written: unknown
    original: unknown
  }
  const early = new SvelteMap<string, Early>()

  function holdEarly(key: string, raw: string, previous: unknown) {
    const held = args!
    // a second edit of early text still answers to the value first replaced
    const prior = early.get(key)
    const original =
      prior && prior.written === previous ? prior.original : previous
    early.set(key, { held, raw, written: held[key], original })
  }

  /** A value changed since its edit is left alone */
  function recommit(found: PipelineDescription) {
    for (const [key, { held, raw, written, original }] of early) {
      const parameter = found.parameters.find((p) => p.name === key)
      if (parameter && held[key] === written) {
        held[key] = commitArgument(parameter, raw, original, key)
      }
    }
    early.clear()
  }

  /** A ReferenceField's commit: a media argument holds a location, anything
   * else showing there is a reference being replaced */
  function updateReference(key: string, raw: string, media: boolean) {
    const previous = args?.[key]
    if (media && !keepsNull(raw, previous)) {
      write(key, withMediaLocation(previous, raw))
    } else update(key, raw)
  }

  // Free-form additions belong wherever the schema is open-ended: the
  // callable takes **kwargs, or no schema resolved at all
  const openEnded = $derived(!description || description.accepts_kwargs)
  let customName = $state('')

  function addCustom() {
    const name = customName.trim()
    if (!name || name in (args ?? {})) return
    write(name, addedArgument(name, parameters.get(name)))
    customName = ''
  }

  function remove(key: string) {
    if (args) delete args[key]
  }
</script>

<div class="args">
  {#each shownKeys as key (key)}
    {const parameter = $derived(parameters.get(key))}
    {const widget = $derived(widgetFor(parameter, args?.[key]))}
    {const mediaKind = $derived(
      Array.isArray(args?.[key]) ? null : mediaKindFor(parameter, key),
    )}
    <div class="row">
      <FormLabel for={`${uid}-${key}`} title={parameter?.description ?? ''}>
        {key}{#if parameter?.required}<span class="req warn">*</span>{/if}
      </FormLabel>
      <div class="field">
        {#if mediaKind || isReference(args?.[key])}
          <ReferenceField
            id={`${uid}-${key}`}
            value={mediaLocation(args?.[key])}
            kind={mediaKind ?? undefined}
            earlier={earlier(mediaKind ?? undefined)}
            {suggestions}
            title={promptTooltip(args?.[key], promptLibrary.texts)}
            onchange={(location) => {
              updateReference(key, location, !!mediaKind)
            }}
          />
        {:else if widget === 'boolean'}
          <Select
            hideLabel
            labelText=""
            id={`${uid}-${key}`}
            selected={String(args?.[key])}
            onchange={(e) => update(key, e.currentTarget.value)}
          >
            <SelectItem value="true" text="true" />
            <SelectItem value="false" text="false" />
          </Select>
        {:else if widget === 'json'}
          <TextArea
            hideLabel
            labelText=""
            id={`${uid}-${key}`}
            spellcheck="false"
            rows={3}
            value={displayValue(args?.[key], true)}
            onchange={(e) => update(key, e.currentTarget.value)}
          />
        {:else if widget === 'textarea'}
          <!-- Prose fields collapse to one line until asked to be a
               document; the picker can swap in a stored prompt. -->
          <ExpandingText
            id={`${uid}-${key}`}
            value={displayValue(args?.[key])}
            alwaysExpandable
            title={promptTooltip(args?.[key], promptLibrary.texts)}
            onchange={(raw) => update(key, raw)}
            onpromptpick={(name) => {
              write(key, reference(PROMPT, name))
            }}
          />
        {:else}
          <Suggest
            id={`${uid}-${key}`}
            {suggestions}
            complete={(text) => referenceCompletions(text)}
            title={promptTooltip(args?.[key], promptLibrary.texts)}
            value={displayValue(args?.[key])}
            onchange={(value) => update(key, value)}
          />
        {/if}
        {#if parameter?.description}
          <FormHelperText>
            <ClampedText text={parameter.description} lines={3} />
          </FormHelperText>
        {/if}
      </div>
      {#if args && key in args}
        <Button
          kind="ghost"
          size="field"
          icon={TrashCan}
          iconDescription="remove this argument"
          onclick={() => remove(key)}
        />
      {/if}
    </div>
  {/each}

  {#if unused.length}
    <Button
      kind="ghost"
      size="small"
      aria-expanded={showAll}
      onclick={() => (showAll = !showAll)}
      title="every argument this callable accepts, discovered from its signature"
    >
      {showAll ? 'hide' : 'show'} available arguments ({unused.length})
    </Button>
    {#if showAll}
      <div class="available">
        {#each unused as parameter (parameter.name)}
          <div class="availrow">
            <Button
              kind="ghost"
              size="small"
              icon={Add}
              iconDescription={`add ${parameter.name}`}
              onclick={() => {
                write(parameter.name, addedArgument(parameter.name, parameter))
              }}
            />
            <span class="availname">
              {parameter.name}{parameter.required ? ' *' : ''}
            </span>
            {#if parameter.description}
              <div class="muted availdesc">
                <ClampedText text={parameter.description} lines={2} />
              </div>
            {/if}
          </div>
        {/each}
      </div>
    {/if}
  {/if}
  {#if openEnded && componentType}
    <div class="row add">
      <TextInput
        hideLabel
        labelText={description
          ? 'this command also accepts arguments beyond the named ones'
          : 'no argument schema available - arguments are free-form'}
        placeholder="add custom argument…"
        bind:value={customName}
        onkeydown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault()
            addCustom()
          }
        }}
        title={description
          ? 'this command also accepts arguments beyond the named ones'
          : 'no argument schema available - arguments are free-form'}
      />
      <Button
        kind="ghost"
        size="field"
        icon={Add}
        iconDescription="add this argument"
        onclick={addCustom}
        disabled={!customName.trim()}
      />
    </div>
  {/if}
</div>

<style>
  .args {
    display: grid;
    justify-items: start;
    gap: var(--cds-spacing-05);
  }
  .row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 0 var(--cds-spacing-03);
    width: 100%;
  }
  .row > :global(label) {
    grid-column: 1 / -1;
  }
  .row.add {
    max-width: 24rem;
  }
  .field {
    min-width: 0;
  }
  .available {
    border-left: 1px solid var(--cds-border-subtle);
    padding-left: var(--cds-spacing-03);
  }
  .availrow {
    display: grid;
    grid-template-columns: auto auto minmax(0, 1fr);
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  .availname {
    font-weight: 600;
  }
  .availdesc {
    font-size: var(--cds-label-01-font-size);
    overflow-wrap: anywhere;
  }
  @container (max-width: 400px) {
    .availdesc {
      grid-column: 2 / -1;
    }
  }
</style>
