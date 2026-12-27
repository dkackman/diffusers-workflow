<script lang="ts" module>
  export type SchemaValue = Record<string, any>

  export function resolveRef(root: SchemaValue, ref: string): SchemaValue {
    let node: any = root
    for (const part of ref.replace(/^#\//, '').split('/')) node = node?.[part]
    return node ?? {}
  }

  export function refName(ref: string): string {
    return ref.split('/').pop() ?? ref
  }

  export function typeLabel(node: SchemaValue, root: SchemaValue): string {
    if (node.__constraint) return ''
    if (node.$ref) return refName(node.$ref)
    if (node.enum) return 'enum'
    if (node.oneOf) return `one of ${node.oneOf.length}`
    if (node.type === 'array') {
      const items = node.items
      return items ? `array of ${typeLabel(items, root)}` : 'array'
    }
    if (Array.isArray(node.type)) return node.type.join(' | ')
    return node.type ?? (node.properties ? 'object' : 'any')
  }
</script>

<script lang="ts">
  import { Tag } from 'carbon-components-svelte'
  import ChevronDown from 'carbon-icons-svelte/lib/ChevronDown.svelte'
  import ChevronRight from 'carbon-icons-svelte/lib/ChevronRight.svelte'
  import Self from './SchemaNode.svelte'
  import ClampedText from '../ui/ClampedText.svelte'

  let {
    name,
    node,
    root,
    required = false,
    open = false,
    seenRefs = [],
  }: {
    name: string
    node: SchemaValue
    root: SchemaValue
    required?: boolean
    open?: boolean
    seenRefs?: string[]
  } = $props()

  // The prop only seeds the initial state - expansion is then local
  // svelte-ignore state_referenced_locally
  let expanded = $state(open)

  const circular = $derived(!!node.$ref && seenRefs.includes(node.$ref))
  const effective = $derived(
    node.$ref && !circular ? resolveRef(root, node.$ref) : node,
  )
  const childRefs = $derived(node.$ref ? [...seenRefs, node.$ref] : seenRefs)

  type Child = { name: string; node: SchemaValue; required: boolean }
  const children = $derived.by(() => {
    const out: Child[] = []
    const requiredNames: string[] = effective.required ?? []
    for (const [key, child] of Object.entries(effective.properties ?? {})) {
      out.push({
        name: key,
        node: child as SchemaValue,
        required: requiredNames.includes(key),
      })
    }
    if (effective.type === 'array' && effective.items)
      out.push({ name: '(items)', node: effective.items, required: false })
    effective.oneOf?.forEach((option: SchemaValue, index: number) => {
      // A bare required-list option is a shape constraint, not a subtype -
      // say what it requires instead of an opaque "option N"
      const keys = Object.keys(option)
      const constraint = keys.length === 1 && keys[0] === 'required'
      out.push({
        name: constraint
          ? `requires ${option.required.join(' + ')}`
          : `option ${index + 1}`,
        node: constraint ? { __constraint: true } : option,
        required: false,
      })
    })
    if (typeof effective.additionalProperties === 'object')
      out.push({
        name: '(additional properties)',
        node: effective.additionalProperties,
        required: false,
      })
    return out
  })

  const expandable = $derived(!circular && children.length > 0)
  const description = $derived(node.description ?? effective.description)

  // Constraints worth surfacing as chips, mirroring what the schema uses
  const facts = $derived.by(() => {
    const out: string[] = []
    if (node.default !== undefined)
      out.push(`default: ${JSON.stringify(node.default)}`)
    if (effective.minimum !== undefined) out.push(`min: ${effective.minimum}`)
    if (effective.maximum !== undefined) out.push(`max: ${effective.maximum}`)
    if (effective.minItems !== undefined)
      out.push(`at least ${effective.minItems}`)
    if (effective.format) out.push(effective.format)
    if (effective.additionalProperties === false) out.push('no extra keys')
    if (effective.additionalProperties === true) out.push('free-form')
    return out
  })

  function jumpToDef(event: Event, ref: string) {
    event.stopPropagation()
    document
      .getElementById('def-' + refName(ref))
      ?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  // The link sits inside the row's own <button>, so it can't be a nested
  // <button> or <a> (invalid/unreachable inside another interactive
  // control) - it gets its own tab stop and real Enter/Space activation
  // instead, mirroring what those elements do natively.
  function jumpToDefOnKeydown(event: KeyboardEvent, ref: string) {
    if (event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    jumpToDef(event, ref)
  }
</script>

<div class="node">
  <button
    class={['row', { expandable }]}
    onclick={() => (expanded = expandable && !expanded)}
    disabled={!expandable}
  >
    <span class="caret">
      {#if expandable}
        {#if expanded}<ChevronDown />{:else}<ChevronRight />{/if}
      {/if}
    </span>
    <span class="name">{name}</span>
    {#if required}<span class="warn">*</span>{/if}
    {#if node.$ref}
      <span
        class="type reflink"
        role="link"
        tabindex={0}
        title="jump to definition"
        onclick={(e) => jumpToDef(e, node.$ref)}
        onkeydown={(e) => jumpToDefOnKeydown(e, node.$ref)}
      >
        {typeLabel(node, root)}
      </span>
    {:else}
      <span class="type">{typeLabel(node, root)}</span>
    {/if}
    {#if circular}<span class="muted circ">recursive</span>{/if}
    {#each facts as fact (fact)}<Tag size="sm" type="outline">
        {fact}
      </Tag>{/each}
  </button>
  {#if description}
    <div class="desc muted"><ClampedText text={description} lines={3} /></div>
  {/if}
  {#if node.enum ?? effective.enum}
    <div class="enums">
      {#each node.enum ?? effective.enum as value (value)}
        <Tag size="sm">{JSON.stringify(value)}</Tag>
      {/each}
    </div>
  {/if}
  {#if expanded}
    <div class="children">
      {#each children as child (child.name)}
        <Self
          name={child.name}
          node={child.node}
          {root}
          required={child.required}
          seenRefs={childRefs}
        />
      {/each}
    </div>
  {/if}
</div>

<style>
  .node {
    font-size: var(--cds-body-compact-01-font-size);
  }
  .row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: var(--cds-spacing-03);
    width: 100%;
    text-align: left;
    background: none;
    border: 0;
    padding: var(--cds-spacing-01) 0;
    color: var(--cds-text-primary);
    cursor: default;
    font-size: inherit;
  }
  .row.expandable {
    cursor: pointer;
  }
  .row:disabled {
    opacity: 1;
  }
  .caret {
    width: 13px;
    display: inline-flex;
    align-self: center;
    color: var(--cds-text-secondary);
    flex-shrink: 0;
  }
  .name {
    font-family: var(--cds-code-01-font-family);
    font-weight: 600;
  }
  .type {
    color: var(--cds-interactive);
    font-size: var(--cds-label-01-font-size);
  }
  .reflink {
    text-decoration: underline dotted;
    cursor: pointer;
  }
  .circ {
    font-size: var(--cds-label-01-font-size);
    font-style: italic;
  }
  .desc {
    font-size: var(--cds-label-01-font-size);
    margin: 0 0 var(--cds-spacing-01) var(--cds-spacing-05);
    max-width: 75ch;
  }
  .enums {
    display: flex;
    flex-wrap: wrap;
    gap: var(--cds-spacing-02);
    margin: var(--cds-spacing-01) 0 var(--cds-spacing-02) var(--cds-spacing-05);
  }
  .children {
    margin-left: var(--cds-spacing-03);
    padding-left: 0.75rem;
    border-left: 1px solid var(--cds-border-subtle);
  }
  /* The indent compounds per nesting level; a deep schema would walk itself
     off a narrow screen */
  @media (max-width: 640px) {
    .children {
      margin-left: 0;
      padding-left: 0.5rem;
    }
  }
</style>
