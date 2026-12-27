<script lang="ts">
  import { Tile } from 'carbon-components-svelte'
  import type { WorkflowDefinition } from '../types'
  import { dataFlowGraph, type FlowNode } from '../flow'
  import { formatDuration } from '../format'
  import FlowLegend from './FlowLegend.svelte'
  import FlowSegments from './FlowSegments.svelte'
  import {
    BOX_H,
    BOX_W,
    CHIP_CHARS,
    CHIP_CHARS_TIMED,
    CHIP_H,
    CHIP_STEP,
    CHIP_TOP,
    DETAIL_CHARS,
    NAME_CHARS,
    NAME_CHARS_WITH_TAG,
    fit,
    heightOf,
    layoutGraph,
  } from './flowLayout'

  let {
    workflow,
    onselect = undefined,
    selectable = undefined,
    selectHint = 'click a step to open it in the form',
    activeStep = undefined,
    failedStep = undefined,
    doneSteps = [],
    activeMember = undefined,
    failedMember = undefined,
    doneMembers = [],
    nodeTimes = {},
    memberTimes = {},
    activeSegments = {},
  }: {
    workflow: WorkflowDefinition
    onselect?: (stepName: string) => void
    /** Which steps onselect has somewhere to take the reader - every step
     * when not given. A step it rules out is drawn as no control at all. */
    selectable?: (stepName: string) => boolean
    /** What a click on a step does, for the legend. */
    selectHint?: string
    /** The step a run is executing right now, when the graph is showing a
     * live job rather than a workflow being edited. */
    activeStep?: string
    /** The step a failed run stopped in. */
    failedStep?: string
    /** Steps that run has already finished. */
    doneSteps?: string[]
    /** The for_each member (`group@entry`) the run is on right now - a
     * finer grain than activeStep, which names the group. */
    activeMember?: string
    /** The for_each member a failed run stopped in. */
    failedMember?: string
    /** The for_each members that run has already finished, engine names. */
    doneMembers?: string[]
    /** Seconds each finished node took, from the run's own event clocks. */
    nodeTimes?: Record<string, number>
    /** Seconds each finished for_each member took, engine names. */
    memberTimes?: Record<string, number>
    /** The segment, 1-based, each chained step is on or last ran - its
     * generating phases (runstate.ts chainSegments). */
    activeSegments?: Record<string, number>
  } = $props()

  const showsRun = $derived(
    activeStep !== undefined ||
      failedStep !== undefined ||
      doneSteps.length > 0,
  )
  // On a run, a step that is none of running, failed or finished has not
  // run yet - drawn faded, so what the run got through reads at a glance
  const stateOf = $derived((name: string) =>
    name === activeStep
      ? 'active'
      : name === failedStep
        ? 'failed'
        : doneSteps.includes(name)
          ? 'done'
          : showsRun
            ? 'pending'
            : '',
  )
  const memberStateOf = $derived((full: string) =>
    full === activeMember
      ? 'active'
      : full === failedMember
        ? 'failed'
        : doneMembers.includes(full)
          ? 'done'
          : '',
  )

  const graph = $derived(dataFlowGraph(workflow))
  const hasForEach = $derived(graph.nodes.some((node) => node.forEach))
  const hasChain = $derived(
    graph.nodes.some((node) => node.chain && !node.forEach),
  )
  const hasPending = $derived(
    graph.nodes.some((node) => stateOf(node.name) === 'pending'),
  )
  // One plain step has no flow to draw: it is shown as a line, not a canvas.
  // A chained step is not plain - its segments are the flow
  const lone = $derived(
    graph.nodes.length === 1 && !graph.nodes[0].forEach && !graph.nodes[0].chain
      ? graph.nodes[0]
      : undefined,
  )

  const canSelect = (name: string) => !!onselect && (selectable?.(name) ?? true)

  /** The parts of a node's labels that did not fit, in full, for its tooltip. */
  function overflowTitle(node: FlowNode): string {
    const nameShown = fit(
      node.name,
      node.isEntryPoint ? NAME_CHARS_WITH_TAG : NAME_CHARS,
      'head',
    )
    return [
      nameShown === node.name ? null : node.name,
      fit(node.detail, DETAIL_CHARS, 'tail') === node.detail
        ? null
        : node.detail,
    ]
      .filter(Boolean)
      .join('\n')
  }

  // The geometry - box positions, lanes, edge paths - is flowLayout.ts;
  // the template draws what it returns
  const layout = $derived(layoutGraph(graph))

  function kindLabel(kind: string): string {
    if (kind === 'pipeline') return 'pipeline'
    if (kind === 'task') return 'task'
    if (kind === 'workflow') return 'sub-workflow'
    return 'step'
  }

  function select(name: string) {
    onselect?.(name)
  }
  function onKeydown(event: KeyboardEvent, name: string) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      select(name)
    }
  }

  // Without a consumer for the click - the job page just shows the shape of
  // the run - a node is not a control: no focus stop, no pointer, nothing
  // announced as a button.
  const nodeAttributes = (name: string) =>
    canSelect(name)
      ? {
          role: 'button',
          tabindex: 0,
          onclick: () => select(name),
          onkeydown: (event: KeyboardEvent) => onKeydown(event, name),
        }
      : {}
</script>

{#if (graph.nodes ?? []).length === 0}
  <p class="muted">No steps yet.</p>
{:else if lone}
  {const state = $derived(stateOf(lone.name))}
  <Tile role="region" aria-label="workflow data-flow">
    <div
      class={[`loneline ${state ?? ''}`, { clickable: canSelect(lone.name) }]}
      aria-label={`step ${lone.name}, ${kindLabel(lone.kind)}${state ? ', ' + state : ''}`}
      {...nodeAttributes(lone.name)}
    >
      <span class="dot"></span>
      <strong>{lone.name}</strong>
      <span class="lonekind">{kindLabel(lone.kind)}</span>
      {#if lone.detail}<code class="muted">{lone.detail}</code>{/if}
      <span class="flex"></span>
      {#if state === 'done' && nodeTimes[lone.name] !== undefined}
        <code class="muted">{formatDuration(nodeTimes[lone.name])}</code>
      {:else if state === 'active' || state === 'failed'}
        <span class="muted">{state === 'active' ? 'running' : 'failed'}</span>
      {/if}
    </div>
  </Tile>
{:else}
  <Tile role="region" aria-label="workflow data-flow">
    <div class="flowwrap">
      <FlowLegend
        edges={graph.edges.length > 0}
        fanIn={graph.fanIn.size > 0}
        forEach={hasForEach}
        chain={hasChain}
        done={doneSteps.length > 0}
        active={activeStep !== undefined}
        failed={failedStep !== undefined}
        pending={hasPending}
        hint={onselect ? selectHint : undefined}
      />
      <div class="scrollarea">
        <svg
          width={layout.width}
          height={layout.height}
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          role="img"
          aria-label="workflow data-flow diagram"
        >
          <defs>
            <marker
              id="flow-arrow"
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M 0 0 L 10 5 L 0 10 z" class="arrowhead" />
            </marker>
            <clipPath id="flow-nodebox">
              <rect width={BOX_W} height={BOX_H} rx="8" />
            </clipPath>
            {#each layout.tallHeights as h (h)}
              <clipPath id={`flow-nodebox-${h}`}>
                <rect width={BOX_W} height={h} rx="8" />
              </clipPath>
            {/each}
          </defs>

          {#each layout.edgeLines ?? [] as edge, i (i)}
            {#if edge}
              <path d={edge.path} class="edge" marker-end="url(#flow-arrow)" />
            {/if}
          {/each}
          <!-- Labels after every line, so a label's halo masks a line that
             crosses it rather than the line striking the label through -->
          {#each layout.edgeLines ?? [] as edge, i (i)}
            {#if edge}
              <text x={edge.labelX} y={edge.labelY} class="edgelabel">
                {#if edge.label !== edge.title}<title>
                    {edge.title}
                  </title>{/if}{edge.label}
              </text>
            {/if}
          {/each}

          {#each graph.nodes as node (node.name)}
            {const pos = $derived(layout.positions[node.name])}
            {#if pos}
              {const fanIn = $derived(graph.fanIn.get(node.name))}
              {const boxH = $derived(heightOf(node))}
              <g
                class={[
                  'node',
                  {
                    entry: node.isEntryPoint,
                    fanin: !!fanIn,
                    clickable: canSelect(node.name),
                    active: node.name === activeStep,
                    failed: stateOf(node.name) === 'failed',
                    pending: stateOf(node.name) === 'pending',
                    done: stateOf(node.name) === 'done',
                  },
                ]}
                transform={`translate(${pos.x}, ${pos.y})`}
                clip-path={boxH > BOX_H
                  ? `url(#flow-nodebox-${boxH})`
                  : 'url(#flow-nodebox)'}
                aria-label={`step ${node.name}, ${kindLabel(node.kind)}${stateOf(node.name) ? ', ' + stateOf(node.name) : ''}${node.isEntryPoint ? ', entry point' : ''}${fanIn ? ', fan-in: ' + fanIn.label : ''}${node.forEach ? (node.members?.length ? `, for_each with ${node.members.length} entries` : ', for_each') : ''}${node.chain && !node.forEach ? (node.chain.segments ? `, chain of ${node.chain.segments} segments` : ', chain') : ''}`}
                {...nodeAttributes(node.name)}
              >
                {#if overflowTitle(node)}
                  <title>{overflowTitle(node)}</title>
                {/if}
                <rect width={BOX_W} height={boxH} rx="8" class="box" />
                <text x="10" y="20" class="stepname">
                  {fit(
                    node.name,
                    node.isEntryPoint ? NAME_CHARS_WITH_TAG : NAME_CHARS,
                    'head',
                  )}
                </text>
                <text x="10" y="37" class="stepkind">
                  {kindLabel(node.kind)}
                </text>
                {#if stateOf(node.name) === 'done' && nodeTimes[node.name] !== undefined}
                  <text x={BOX_W - 8} y="37" class="steptime" text-anchor="end">
                    {formatDuration(nodeTimes[node.name])}
                  </text>
                {/if}
                {#if node.detail}
                  <text x="10" y="52" class="stepdetail">
                    {fit(node.detail, DETAIL_CHARS, 'tail')}
                  </text>
                {/if}
                {#if node.isEntryPoint}
                  <text x={BOX_W - 8} y="14" class="entrytag" text-anchor="end">
                    entry
                  </text>
                {/if}
                {#if node.members?.length}
                  <!-- The run's entries, in the order the engine expands them:
                     each chip named as the workflow wrote it, the engine's
                     own name for it on hover -->
                  {#each node.members as key, i (i)}
                    {const full = $derived(`${node.name}@${key}`)}
                    {const state = $derived(memberStateOf(full))}
                    {const took = $derived(
                      state === 'done' ? memberTimes[full] : undefined,
                    )}
                    <g
                      class={[
                        'member',
                        {
                          done: state === 'done',
                          active: state === 'active',
                          failed: state === 'failed',
                        },
                      ]}
                      aria-label={`member ${full}${state ? ', ' + state : ''}`}
                    >
                      <title>{full}</title>
                      <rect
                        x="10"
                        y={CHIP_TOP + i * CHIP_STEP}
                        width={BOX_W - 20}
                        height={CHIP_H}
                        rx="4"
                        class="chip"
                      />
                      <text
                        x="15"
                        y={CHIP_TOP + i * CHIP_STEP + 11}
                        class="chiplabel"
                      >
                        {fit(
                          key,
                          took === undefined ? CHIP_CHARS : CHIP_CHARS_TIMED,
                          'head',
                        )}
                      </text>
                      {#if took !== undefined}
                        <text
                          x={BOX_W - 15}
                          y={CHIP_TOP + i * CHIP_STEP + 11}
                          class="steptime"
                          text-anchor="end"
                        >
                          {formatDuration(took)}
                        </text>
                      {/if}
                    </g>
                  {/each}
                {:else if node.forEach}
                  <text x="11" y={CHIP_TOP + 12} class="membersunknown">
                    for_each
                  </text>
                {:else if node.chain}
                  <FlowSegments
                    {node}
                    stepState={stateOf(node.name)}
                    activeSegment={activeSegments[node.name]}
                  />
                {/if}
              </g>
              {#if fanIn}
                <text
                  x={pos.x + BOX_W / 2}
                  y={pos.y + boxH + 14}
                  class="fanlabel"
                  text-anchor="middle"
                >
                  × {fanIn.label}
                </text>
              {/if}
            {/if}
          {/each}
        </svg>
      </div>
    </div>
  </Tile>
{/if}

<style>
  .flowwrap {
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-03);
  }
  /* A lone step: one line in place of the canvas, its run state on the
     dot as the diagram puts it on the border */
  .loneline {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--cds-spacing-02) var(--cds-spacing-04);
    padding: var(--cds-spacing-03) var(--cds-spacing-04);
    border: 1px solid var(--cds-border-subtle);
    background: var(--cds-layer-accent);
  }
  .loneline.clickable {
    cursor: pointer;
  }
  .loneline.clickable:hover,
  .loneline.clickable:focus-visible {
    border-color: var(--cds-interactive);
  }
  .loneline code {
    font-family: var(--cds-code-01-font-family);
    font-size: 0.78rem;
  }
  .lonekind {
    font-size: 0.8rem;
    color: var(--cds-interactive);
  }
  .dot {
    align-self: center;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    border: 1.5px solid var(--cds-border-subtle);
  }
  .loneline.done .dot {
    background: var(--cds-support-success);
    border-color: var(--cds-support-success);
  }
  .loneline.failed .dot {
    background: var(--cds-text-error);
    border-color: var(--cds-text-error);
  }
  .loneline.active .dot {
    background: var(--cds-support-info);
    border-color: var(--cds-support-info);
    animation: dw-pulse 1.6s ease-in-out infinite;
  }
  /* What is running breathes, wherever machine state is drawn */
  @media (prefers-reduced-motion: reduce) {
    .loneline.active .dot {
      animation: none;
    }
  }

  /* As wide as the graph, no wider: a two-step workflow is not a
     panel-wide grey field with its boxes in one corner */
  .scrollarea {
    align-self: flex-start;
    max-width: 100%;
    overflow: auto;
    border: 1px solid var(--cds-border-subtle);
    background: var(--cds-layer-accent);
  }
  svg {
    display: block;
  }
  .edge {
    fill: none;
    stroke: var(--cds-text-secondary);
    stroke-width: 1.5;
    opacity: 0.75;
  }
  .arrowhead {
    fill: var(--cds-text-secondary);
  }
  .edgelabel {
    font-size: 10px;
    fill: var(--cds-text-secondary);
    text-anchor: middle;
    font-family: var(--cds-code-01-font-family);
    paint-order: stroke;
    stroke: var(--cds-layer-accent);
    stroke-width: 3px;
    stroke-linejoin: round;
  }
  .node.clickable {
    cursor: pointer;
  }
  .box {
    fill: var(--cds-layer);
    stroke: var(--cds-border-subtle);
    stroke-width: 1.5;
  }
  .node.clickable:hover .box,
  .node.clickable:focus-visible .box {
    stroke: var(--cds-interactive);
  }
  .node.entry .box {
    stroke-dasharray: 4 3;
  }
  /* Fan-in is marked by its × label alone: the border belongs to run
     state, so a coloured fan-in border would read as a run state */
  .node.pending {
    opacity: 0.45;
  }
  .node.done .box {
    stroke: var(--cds-support-success);
    stroke-width: 2;
  }
  .node.failed .box {
    stroke: var(--cds-text-error);
    stroke-width: 2.5;
  }
  /* The step running right now - machine state, so the signal colour */
  .node.active .box {
    stroke: var(--cds-support-info);
    stroke-width: 2.5;
    animation: dw-pulse 1.6s ease-in-out infinite;
  }
  @media (prefers-reduced-motion: reduce) {
    .node.active .box {
      animation: none;
    }
  }
  .stepname {
    font-size: 12px;
    font-weight: 700;
    fill: var(--cds-text-primary);
  }
  .stepkind {
    font-size: 10px;
    fill: var(--cds-interactive);
    text-transform: none;
  }
  .stepdetail {
    font-size: 10px;
    fill: var(--cds-text-secondary);
    font-family: var(--cds-code-01-font-family);
  }
  /* a finished step's run time, read off the event clocks */
  .steptime {
    font-size: 10px;
    fill: var(--cds-text-secondary);
    font-family: var(--cds-code-01-font-family);
  }
  /* muted, not green: green is "finished" here, and the dashed border
     already says entry */
  .entrytag {
    font-size: 9px;
    fill: var(--cds-text-secondary);
    text-transform: none;
  }
  .fanlabel {
    font-size: 10px;
    fill: var(--cds-text-primary);
    font-weight: 700;
  }
  /* The entries a for_each step runs, inset beneath its header. Machine
     state on their edges, as on the nodes: done green, running the
     safelight amber. A chained step's segment chips are FlowSegments. */
  .member .chip {
    fill: var(--cds-layer-accent);
    stroke: var(--cds-border-subtle);
    stroke-width: 1;
  }
  .member.done .chip {
    stroke: var(--cds-support-success);
    stroke-width: 1.5;
  }
  .member.failed .chip {
    stroke: var(--cds-text-error);
    stroke-width: 1.5;
  }
  .member.active .chip {
    stroke: var(--cds-support-info);
    stroke-width: 1.5;
    animation: dw-pulse 1.6s ease-in-out infinite;
  }
  @media (prefers-reduced-motion: reduce) {
    .member.active .chip {
      animation: none;
    }
  }
  .chiplabel {
    font-size: 9px;
    fill: var(--cds-text-primary);
    font-family: var(--cds-code-01-font-family);
  }
  .membersunknown {
    font-size: 9px;
    fill: var(--cds-text-secondary);
    font-family: var(--cds-code-01-font-family);
  }
</style>
