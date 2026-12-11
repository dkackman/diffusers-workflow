import { expect, it } from 'vitest'
import { recipeRows, savedFrom } from './recipe'
import type { GalleryMetadata, JobDetail } from './types'

const meta = (fields: Partial<GalleryMetadata>): GalleryMetadata => ({
  name: 'portraits/r1/a.png',
  source: 'output',
  metadata: null,
  job: null,
  run_id: 'r1',
  version: null,
  media: null,
  findings: [],
  linked_jobs: [],
  ...fields,
})

const job = (fields: Partial<JobDetail>): JobDetail =>
  ({
    id: 'j9',
    status: 'succeeded',
    arguments: {},
    workflow: 'clip-id',
    workflow_name: 'video/clip',
    ...fields,
  }) as JobDetail

it("an image's rows come from its embedded recipe, in order", () => {
  const rows = recipeRows(
    meta({
      metadata: {
        workflow: { id: 'portrait' },
        step_name: 'draw',
        model_name: 'org/model',
        seed: 42,
        arguments: {
          prompt: 'a cat',
          negative_prompt: 'blur',
          seed: 42,
          steps: 20,
        },
      },
      job: { id: 'j1', status: 'succeeded' },
      media: { kind: 'image', width: 1024, height: 768 },
    }),
    null,
    'studio',
  )
  expect(rows.map((r) => [r.label, r.value])).toEqual([
    ['Workflow', 'portraits'],
    ['Job', 'j1'],
    ['Step', 'draw'],
    ['Model', 'org/model'],
    ['Seed', '42'],
    ['Prompt', 'a cat'],
    ['Negative prompt', 'blur'],
    ['Size', '1024 × 768'],
    ['steps', '20'],
  ])
  expect(rows.filter((r) => r.copy).map((r) => r.key)).toEqual([
    'seed',
    'prompt',
    'negative',
  ])
})

it("a clip's rows come from its job's arguments", () => {
  const rows = recipeRows(
    meta({
      job: { id: 'j9', status: 'succeeded' },
      media: { kind: 'video', duration_seconds: 75 },
    }),
    job({ arguments: { prompt: 'waves', seed: 7, frames: 121 } }),
    'studio',
  )
  expect(rows.map((r) => [r.key, r.label, r.value])).toEqual([
    ['workflow', 'Workflow', 'clip'],
    ['job', 'Job', 'j9'],
    ['seed', 'Seed', '7'],
    ['prompt', 'Prompt', 'waves'],
    ['length', 'Length', '1m 15s'],
    ['argument', 'frames', '121'],
  ])
})

it("a tagged clip's embedded rows win over its job's arguments", () => {
  const rows = recipeRows(
    meta({
      name: 'portraits/r1/a.mp4',
      metadata: {
        workflow: { id: 'clip' },
        seed: 99,
        arguments: { prompt: 'embedded waves', seed: 99 },
      },
      job: { id: 'j9', status: 'succeeded' },
      media: { kind: 'video', duration_seconds: 5 },
    }),
    job({ arguments: { prompt: 'job waves', seed: 7 } }),
    'studio',
  )
  const values = rows.map((r) => r.value)
  expect(values).toContain('embedded waves')
  expect(values).toContain('99')
  expect(values).not.toContain('job waves')
  expect(values).not.toContain('7')
})

it('the Workflow row is the job file name, else the run, never the embedded id', () => {
  const rows = recipeRows(
    meta({
      metadata: { workflow: { id: 'portrait-json-id' } },
      job: { id: 'j9', status: 'succeeded' },
    }),
    job({ workflow_name: 'people/portrait' }),
    'studio',
  )
  expect(rows.find((r) => r.key === 'workflow')?.value).toBe('portrait')
  const forgotten = recipeRows(
    meta({
      metadata: { workflow: { id: 'portrait-json-id' } },
      job: { id: 'j9', status: 'forgotten' },
    }),
    null,
    'studio',
  )
  expect(forgotten.find((r) => r.key === 'workflow')?.value).toBe('portraits')
  // a run below a subfolder-free identity of several segments: its last
  const nested = recipeRows(
    meta({
      name: 'ltx2/Gyre/r1/final/a.png',
      metadata: { workflow: { id: 'portrait-json-id' } },
    }),
    null,
    'studio',
  )
  expect(nested.find((r) => r.key === 'workflow')?.value).toBe('Gyre')
  // an asset sits in no run: no Workflow row rather than the embedded id
  const asset = recipeRows(
    meta({
      name: 'cast/priya.png',
      source: 'asset',
      run_id: '',
      metadata: { workflow: { id: 'portrait-json-id' } },
    }),
    null,
    'studio',
  )
  expect(asset.find((r) => r.key === 'workflow')).toBeUndefined()
})

it('a job that left history is not linked', () => {
  const forgotten = recipeRows(
    meta({ job: { id: 'j1', status: 'forgotten' } }),
    null,
    'studio',
  )
  const job = forgotten.find((r) => r.key === 'job')
  expect(job?.value).toBe('j1')
  expect(job?.href).toBeUndefined()
  // history said succeeded, but the job's own read found nothing
  const gone = recipeRows(
    meta({ job: { id: 'j1', status: 'succeeded' } }),
    null,
    'studio',
    { jobGone: true },
  )
  expect(gone.find((r) => r.key === 'job')?.href).toBeUndefined()
})

it('every argument is listed once', () => {
  const rows = recipeRows(
    meta({
      metadata: {
        arguments: {
          prompt: 'a cat',
          seed: 3,
          guidance: { scale: 4 },
          width: 512,
        },
      },
    }),
    null,
    'studio',
  )
  const args = rows.filter((r) => r.key === 'argument')
  expect(args.map((r) => [r.label, r.value])).toEqual([
    ['guidance', '{"scale":4}'],
    ['width', '512'],
  ])
  expect(rows.filter((r) => r.value === 'a cat')).toHaveLength(1)
  expect(rows.filter((r) => r.value === '3')).toHaveLength(1)
})

it('the job links its own workspace', () => {
  const rows = recipeRows(
    meta({ job: { id: 'j1', status: 'succeeded' } }),
    null,
    'elsewhere',
  )
  expect(rows.find((r) => r.key === 'job')?.href).toBe('#/ws/elsewhere/jobs/j1')
})

it('an asset saved from a job says so', () => {
  expect(
    savedFrom(
      meta({
        source: 'asset',
        job: {
          id: 'j1',
          status: 'succeeded',
          workflow_name: 'people/portrait',
        },
        version: 3,
      }),
    ),
  ).toBe('Saved from portrait v3')
  expect(
    savedFrom(
      meta({ source: 'asset', job: { id: 'j2', status: 'forgotten' } }),
    ),
  ).toBe('Saved from j2')
  expect(savedFrom(meta({ source: 'asset' }))).toBe('')
})
