import { expect, test } from './test'

test('workflow browser lists, describes and filters', async ({ page }) => {
  await page.goto('/#/ws/default/workflows')
  await expect(page.getByRole('heading', { name: 'Workflows' })).toBeVisible()
  // cards carry descriptions from the sweep
  await expect(
    page.getByText('Text-to-image with Z-Image Turbo').first(),
  ).toBeVisible()
  // the filter searches descriptions, not just names: 'fill dev' appears in
  // outpaint's description and in no workflow's name
  await page.getByPlaceholder('search workflows…').fill('fill dev')
  await expect(page.getByRole('link', { name: /^outpaint / })).toBeVisible()
  await expect(page.getByRole('link', { name: /^z-image / })).toHaveCount(0)
})

test('workflow page leads with the run form and reveals JSON on request', async ({
  page,
}) => {
  await page.goto('/#/workflows/models/z-image')
  await expect(
    page.getByRole('heading', { name: 'models/z-image' }),
  ).toBeVisible()
  // the variables form renders with defaults as placeholders
  await expect(page.getByLabel('num_inference_steps')).toBeVisible()
  await expect(page.getByRole('button', { name: /Run/ })).toBeEnabled()
  // the definition is collapsed by default - this page is for setting
  // variables and running, not for reading the file
  await expect(page.locator('.monaco-editor')).toHaveCount(0)
  await page.getByRole('button', { name: 'show JSON' }).click()
  await expect(page.locator('.monaco-editor').first()).toBeVisible({
    timeout: 20_000,
  })
})

test('editor opens a workflow with introspected arguments', async ({
  page,
}) => {
  test.setTimeout(120_000) // first describe imports the pipeline class server-side
  await page.goto('/#/edit/models/flux-dev')
  await page.getByRole('button', { name: 'full' }).click()
  await expect(page.locator('#ct-0')).toHaveValue('FluxPipeline')
  // the arguments editor discovered real __call__ parameters - the
  // discovery disclosure renders once the description arrives
  const discover = page
    .getByRole('button', { name: /show available arguments/ })
    .first()
  await expect(discover).toBeVisible({ timeout: 90_000 })
  await discover.click()
  await expect(page.locator('.availdesc').first()).toBeVisible()
  // reference values render as references (accent+mono styling) - the
  // variables grid's prompt: default and a step argument's variable: alike
  await expect(page.locator('input#wfvar-prompt')).toHaveValue(
    'prompt:flux/biomechanical_daffodil',
  )
  await expect(page.locator('.args input').first()).toHaveValue(
    'variable:prompt',
  )
})

test('split view shows editable JSON beside the form', async ({ page }) => {
  await page.goto('/#/edit/models/z-image')
  await page.getByRole('button', { name: /split/ }).click()
  await expect(page.locator('.jsoncol')).toBeVisible()
  // the live definition renders in a real editor
  await expect(page.locator('.jsoncol .monaco-editor')).toBeVisible({
    timeout: 20_000,
  })
  // the pane is editable: replace the JSON and the form follows on blur
  await page.locator('.jsoncol .view-lines').click()
  await page.keyboard.press('ControlOrMeta+a')
  await page.keyboard.press('Backspace')
  await page.keyboard.insertText(
    '{"id": "typed_in_json", "variables": {}, "steps": []}',
  )
  await expect(page.locator('.jsoncol .view-lines')).toContainText(
    'typed_in_json',
  )
  await page.locator('h2', { hasText: 'Variables' }).click()
  await expect(page.locator('input.wfid')).toHaveValue('typed_in_json')
  // views are mutually exclusive - form closes the pane
  await page.getByRole('button', { name: /form/ }).click()
  await expect(page.locator('.jsoncol')).toHaveCount(0)
})

test('the activity page has one h1, with the queue as a section under it', async ({
  page,
}) => {
  await page.goto('/#/server/activity')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Activity')
  await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1)
  await expect(
    page.getByRole('heading', { level: 2, name: 'All jobs' }),
  ).toBeVisible()
  await expect(page).toHaveTitle('Activity · diffusers-workflow')
})

test('schema page renders a browsable tree from the live schema', async ({
  page,
}) => {
  await page.goto('/#/schema')
  await expect(
    page.getByRole('heading', { name: 'Schema', exact: true }),
  ).toBeVisible()
  await expect(page).toHaveTitle('Schema · diffusers-workflow')
  // the document root is open and shows the top-level properties
  await expect(page.getByText('steps', { exact: true })).toBeVisible()
  // expanding a definition reveals its properties
  await page.locator('#def-step').getByRole('button').first().click()
  await expect(
    page.locator('#def-step').getByText('pipeline', { exact: true }).first(),
  ).toBeVisible()
  // the definitions filter narrows the list
  await page.getByPlaceholder('filter…').fill('lora')
  await expect(page.locator('#def-lora')).toBeVisible()
  await expect(page.locator('#def-step')).toHaveCount(0)
})

test('a $ref jump-to-definition link activates from the keyboard', async ({
  page,
}) => {
  await page.goto('/#/schema')
  // expand the step definition so a $ref link (e.g. "pipeline") is on screen
  await page.locator('#def-step').getByRole('button').first().click()
  const refLink = page
    .locator('#def-step')
    .getByRole('link', { name: 'pipeline', exact: true })
  await expect(refLink).toBeVisible()
  await refLink.focus()
  await expect(refLink).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.locator('#def-pipeline')).toBeInViewport()
})

test('editor validates, saves into a new folder, and deletes', async ({
  page,
}) => {
  test.setTimeout(60_000)
  await page.goto('/#/edit/models/z-image')
  await page.getByRole('button', { name: 'Validate' }).click()
  await expect(page.getByText('Ready to run.')).toBeVisible({ timeout: 30_000 })

  // save into a folder that does not exist yet - the "new folder…" flow
  // exercises the {name:path} route and the server's directory creation
  await page.getByRole('button', { name: /\.json$/ }).click()
  await page.locator('select.folderpick').selectOption('__new__')
  await page.getByPlaceholder('folder name').fill('e2e-scratch')
  await page.getByPlaceholder('MyWorkflow').fill('E2EScratch')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect(page.getByText('Saved to e2e-scratch/E2EScratch')).toBeVisible({
    timeout: 30_000,
  })
  // the picker now offers the folder it just created
  await expect(page.locator('select.folderpick')).toHaveValue('e2e-scratch')

  // it lists under its folder and opens, then clean up through the UI
  await page.goto('/#/workflows')
  await expect(page.getByText('e2e-scratch/')).toBeVisible()
  await page.goto('/#/workflows/e2e-scratch/E2EScratch')
  await expect(
    page.getByRole('heading', { name: 'e2e-scratch/E2EScratch' }),
  ).toBeVisible()
  await page.getByRole('button', { name: /delete this workflow/ }).click()
  await page
    .getByRole('alertdialog')
    .getByRole('button', { name: 'Delete', exact: true })
    .click()
  await expect(page.getByRole('heading', { name: 'Workflows' })).toBeVisible()
  await expect(page.getByRole('link', { name: /E2EScratch/ })).toHaveCount(0)
})

test('the editor back link walks back to the workflow it opened', async ({
  page,
}) => {
  await page.goto('/#/workflows/models/z-image')
  await page.getByRole('link', { name: 'Edit', exact: true }).click()
  await expect(page).toHaveURL(/#\/ws\/default\/edit\/models\/z-image$/)
  // the way back to the read-only page, which the bare "← workflows"
  // link never offered
  await page.getByRole('link', { name: 'models/z-image', exact: true }).click()
  await expect(page).toHaveURL(/#\/ws\/default\/workflows\/models\/z-image$/)
  await expect(
    page.getByRole('heading', { name: 'models/z-image' }),
  ).toBeVisible()
})

test('prompts page lists, creates at the root, and deletes', async ({
  page,
}) => {
  test.setTimeout(60_000)
  await page.goto('/#/prompts')
  await expect(page.getByRole('heading', { name: 'Prompts' })).toBeVisible()
  // the starter library renders, with folder grouping and metadata badges
  await expect(
    page.getByRole('link', { name: /scenic_landscape/ }),
  ).toBeVisible()
  await expect(page.getByRole('button', { name: /^minimax\// })).toBeVisible()

  // create a scratch prompt through the editor
  await page.goto('/#/prompt-edit')
  await page.locator('#prompt-text').fill('an e2e scratch prompt')
  await page.getByPlaceholder('MyPrompt').fill('E2EScratchPrompt')
  await page.getByRole('button', { name: 'Save' }).click()
  await expect(page.getByText(/Saved to/)).toBeVisible({ timeout: 30_000 })

  // reopen it from the library, then clean up through the UI's own delete
  await page.goto('/#/prompt-edit/E2EScratchPrompt')
  await expect(page.locator('#prompt-text')).toHaveValue(
    'an e2e scratch prompt',
    { timeout: 15_000 },
  )
  await page.getByRole('button', { name: /delete this prompt/ }).click()
  await page
    .getByRole('alertdialog')
    .getByRole('button', { name: 'Delete', exact: true })
    .click()
  await expect(page.getByRole('heading', { name: 'Prompts' })).toBeVisible()
  await expect(
    page.getByRole('link', { name: 'E2EScratchPrompt' }),
  ).toHaveCount(0)
})

test('jobs and gallery pages render', async ({ page }) => {
  await page.goto('/#/jobs')
  await expect(page.getByRole('heading', { name: 'Jobs' })).toBeVisible()
  await page.goto('/#/gallery')
  await expect(page.getByRole('heading', { name: 'Gallery' })).toBeVisible()
})

test('gallery groups every run of a workflow under one folder', async ({
  page,
}) => {
  await page.goto('/#/gallery')
  // The fixture seeds two runs of the same workflow; a heading per run would
  // show a timestamped folder name. Scoped to the folder headings
  // (`.groupheading`) rather than every button - a cell's image `alt` is the full
  // file name and would otherwise also match the run id pattern.
  const folderHeadings = page.locator('.groupheading')
  await expect(
    folderHeadings.filter({ hasText: /\d{8}-\d{6}-[0-9a-f]{8}/ }),
  ).toHaveCount(0)
  await expect(
    folderHeadings.filter({ hasText: 'e2e-run-group/' }),
  ).toBeVisible()
})

test('downloads a multi-file gallery selection as one zip', async ({
  page,
}) => {
  await page.goto('/#/gallery')
  await expect(page.getByRole('heading', { name: 'Gallery' })).toBeVisible()

  // the fixture seeds these two files into the output directory
  // Carbon draws the box as the input's label, over it
  for (const name of ['select e2e-one.png', 'select e2e-two.png'])
    await page.getByRole('checkbox', { name }).check({ force: true })
  await expect(page.getByText('2 selected')).toBeVisible()

  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: /download the selected/ }).click()
  expect((await download).suggestedFilename()).toMatch(/^dw-outputs-.*\.zip$/)
})

test('validation flags a signature typo through the real server', async ({
  page,
}) => {
  test.setTimeout(90_000)
  // through the same origin the UI uses - schema-valid, signature-wrong.
  // sizes=false keeps the hub out of it: 'x' is no model repo, and a
  // validate that asks the hub refuses it (not_found), which is not what
  // this test is about
  const broken = {
    id: 'typo_check',
    steps: [
      {
        name: 'gen',
        pipeline: {
          configuration: { component_type: 'ZImagePipeline' },
          from_pretrained_arguments: { model_name: 'x' },
          arguments: { prompt: 'p', guidance_scael: 3 },
        },
      },
    ],
  }
  const response = await page.request.post('/api/validate?sizes=false', {
    data: { workflow: broken },
    timeout: 60_000,
  })
  const result = await response.json()
  expect(result.valid).toBe(true)
  expect(result.warnings.join(' ')).toContain('guidance_scael')
})

test('models page inventories the hub cache', async ({ page }) => {
  // Read-only: this runs against the developer's real hub cache
  await page.goto('/#/server/models/downloaded')
  await expect(page.locator('h1')).toHaveText('Models')
  await expect(page.locator('.pagehead .muted')).toContainText('cached', {
    timeout: 30_000,
  })
  // The download form is present but never submitted here
  await expect(page.getByLabel('Hugging Face repo to download')).toBeVisible()
})

test('task steps get introspection-driven forms', async ({ page }) => {
  await page.goto('/#/edit/templates/image-to-text')
  await page.getByRole('button', { name: 'full' }).first().click()
  // the command's discovered schema renders labeled fields
  await expect(page.locator('label', { hasText: 'image' }).first()).toBeVisible(
    { timeout: 30_000 },
  )
  // image_to_text takes **kwargs, so the free-form add is offered too. It
  // waits on the schema the server discovers - its first read imports the
  // task's module - while the label above can match before it arrives
  await expect(
    page.getByPlaceholder('add custom argument…').first(),
  ).toBeVisible({ timeout: 30_000 })
})

test('editor flags a dangling reference without asking the server', async ({
  page,
}) => {
  await page.goto('/#/edit/models/z-image')
  await expect(page.locator('#wfvar-prompt')).toBeVisible()
  await expect(page.locator('.stepwarn')).toHaveCount(0)
  // removing the variable the step's prompt argument points at - the
  // remove button follows the label now that the value sits in a wrapper
  await page
    .locator('label[for="wfvar-prompt"]')
    .locator('xpath=following-sibling::button[1]')
    .click()
  await expect(page.locator('.stepwarn')).toContainText(
    'variable:prompt - no such variable is declared',
  )
})

test('the theme toggle re-themes an open Monaco editor', async ({ page }) => {
  // Playwright's default colour scheme is light, so "system" starts light
  await page.goto('/#/workflows/models/z-image')
  // the definition is collapsed by default, so ask for it first
  await page.getByRole('button', { name: 'show JSON' }).click()
  const editor = page.locator('.monaco-editor').first()
  await expect(editor).toBeVisible({ timeout: 20_000 })
  await expect(editor).toHaveClass(/\bvs\b/)

  const toggle = page.getByRole('button', { name: /^theme:/i })
  await toggle.click() // system -> light
  await toggle.click() // light -> dark
  await expect(toggle).toHaveAccessibleName(/theme: dark/i)
  await expect(editor).toHaveClass(/vs-dark/)

  await toggle.click() // dark -> system (light)
  await expect(editor).not.toHaveClass(/vs-dark/)
  await expect(editor).toHaveClass(/\bvs\b/)
})

test('an unknown job renders an error rather than a blank page', async ({
  page,
}) => {
  await page.goto('/#/jobs/does-not-exist')
  await expect(
    page.getByText(
      "Couldn't load job does-not-exist: job does-not-exist wasn't found",
    ),
  ).toBeVisible()
  await expect(page.getByRole('button', { name: 'Retry' })).toBeVisible()
})

test('the workflow page checks a run as you edit, and places each finding', async ({
  page,
}) => {
  test.setTimeout(90_000)
  const asked: { url: string; body: Record<string, unknown> }[] = []
  await page.route('**/api/validate**', async (route) => {
    const body = route.request().postDataJSON() as Record<string, unknown>
    asked.push({ url: route.request().url(), body })
    const args = (body.arguments ?? {}) as Record<string, unknown>
    // the page sends typed values: a number, not the typed string
    const refused = args.num_inference_steps === 0
    await route.fulfill({
      json: {
        valid: !refused,
        error: refused ? 'refused' : null,
        errors: refused
          ? [
              {
                path: 'arguments.num_inference_steps',
                message: 'must be at least 1',
              },
            ]
          : [],
        warnings: ['<img src=x onerror="window.__pwned=1"> a general note'],
        plan: refused
          ? undefined
          : {
              fingerprint: 'sha256:e2e',
              steps: 1,
              list_entries: {},
              cached_steps: 0,
              downloads_required: [],
              estimate: {
                minutes: 3,
                basis: 'catalog',
                device: 'mps',
                measured_on: 'card',
                partial: false,
              },
            },
      },
    })
  })
  await page.goto('/#/workflows/models/z-image')
  const check = page.getByRole('region', { name: 'run check' })
  await expect(check.getByText('Ready to run.')).toBeVisible()
  await expect(check).toContainText('about 3 min')
  expect(asked[0].body.workflow_path).toBe('models/z-image')
  expect(asked[0].url).toContain('sizes=false')
  // a hostile warning prints as text
  await check.getByText(/note for the workflow's author/).click()
  await expect(check.getByText(/<img src=x onerror=/)).toBeVisible()
  expect(
    await page.evaluate(() => (window as { __pwned?: number }).__pwned),
  ).toBeUndefined()

  await page.getByLabel('num_inference_steps').fill('0')
  await expect(check.getByText(/A job would be refused/)).toBeVisible()
  await expect(
    page.locator('[data-findings-for="num_inference_steps"]'),
  ).toContainText('must be at least 1')
  // the field's error is shown under the field and nowhere in the run check
  await expect(check).not.toContainText('must be at least 1')
  // a refusing check turns Run into Fix, which goes to the field
  await page.getByRole('button', { name: 'Fix 1 issue' }).click()
  await expect(page.getByLabel('num_inference_steps')).toBeFocused()
})
