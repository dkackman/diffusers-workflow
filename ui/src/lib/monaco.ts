/** Monaco, loaded lazily: this module is only imported dynamically from
 * JsonEditor, so the editor lands in its own chunk and the main bundle
 * stays small. It loads the editor core, its contributions
 * (monacoContribs.ts) and the JSON language - none of the package's other
 * languages, which `import 'monaco-editor'` would bring (ESLint refuses
 * that import). The workflow schema is wired into the JSON language
 * service, which is the whole point - validation, completion and hover
 * come from dw/workflow_schema.json's own descriptions. */
import * as monaco from 'monaco-editor/editor/editor.api.js'
import './monacoContribs'
// monaco maps 'monaco-editor/*' onto its esm/vs tree via package exports;
// the JSON language service is languages/features/json
import { jsonDefaults } from 'monaco-editor/languages/features/json/register.js'
import editorWorker from 'monaco-editor/editor/editor.worker.js?worker'
import jsonWorker from 'monaco-editor/language/json/json.worker.js?worker'

self.MonacoEnvironment = {
  getWorker(_workerId: string, label: string) {
    return label === 'json' ? new jsonWorker() : new editorWorker()
  },
}

let configured = false

// Quiet JSON matching the pre-Monaco editor: string values in the app
// ink, property names in blue, numbers and true/false/null in the
// status colours, punctuation muted - enough to read the shape of a
// document at a glance without a syntax rainbow. The palettes repeat app.css's
// two themes by value (card, foreground, running, success, warning and
// muted-foreground) rather than reading the live CSS tokens: setup runs once,
// under whichever theme is active, and the editor re-themes at runtime - a
// light theme defined while dark was active would carry dark colours
const PALETTES = {
  'dw-dark': {
    base: 'vs-dark',
    ink: 'fafafa',
    key: '51a2ff',
    number: '00d492',
    literal: 'ffb900',
    muted: 'a1a1a1',
    panel: '171717',
  },
  'dw-light': {
    base: 'vs',
    ink: '0a0a0a',
    key: '1447e6',
    number: '007a55',
    literal: 'bb4d00',
    muted: '737373',
    panel: 'ffffff',
  },
} as const

/** Wire the workflow and prompt schemas into the JSON language service. */
async function configureSchemas(): Promise<void> {
  try {
    const { api } = await import('./api')
    // Each editor names its model workflow-*.json or prompt-*.json, which
    // is what routes the right schema to it. A missing prompt schema (an
    // older server) must not cost workflow editing its diagnostics
    const schema = await api.getSchema()
    const schemas = [
      {
        uri: 'dw://workflow-schema',
        fileMatch: ['**/workflow-*.json'],
        schema,
      },
    ]
    try {
      const promptSchema = await api.getPromptSchema()
      schemas.push({
        uri: 'dw://prompt-schema',
        fileMatch: ['**/prompt-*.json'],
        schema: promptSchema,
      })
    } catch {
      /* prompt schema unreachable - prompt JSON stays plain */
    }
    jsonDefaults.setDiagnosticsOptions({
      validate: true,
      enableSchemaRequest: false,
      schemas,
    })
  } catch {
    /* schema endpoint unreachable - plain JSON editing still works */
  }
}

function defineThemes(): void {
  for (const [name, palette] of Object.entries(PALETTES)) {
    monaco.editor.defineTheme(name, {
      base: palette.base,
      inherit: true,
      rules: [
        { token: 'string.key.json', foreground: palette.key },
        { token: 'string.value.json', foreground: palette.ink },
        { token: 'number.json', foreground: palette.number },
        { token: 'keyword.json', foreground: palette.literal },
        { token: 'delimiter.bracket.json', foreground: palette.muted },
        { token: 'delimiter.array.json', foreground: palette.muted },
        { token: 'delimiter.colon.json', foreground: palette.muted },
        { token: 'delimiter.comma.json', foreground: palette.muted },
      ],
      colors: {
        'editor.background': '#' + palette.panel,
        'editor.foreground': '#' + palette.ink,
        'editorLineNumber.foreground': '#' + palette.muted,
      },
    })
  }
}

export async function setupMonaco() {
  if (configured) return monaco
  configured = true
  await configureSchemas()
  defineThemes()
  return monaco
}

export function currentTheme(): string {
  // theme.ts keeps the class right for the choice and the system alike
  const dark = document.documentElement.classList.contains('dark')
  return dark ? 'dw-dark' : 'dw-light'
}
