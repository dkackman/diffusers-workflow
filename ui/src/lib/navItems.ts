// The sidebar's nav rows: each section's route, label and icon
import Activity from 'carbon-icons-svelte/lib/Activity.svelte'
import Catalog from 'carbon-icons-svelte/lib/Catalog.svelte'
import Task from 'carbon-icons-svelte/lib/Task.svelte'
import DataBase from 'carbon-icons-svelte/lib/DataBase.svelte'
import FolderOpen from 'carbon-icons-svelte/lib/FolderOpen.svelte'
import ImageCopy from 'carbon-icons-svelte/lib/ImageCopy.svelte'
import Dashboard from 'carbon-icons-svelte/lib/Dashboard.svelte'
import Layers from 'carbon-icons-svelte/lib/Layers.svelte'
import ListChecked from 'carbon-icons-svelte/lib/ListChecked.svelte'
import AddComment from 'carbon-icons-svelte/lib/AddComment.svelte'
import Plug from 'carbon-icons-svelte/lib/Plug.svelte'
import BareMetalServer from 'carbon-icons-svelte/lib/BareMetalServer.svelte'
import Edit from 'carbon-icons-svelte/lib/Edit.svelte'
import {
  SECTION_LABELS,
  type ServerSection,
  type SharedSection,
  type WsSection,
} from './routes'

export const WS_ITEMS: {
  section: WsSection
  label: string
  icon: typeof Layers
}[] = [
  {
    section: 'overview',
    label: SECTION_LABELS.ws.overview,
    icon: Dashboard,
  },
  {
    section: 'workflows',
    label: SECTION_LABELS.ws.workflows,
    icon: Layers,
  },
  { section: 'jobs', label: SECTION_LABELS.ws.jobs, icon: ListChecked },
  {
    section: 'requests',
    label: SECTION_LABELS.ws.requests,
    icon: Task,
  },
  { section: 'gallery', label: SECTION_LABELS.ws.gallery, icon: ImageCopy },
  { section: 'assets', label: SECTION_LABELS.ws.assets, icon: FolderOpen },
  { section: 'edit', label: SECTION_LABELS.ws.edit, icon: Edit },
]
export const SHARED_ITEMS: {
  section: SharedSection
  label: string
  icon: typeof Layers
}[] = [
  {
    section: 'prompts',
    label: SECTION_LABELS.shared.prompts,
    icon: AddComment,
  },
  {
    section: 'assets',
    label: SECTION_LABELS.shared.assets,
    icon: FolderOpen,
  },
  {
    section: 'examples',
    label: SECTION_LABELS.shared.examples,
    icon: Catalog,
  },
]
export const SERVER_ITEMS: {
  section: ServerSection
  label: string
  icon: typeof Layers
}[] = [
  {
    section: 'activity',
    label: SECTION_LABELS.server.activity,
    icon: Activity,
  },
  { section: 'models', label: SECTION_LABELS.server.models, icon: DataBase },
  { section: 'connect', label: SECTION_LABELS.server.connect, icon: Plug },
  {
    section: 'system',
    label: SECTION_LABELS.server.system,
    icon: BareMetalServer,
  },
]
