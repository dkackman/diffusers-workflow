// The sidebar's nav rows: each section's route, label and icon
import Activity from '@lucide/svelte/icons/activity'
import BookCopy from '@lucide/svelte/icons/book-copy'
import ClipboardList from '@lucide/svelte/icons/clipboard-list'
import Database from '@lucide/svelte/icons/database'
import FolderOpen from '@lucide/svelte/icons/folder-open'
import Images from '@lucide/svelte/icons/images'
import LayoutDashboard from '@lucide/svelte/icons/layout-dashboard'
import Layers from '@lucide/svelte/icons/layers'
import ListChecks from '@lucide/svelte/icons/list-checks'
import MessageSquarePlus from '@lucide/svelte/icons/message-square-plus'
import Plug from '@lucide/svelte/icons/plug'
import Server from '@lucide/svelte/icons/server'
import Pencil from '@lucide/svelte/icons/pencil'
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
    icon: LayoutDashboard,
  },
  {
    section: 'workflows',
    label: SECTION_LABELS.ws.workflows,
    icon: Layers,
  },
  { section: 'jobs', label: SECTION_LABELS.ws.jobs, icon: ListChecks },
  {
    section: 'requests',
    label: SECTION_LABELS.ws.requests,
    icon: ClipboardList,
  },
  { section: 'gallery', label: SECTION_LABELS.ws.gallery, icon: Images },
  { section: 'assets', label: SECTION_LABELS.ws.assets, icon: FolderOpen },
  { section: 'edit', label: SECTION_LABELS.ws.edit, icon: Pencil },
]
export const SHARED_ITEMS: {
  section: SharedSection
  label: string
  icon: typeof Layers
}[] = [
  {
    section: 'prompts',
    label: SECTION_LABELS.shared.prompts,
    icon: MessageSquarePlus,
  },
  {
    section: 'assets',
    label: SECTION_LABELS.shared.assets,
    icon: FolderOpen,
  },
  {
    section: 'examples',
    label: SECTION_LABELS.shared.examples,
    icon: BookCopy,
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
  { section: 'models', label: SECTION_LABELS.server.models, icon: Database },
  { section: 'connect', label: SECTION_LABELS.server.connect, icon: Plug },
  {
    section: 'system',
    label: SECTION_LABELS.server.system,
    icon: Server,
  },
]
