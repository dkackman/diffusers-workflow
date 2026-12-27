import Content from './sidebar-content.svelte'
import GroupLabel from './sidebar-group-label.svelte'
import Group from './sidebar-group.svelte'
import Header from './sidebar-header.svelte'
import MenuButton from './sidebar-menu-button.svelte'
import MenuItem from './sidebar-menu-item.svelte'
import Menu from './sidebar-menu.svelte'
import Provider from './sidebar-provider.svelte'
import Root from './sidebar.svelte'
import { useSidebar } from './context.svelte.js'

export {
  Content,
  Group,
  GroupLabel,
  Header,
  Menu,
  MenuButton,
  MenuItem,
  Provider,
  Root,
  //
  Root as Sidebar,
  Content as SidebarContent,
  Group as SidebarGroup,
  GroupLabel as SidebarGroupLabel,
  Header as SidebarHeader,
  Menu as SidebarMenu,
  MenuButton as SidebarMenuButton,
  MenuItem as SidebarMenuItem,
  Provider as SidebarProvider,
  useSidebar,
}
