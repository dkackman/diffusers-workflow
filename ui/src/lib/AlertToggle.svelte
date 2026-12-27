<script lang="ts">
  import { HeaderGlobalAction } from 'carbon-components-svelte'
  import NotificationIcon from 'carbon-icons-svelte/lib/Notification.svelte'
  import NotificationOff from 'carbon-icons-svelte/lib/NotificationOff.svelte'
  import { alertMode } from './finishAlert'
  import { alerts, toggleAlerts } from './alerts.svelte'
</script>

<HeaderGlobalAction
  icon={alerts.on ? NotificationIcon : NotificationOff}
  isActive={alerts.on}
  aria-pressed={alerts.on}
  onclick={toggleAlerts}
  iconDescription={alerts.on
    ? 'stop job-finished alerts'
    : 'alert me when a job finishes'}
  title={alerts.on
    ? undefined
    : alertMode() === 'chime'
      ? 'chime when a job finishes while this tab is in the background (this page is not a secure origin, so desktop notifications are unavailable)'
      : 'notify me when a job finishes while this tab is in the background'}
/>
