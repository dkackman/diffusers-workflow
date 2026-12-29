<script lang="ts">
  import IconButton from './ui/IconButton.svelte'
  import NotificationIcon from '@lucide/svelte/icons/bell'
  import BellOff from '@lucide/svelte/icons/bell-off'
  import { alertMode } from './finishAlert'
  import { alerts, toggleAlerts } from './alerts.svelte'
</script>

<IconButton
  icon={alerts.on ? NotificationIcon : BellOff}
  aria-pressed={alerts.on}
  onclick={toggleAlerts}
  label={alerts.on
    ? 'stop job-finished alerts'
    : 'alert me when a job finishes'}
  title={alerts.on
    ? undefined
    : alertMode() === 'chime'
      ? 'chime when a job finishes while this tab is in the background (this page is not a secure origin, so desktop notifications are unavailable)'
      : 'notify me when a job finishes while this tab is in the background'}
/>
