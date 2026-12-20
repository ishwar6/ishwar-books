/** Calendar days in the reader's local timezone, unaffected by daylight saving changes. */
export function deadlineLabel(deadline?: string, now = new Date()) {
  if (!deadline) return 'Deadline to be announced'
  const end = Date.parse(`${deadline}T00:00:00Z`)
  if (!Number.isFinite(end)) return 'Deadline to be announced'
  const today = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate())
  const days = Math.round((end - today) / 86_400_000)
  if (days < 0) return 'Deadline passed'
  if (days === 0) return 'Due today'
  return `${days} ${days === 1 ? 'day' : 'days'} left`
}
