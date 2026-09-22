/** Small date/number helpers shared by the chat list, Runs and Insights. */

const DAY_MS = 86_400_000;

function startOfDay(date: Date): number {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

export function parseDate(iso: string): Date {
  return new Date(iso);
}

/** "just now", "12 min ago", "3 h ago", "Yesterday", "Mon", "17 Sep". */
export function relativeTime(iso: string, now: Date = new Date()): string {
  const date = parseDate(iso);
  const time = date.getTime();
  if (Number.isNaN(time)) return "";
  const diff = now.getTime() - time;
  if (diff < 45_000) return "just now";
  if (diff < 3_600_000) return `${Math.max(1, Math.round(diff / 60_000))} min ago`;
  const days = Math.round((startOfDay(now) - startOfDay(date)) / DAY_MS);
  if (days <= 0) return `${Math.round(diff / 3_600_000)} h ago`;
  if (days === 1) return "Yesterday";
  if (days < 7) return date.toLocaleDateString([], { weekday: "short" });
  return date.toLocaleDateString([], { day: "numeric", month: "short", ...(date.getFullYear() !== now.getFullYear() ? { year: "numeric" } : {}) });
}

export type DayGroup = "Today" | "Yesterday" | "Previous 7 days" | "Earlier";
export const DAY_GROUP_ORDER: DayGroup[] = ["Today", "Yesterday", "Previous 7 days", "Earlier"];

export function dayGroup(iso: string, now: Date = new Date()): DayGroup {
  const days = Math.round((startOfDay(now) - startOfDay(parseDate(iso))) / DAY_MS);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  if (days < 7) return "Previous 7 days";
  return "Earlier";
}

/** "21 Sep 2026, 09:22" */
export function fullDate(iso: string): string {
  const date = parseDate(iso);
  if (Number.isNaN(date.getTime())) return "";
  return `${date.toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" })}, ${date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false })}`;
}

export function clock(iso: string): string {
  const date = parseDate(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
}

export function percent(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return `${Math.round(value * 100)}%`;
}

export function plural(count: number, singular: string, pluralForm = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : pluralForm}`;
}
