// All times come from the API in UTC and are SHOWN in India time (Asia/Kolkata),
// whatever time zone the browser is in.
export const DISPLAY_TZ = "Asia/Kolkata";

const hourFmt = new Intl.DateTimeFormat("en-GB", { timeZone: DISPLAY_TZ, hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
const dateTimeFmt = new Intl.DateTimeFormat("en-GB", {
  timeZone: DISPLAY_TZ, weekday: "short", day: "numeric", month: "short", year: "numeric",
  hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const dateFmt = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC", weekday: "short", day: "numeric", month: "short", year: "numeric",
});

function parse(iso: string): Date {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) throw new RangeError(`not a valid time: ${iso}`);
  return d;
}

/** "2024-09-30T12:30:00Z" -> "18:00" (India time). */
export function formatIstHour(iso: string): string {
  return hourFmt.format(parse(iso));
}

/** "2024-09-29T18:30:00Z" -> "Mon, 30 Sept 2024, 00:00 IST". */
export function formatIstDateTime(iso: string): string {
  return `${dateTimeFmt.format(parse(iso))} IST`;
}

/** A calendar date that is already in India time: "2024-09-30" -> "Mon, 30 Sept 2024". */
export function formatIstDate(isoDate: string): string {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(isoDate)) throw new RangeError(`not a date: ${isoDate}`);
  return dateFmt.format(new Date(`${isoDate}T12:00:00Z`));
}

/** The India-time calendar date of an instant: "2024-09-29T18:30:00Z" -> "2024-09-30". */
export function istDateOf(iso: string): string {
  const parts = new Intl.DateTimeFormat("en-CA", { timeZone: DISPLAY_TZ, year: "numeric", month: "2-digit", day: "2-digit" })
    .format(parse(iso));
  return parts; // en-CA formats as YYYY-MM-DD
}
