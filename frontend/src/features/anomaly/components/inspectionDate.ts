const inspectionDate = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

export function todayInKolkata(now = new Date()) {
  return inspectionDate.format(now).split("/").reverse().join("-");
}
