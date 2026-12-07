# %%
import argparse
import os, gc, warnings
from pathlib import Path
import numpy as np, pandas as pd
from config import PROCESSED_DIR, RAW_DIR
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 80)

parser = argparse.ArgumentParser(description="Prepare standardized anomaly data for scoring.")
parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
parser.add_argument("--std-dir", type=Path, default=PROCESSED_DIR / "std")
parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR / "prep")
parser.add_argument("--holiday-calendar", type=Path, help="Approved feature-mask dates (date, name, optional source)")
args = parser.parse_args()
RAW, STD, OUT = args.raw_dir, args.std_dir, args.output_dir
OUT.mkdir(parents=True, exist_ok=True)
assert (STD / "clean_meter_readings.csv.gz").exists(), "run 02_std_cleaning.py first"
print("std input:", STD); print("output:", OUT)
def one(pattern):
    hits = sorted(p for p in RAW.glob(pattern) if p.is_file()); assert hits, f"no file matches {pattern}"; return hits[0]

# ---------------- decisions ----------------
IST = "Asia/Kolkata"
SPIKE_MULT = 10                    # A2: reading above SPIKE_MULT x the meter's own median of positive readings
MIN_POSITIVE_FOR_OWN_MEDIAN = 500  # meters with fewer positive readings are skipped (the 1.5x sanctioned limit already applies)
MAX_INTERP_HOURS = 2               # A4 / team rule S11
TEMP_MIN_C, TEMP_MAX_C = 5.0, 45.0 # A3
OUTAGE_MISSING_METERS = 40         # A5: >= this many of a feeder's 50 meters missing in the same hour
OUTAGE_ZERO_METERS = 10            # A5: >= this many meters of one feeder at zero in the same hour
ZERO_EPS = 0.001
SILENT_DAYS = 7

DQ = []
def log(table, rule, rows, detail=""):
    DQ.append((table, rule, int(rows), detail)); print(f"[{table}] {rule}: {int(rows):,} {detail}")

def ist_slot(ts):
    # start of the IST hour the reading belongs to, returned in UTC (IST is UTC+5:30, so floor in IST, not in UTC)
    return ts.dt.tz_convert(IST).dt.floor("h").dt.tz_convert("UTC")

def rows_from_csv(path, rownums, reasons, chunk=500_000):
    # original text of selected rows (1 = first data row) of a std file, for the quarantine table
    rownums = np.asarray(rownums); reasons = np.asarray(reasons, dtype=object)
    if len(rownums) == 0: return pd.DataFrame(columns=["source_file", "row_number", "reason", "raw_row"])
    o = np.argsort(rownums); rn, rs = rownums[o], reasons[o]; out = []; start = 0
    for ch in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=chunk):
        lo, hi = start + 1, start + len(ch); sel = (rn >= lo) & (rn <= hi)
        if sel.any():
            sub = ch.iloc[rn[sel] - lo]
            out.append(pd.DataFrame({"source_file": path.name, "row_number": rn[sel], "reason": rs[sel], "raw_row": sub.apply(",".join, axis=1).values}))
        start += len(ch)
    return pd.concat(out, ignore_index=True)

def fill_short_gaps(mat, max_len):
    # fill interior NaN runs of at most max_len with a straight line; returns the filled copy and a mask of filled cells
    out = mat.copy(); filled = np.zeros(mat.shape, dtype=bool)
    for r in range(mat.shape[0]):
        x = out[r]; isn = np.isnan(x)
        if not isn.any(): continue
        d = np.diff(np.concatenate(([0], isn.astype(np.int8), [0])))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            L = e - s
            if s > 0 and e < x.size and L <= max_len:
                x[s:e] = x[s - 1] + (x[e] - x[s - 1]) * np.arange(1, L + 1) / (L + 1); filled[r, s:e] = True
    return out, filled

def runs(mask):
    d = np.diff(np.concatenate(([0], np.asarray(mask).astype(np.int8), [0]))); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

# %%
meters = pd.read_csv(one("meters.csv*")); feeders = pd.read_csv(one("feeders.csv*"))
mids = sorted(meters.meter_id); n_m = len(mids); m_i = meters.set_index("meter_id").loc[mids]; sanc = m_i.sanctioned_kw.to_numpy()
rd = pd.read_csv(STD / "clean_meter_readings.csv.gz")
ts = pd.to_datetime(rd.ts_start, utc=True, format="%Y-%m-%dT%H:%M:%SZ")
mc = pd.Categorical(rd.meter_id, categories=mids).codes.astype("int16"); assert (mc >= 0).all()
kwh = rd.kwh.to_numpy(dtype=float); E_src = rd.is_estimated.to_numpy(dtype=bool); N = len(rd); del rd
print("std rows:", N, "| meters:", len(np.unique(mc)), "| empty kwh:", int(np.isnan(kwh).sum()), "| is_estimated:", int(E_src.sum()))
log("meter_readings", "rows read from the standard cleaning", N)

# %%
slot = ist_slot(ts); minute = ts.dt.tz_convert(IST).dt.minute.to_numpy(); on_hour = minute == 0
SLOT0 = slot.min(); H = int((slot.max() - SLOT0).total_seconds() // 3600) + 1
slot_idx = ((slot - SLOT0).dt.total_seconds() // 3600).astype("int32").to_numpy()
log("meter_readings", "A1: off-the-hour readings moved into their hour slot", (~on_hour).sum(), f"(:15 {int((minute == 15).sum()):,}, :30 {int((minute == 30).sum()):,}, :45 {int((minute == 45).sum()):,})")
print("first slot:", SLOT0, "=", SLOT0.tz_convert(IST), "| last slot:", slot.max().tz_convert(IST), "| slots per meter:", H)

status = np.zeros(N, dtype=np.int8); REASONS = {1: "duplicate_after_hour_alignment", 2: "empty_value", 3: "spike_vs_own_median"}
order = np.lexsort((np.arange(N), on_hour, slot_idx, mc))           # per (meter, slot): on-hour first, then file order; keep the last
s_m, s_s = mc[order], slot_idx[order]
is_last = np.ones(N, bool); is_last[:-1] = (s_m[:-1] != s_m[1:]) | (s_s[:-1] != s_s[1:])
status[order[~is_last]] = 1
log("meter_readings", "readings that collide with another reading in the same slot", (~is_last).sum())
del slot, minute; _ = gc.collect()

# %%
m_empty = (status == 0) & np.isnan(kwh); status[m_empty] = 2
pos = (status == 0) & (kwh > 0)
ref = pd.DataFrame({"i": mc[pos], "k": kwh[pos]}).groupby("i").k.agg(["median", "size"]).reindex(range(n_m))
use_own = (ref["size"].fillna(0) >= MIN_POSITIVE_FOR_OWN_MEDIAN).to_numpy()
thr = np.where(use_own, SPIKE_MULT * ref["median"].to_numpy(), np.inf)
spike = (status == 0) & (kwh > thr[mc]); status[spike] = 3
meter_reference = pd.DataFrame({"meter_id": mids, "median_positive_kwh": ref["median"].to_numpy(), "n_positive_readings": ref["size"].fillna(0).astype(int).to_numpy(),
                                "spike_threshold_kwh": np.where(use_own, thr, np.nan), "method": np.where(use_own, f"{SPIKE_MULT}x_own_median", "skipped_too_few_positive_readings")})
log("meter_readings", "empty values (slot becomes a hole)", m_empty.sum())
log("meter_readings", f"A2: spikes above {SPIKE_MULT}x own median quarantined", spike.sum(), f"| meters affected {len(np.unique(mc[spike]))}")
print("meters skipped (too few positive readings):", meter_reference[meter_reference.method.str.startswith("skipped")].meter_id.tolist())
if spike.any():
    r_ = kwh[spike] / ref["median"].to_numpy()[mc[spike]]
    print("spike / own median: min", round(float(r_.min()), 1), "| median", round(float(np.median(r_)), 1), "| max", round(float(r_.max()), 1))
    print("value / sanctioned load of these spikes: max", round(float((kwh[spike] / sanc[mc[spike]]).max()), 2), "(all are below the 1.5x limit, which is why they survived the standard cleaning)")
summary = pd.Series(status).map({0: "kept"} | REASONS).value_counts(); print(summary.to_string()); assert summary.sum() == N

# %%
kept = status == 0
M = np.full((n_m, H), np.nan); Esrc = np.zeros((n_m, H), dtype=bool)
M[mc[kept], slot_idx[kept]] = kwh[kept]; Esrc[mc[kept], slot_idx[kept]] = E_src[kept]
assert np.count_nonzero(~np.isnan(M)) == kept.sum(), "two kept rows share a slot"
present = ~np.isnan(M)
print("grid:", M.shape, "| observed cells:", int(present.sum()), "| holes:", int((~present).sum()))
Mf, interp = fill_short_gaps(M, MAX_INTERP_HOURS)
log("meter_readings", f"A4: hours interpolated (holes of 1-{MAX_INTERP_HOURS} h), is_estimated = true", interp.sum())

# %%
feeder_ids = sorted(feeders.feeder_id); fcode = pd.Categorical(m_i.feeder_id, categories=feeder_ids).codes
miss_cnt = np.vstack([(~present[fcode == f]).sum(0) for f in range(len(feeder_ids))])
zero_cnt = np.vstack([((M[fcode == f] <= ZERO_EPS) & present[fcode == f]).sum(0) for f in range(len(feeder_ids))])
events = []; OUT_MASK = np.zeros((n_m, H), dtype=bool)
for f, fid in enumerate(feeder_ids):
    for kind, cnt, th in [("missing_feeder_wide", miss_cnt[f], OUTAGE_MISSING_METERS), ("zero_feeder_wide", zero_cnt[f], OUTAGE_ZERO_METERS)]:
        for s, e in runs(cnt >= th):
            events.append((fid, kind, SLOT0 + pd.Timedelta(hours=int(s)), SLOT0 + pd.Timedelta(hours=int(e)), int(e - s), int(cnt[s:e].max()))); OUT_MASK[fcode == f, s:e] = True
outage_mask = pd.DataFrame(events, columns=["feeder_id", "kind", "start_ts", "end_ts", "n_hours", "max_meters_affected"]).sort_values(["start_ts", "feeder_id"]).reset_index(drop=True)
for column in ("start_ts", "end_ts"):
    outage_mask[column] = pd.to_datetime(outage_mask[column], utc=True)
outage_mask["start_ist"] = outage_mask.start_ts.dt.tz_convert(IST).dt.strftime("%Y-%m-%d %H:%M"); outage_mask["end_ist_exclusive"] = outage_mask.end_ts.dt.tz_convert(IST).dt.strftime("%Y-%m-%d %H:%M")
log("masks", "feeder-wide events", len(outage_mask), str(outage_mask.kind.value_counts().to_dict())); log("masks", "feeder-hours masked", outage_mask.n_hours.sum())
outage_mask

# %%
# Holidays: Central Government gazetted list (Jan-Sep 2024) plus 1 Jan. The day's mean usage is compared with the same weekday on other days
# (estimated hours and feeder-wide event hours excluded). Days that deviate by more than 15% and are not on the list are shown, not masked.
first_hour = SLOT0.tz_convert(IST)
first_day = first_hour.normalize()
before = first_hour.hour
after = -(before + H) % 24
V = np.where(present & ~Esrc & ~OUT_MASK, M, np.nan)
V = np.pad(V, ((0, 0), (before, after)), constant_values=np.nan)
nd = V.shape[1] // 24
days = pd.date_range(first_day.tz_localize(None), periods=nd, freq="D")
cat_arr = m_i.category.to_numpy()
daily = pd.DataFrame({c: np.nanmean(V[cat_arr == c].reshape(-1, nd, 24), axis=(0, 2)) for c in ["household", "commercial", "industrial"]}, index=days)
ratio_day = daily / daily.groupby(daily.index.dayofweek).transform("median")
hol = pd.DataFrame([("2024-01-01", "New Year's Day", "added by the squad (not gazetted)"), ("2024-01-26", "Republic Day", "gazetted"), ("2024-03-25", "Holi", "gazetted"),
    ("2024-03-29", "Good Friday", "gazetted"), ("2024-04-11", "Id-ul-Fitr", "gazetted"), ("2024-04-17", "Ram Navami", "gazetted"), ("2024-04-21", "Mahavir Jayanti", "gazetted"),
    ("2024-05-23", "Buddha Purnima", "gazetted"), ("2024-06-17", "Bakrid / Id-ul-Zuha", "gazetted"), ("2024-07-17", "Muharram", "gazetted"), ("2024-08-15", "Independence Day", "gazetted"),
    ("2024-08-26", "Janmashtami (Vaishnava)", "gazetted"), ("2024-09-16", "Milad-un-Nabi / Id-e-Milad", "gazetted")], columns=["date", "name", "source"])
if args.holiday_calendar:
    calendar = pd.read_csv(args.holiday_calendar)
    if not {"date", "name"}.issubset(calendar.columns):
        raise ValueError("holiday calendar must contain date and name columns")
    if "source" not in calendar:
        calendar["source"] = args.holiday_calendar.name
    hol = calendar[["date", "name", "source"]].copy()
hol["date"] = pd.to_datetime(hol.date, format="%Y-%m-%d")
if hol["date"].isna().any() or hol["date"].duplicated().any():
    raise ValueError("holiday calendar must have one valid row per date")
hol["weekday"] = hol.date.dt.day_name()
hol = hol.join(ratio_day.round(2).add_prefix("ratio_"), on="date")
hol["dip_seen_in_data"] = hol[["ratio_commercial", "ratio_industrial"]].min(axis=1) < 0.85; hol["mask_for_features"] = True
print(hol.drop(columns="source").to_string(index=False))
dev = ((ratio_day < 0.85) | (ratio_day > 1.15)).any(axis=1)
unexpl = ratio_day[dev & ~ratio_day.index.isin(hol.date)].round(2); unexpl.insert(0, "weekday", unexpl.index.day_name())
print("\ndays that deviate by more than 15% and are NOT in the holiday table (not masked; ask the trainer):"); print(unexpl.to_string())
log("holidays", "dates in holiday table", len(hol), f"| dip visible: {int(hol.dip_seen_in_data.sum())}"); log("holidays", "unexplained dip days (not masked)", len(unexpl))

# %%
mi, hi = np.nonzero(~np.isnan(Mf))
readings = pd.DataFrame({"meter_id": pd.Categorical.from_codes(mi, categories=mids), "ts_start": SLOT0 + pd.to_timedelta(hi, unit="h"),
                         "kwh": Mf[mi, hi], "is_estimated": Esrc[mi, hi] | interp[mi, hi]})
print(readings.shape, "| is_estimated:", int(readings.is_estimated.sum()), f"({readings.is_estimated.mean():.2%}) = source E {int(Esrc[mi, hi].sum()):,} + interpolated {int(interp.sum()):,}")
rem = np.isnan(Mf); gl = []
for r in range(n_m):
    if not rem[r].any(): continue
    for s, e in runs(rem[r]):
        if s > 0 and e < H:
            gl.append((mids[r], SLOT0 + pd.Timedelta(hours=int(s)), SLOT0 + pd.Timedelta(hours=int(e - 1)), int(e - s), "feeder_wide" if miss_cnt[fcode[r], s] >= OUTAGE_MISSING_METERS else "single_meter"))
gap_log = pd.DataFrame(gl, columns=["meter_id", "first_missing_ts", "last_missing_ts", "hours", "scope"]).sort_values("hours", ascending=False).reset_index(drop=True)
log("meter_readings", f"holes longer than {MAX_INTERP_HOURS} h left empty (gap log)", len(gap_log), str(gap_log.scope.value_counts().to_dict()))
obs = present; last_obs = H - 1 - obs[:, ::-1].argmax(1); silent = ((H - 1 - last_obs) / 24) >= SILENT_DAYS
print("meters that stop reporting (kept as they are):", [(mids[i], str((SLOT0 + pd.Timedelta(hours=int(last_obs[i]))).tz_convert(IST).date())) for i in np.where(silent)[0]])
gap_log.head(6)

# %%
cl = pd.read_csv(STD / "clean_load.csv"); cl_ts = pd.to_datetime(cl.ts_start, utc=True, format="%Y-%m-%dT%H:%M:%SZ")
f_code = pd.Categorical(cl.feeder_id, categories=feeder_ids).codes; assert (f_code >= 0).all()
cl_slot = ist_slot(cl_ts); assert (cl_slot == cl_ts).all(), "feeder load has off-the-hour readings"
SL0 = cl_slot.min(); HL = int((cl_slot.max() - SL0).total_seconds() // 3600) + 1; li = ((cl_slot - SL0).dt.total_seconds() // 3600).astype(int).to_numpy()
ML = np.full((len(feeder_ids), HL), np.nan); ML[f_code, li] = cl.load_kw.to_numpy()
MLf, interpL = fill_short_gaps(ML, MAX_INTERP_HOURS)
log("feeder_load", "rows read from the standard cleaning", len(cl)); log("feeder_load", "hours interpolated, is_estimated = true", interpL.sum()); log("feeder_load", "holes left empty", int(np.isnan(MLf).sum()))
fi, ti = np.nonzero(~np.isnan(MLf))
clean_load = pd.DataFrame({"feeder_id": pd.Categorical.from_codes(fi, categories=feeder_ids), "ts_start": SL0 + pd.to_timedelta(ti, unit="h"), "load_kw": MLf[fi, ti], "is_estimated": interpL[fi, ti]})
print(clean_load.shape, "| first slot", SL0.tz_convert(IST), "| last slot", (SL0 + pd.Timedelta(hours=HL - 1)).tz_convert(IST))

# %%
wx = pd.read_csv(STD / "clean_weather.csv"); wx_ts = pd.to_datetime(wx.ts_start, utc=True, format="%Y-%m-%dT%H:%M:%SZ"); wx["row_number"] = np.arange(1, len(wx) + 1)
wx["slot"] = ist_slot(wx_ts); NW = len(wx)
log("weather", "rows read from the standard cleaning", NW)
wstat = np.zeros(NW, dtype=np.int8); WREASONS = {1: "duplicate", 2: "implausible_temperature_or_humidity"}
dup = wx.duplicated(["zone", "slot"], keep="last").to_numpy(); wstat[dup] = 1; log("weather", "A3: duplicates removed (keep last)", dup.sum())
bad = (wstat == 0) & (~wx.temp_c.between(TEMP_MIN_C, TEMP_MAX_C) | ~wx.humidity_pct.between(0, 100)).to_numpy(); wstat[bad] = 2
log("weather", f"A3: implausible values (outside {TEMP_MIN_C}-{TEMP_MAX_C} C or 0-100 %) quarantined", bad.sum())
zones = sorted(wx.zone.unique()); zc = pd.Categorical(wx.zone, categories=zones).codes; kw_ = wstat == 0
SW0 = wx.slot[kw_].min(); HW = int((wx.slot[kw_].max() - SW0).total_seconds() // 3600) + 1; wi = ((wx.slot - SW0).dt.total_seconds() // 3600).astype(int).to_numpy()
MT = np.full((len(zones), HW), np.nan); MH = MT.copy(); MT[zc[kw_], wi[kw_]] = wx.temp_c.to_numpy()[kw_]; MH[zc[kw_], wi[kw_]] = wx.humidity_pct.to_numpy()[kw_]
MTf, intT = fill_short_gaps(MT, MAX_INTERP_HOURS); MHf, _ = fill_short_gaps(MH, MAX_INTERP_HOURS)
log("weather", "hours interpolated, is_estimated = true", intT.sum()); log("weather", "holes left empty", int(np.isnan(MTf).sum()))
zi, ti = np.nonzero(~np.isnan(MTf) & ~np.isnan(MHf))
weather = pd.DataFrame({"zone": pd.Categorical.from_codes(zi, categories=zones), "ts_start": SW0 + pd.to_timedelta(ti, unit="h"), "temp_c": MTf[zi, ti], "humidity_pct": MHf[zi, ti], "is_estimated": intT[zi, ti]})
print(weather.shape, "| first slot", SW0.tz_convert(IST), "| last slot", (SW0 + pd.Timedelta(hours=HW - 1)).tz_convert(IST))

# %%
il = pd.read_csv(one("inspections.csv*"), dtype=str); il["meter_id"] = il.meter_id.str.strip().str.upper()
assert il.meter_id.isin(meters.meter_id).all() and not il.inspection_id.duplicated().any()
il["ts"] = pd.to_datetime(il.inspected_on).dt.tz_localize(IST).dt.tz_convert("UTC")
inspection_labels = il[["inspection_id", "meter_id", "outcome", "inspector", "inspected_on", "ts"]]
log("inspections", "labels", len(il), str(il.outcome.value_counts().to_dict()))
inspection_labels.head(3)

# %%
# ---- structural checks ----
assert readings.meter_id.isin(meters.meter_id).all(), "unknown meter in prepared readings"
assert not readings.duplicated(["meter_id", "ts_start"]).any(), "duplicate (meter, hour)"
assert (readings.ts_start.dt.tz_convert(IST).dt.minute == 0).all(), "a slot is not on an IST hour"
assert readings.kwh.notna().all() and (readings.kwh >= 0).all()
assert kept.sum() + interp.sum() == len(readings), "reconciliation failed"
assert not clean_load.duplicated(["feeder_id", "ts_start"]).any() and (clean_load.load_kw >= 0).all() and (clean_load.ts_start.dt.tz_convert(IST).dt.minute == 0).all()
assert not weather.duplicated(["zone", "ts_start"]).any() and weather.temp_c.between(TEMP_MIN_C, TEMP_MAX_C).all()
print("all structural checks passed | std rows", N, "=", int(kept.sum()), "kept +", int((status > 0).sum()), "set aside; final rows", len(readings), "= kept + interpolated")

# ---- quarantine (same four columns as the team page) ----
qm = np.where(status > 0)[0]
q = [rows_from_csv(STD / "clean_meter_readings.csv.gz", qm + 1, pd.Series(status[qm]).map(REASONS).to_numpy()),
     rows_from_csv(STD / "clean_weather.csv", wx.row_number.to_numpy()[wstat > 0], pd.Series(wstat[wstat > 0]).map(WREASONS).to_numpy())]
quarantine = pd.concat(q, ignore_index=True)
print(quarantine.groupby(["source_file", "reason"]).size().to_string())
assert len(quarantine) == int((status > 0).sum() + (wstat > 0).sum())

# %%
# ---- compare with what the EDA predicted (soft check) ----
pd.DataFrame([
    ("empty values still blank after duplicates were removed (3,817 in the raw files)", 3806, int((status == 2).sum())),
    ("spikes missed by the 1.5x sanctioned limit", 22, int((status == 3).sum())),
    ("readings colliding in one slot after hour alignment", 0, int((status == 1).sum())),
    ("feeder-wide events (3 missing days + 20 outages)", 23, len(outage_mask)),
    ("feeder-hours masked", 130, int(outage_mask.n_hours.sum())),
    ("weather duplicates", 180, int(dup.sum())), ("weather implausible values", 30, int(bad.sum())),
    ("slots per meter", 6576, H)], columns=["item", "EDA expected", "this run"])

# %%
fmt = dict(date_format="%Y-%m-%dT%H:%M:%SZ")
def save(df, name, **kw):
    p = OUT / name; df.to_csv(p, index=False, **kw); print(f"{name:28s} {len(df):>10,} rows  {os.path.getsize(p) / 1e6:6.1f} MB")
save(readings, "clean_meter_readings.csv.gz", compression="gzip", float_format="%.6f", **fmt)
save(clean_load, "clean_load.csv", float_format="%.3f", **fmt); save(weather, "clean_weather.csv", float_format="%.3f", **fmt)
save(quarantine, "quarantine.csv"); save(gap_log, "gap_log.csv", **fmt); save(outage_mask, "feeder_outage_mask.csv", **fmt)
save(hol, "holidays.csv", date_format="%Y-%m-%d"); save(meter_reference, "meter_reference.csv", float_format="%.6f")
save(inspection_labels, "inspection_labels.csv", **fmt)
dq = pd.DataFrame(DQ, columns=["table", "rule", "rows", "detail"]); save(dq, "data_quality_report.csv")

# %%
# ---- A6: what the feature pipeline should read ----
for_features = readings[~readings.is_estimated]
print("meter_readings rows:", len(readings), "| with is_estimated = false (use for features):", len(for_features), f"| excluded: {len(readings) - len(for_features):,} ({1 - len(for_features) / len(readings):.2%})")
print("also skip: feeder-wide event hours (feeder_outage_mask.csv) and holidays with mask_for_features (holidays.csv)")
dq
