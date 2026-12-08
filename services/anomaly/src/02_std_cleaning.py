# %%
import argparse
import os, gc, warnings
from pathlib import Path
import numpy as np, pandas as pd
from config import PROCESSED_DIR, RAW_DIR
from monthly_readings import install_month
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 80)

parser = argparse.ArgumentParser(description="Standardize raw anomaly data.")
parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR / "std")
parser.add_argument("--meter-file", type=Path, help="One raw meter shard to standardize independently")
parser.add_argument("--month", help="IST month (YYYY-MM) of the supplied meter file")
args = parser.parse_args()
if bool(args.meter_file) != bool(args.month):
    parser.error("--meter-file and --month must be supplied together")
RAW, OUT = args.raw_dir, args.output_dir
OUT.mkdir(parents=True, exist_ok=True)
print("raw files:", sorted(p.name for p in RAW.iterdir()))

def one(pattern):
    hits = sorted(p for p in RAW.glob(pattern) if p.is_file())
    assert hits, f"no file matches {pattern} in data/raw"
    return hits[0]

# ---------------- the two modified limits (rule S10) ----------------
METER_LIMIT_X_SANCTIONED = 1.5     # team page: 1.0
FEEDER_LIMIT = "rated_kw"          # team page: 1000 kW
TEAM_METER_X = 1.0; TEAM_FEEDER_KW = 1000     # only used to print the comparison with the team page
IST = "Asia/Kolkata"

# %%
def to_utc(series, local_tz="Asia/Kolkata"):
    # Convert a column of mixed-format timestamps to UTC.  (verbatim from docs/data-rules.md)
    s = series.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    iso = s.str.contains("T")
    out[iso] = pd.to_datetime(s[iso], utc=True, format="ISO8601", errors="coerce")
    dmy = s.str.contains("/")
    out[dmy] = (pd.to_datetime(s[dmy], format="%d/%m/%Y %H:%M", errors="coerce").dt.tz_localize(local_tz).dt.tz_convert("UTC"))
    plain = ~iso & ~dmy
    out[plain] = (pd.to_datetime(s[plain], errors="coerce").dt.tz_localize(local_tz).dt.tz_convert("UTC"))
    return out

def to_utc_fast(s):
    # same result as to_utc(s); returns naive datetime64[ns] holding UTC instants
    s = s.astype(str).str.strip()
    u = pd.Series(pd.unique(s)); parsed = to_utc(u)
    assert parsed.notna().all(), "unparsed timestamp"
    codes = pd.Index(u).get_indexer(s)
    utc = pd.Series(parsed.array.take(codes)).dt.tz_convert("UTC").dt.tz_localize(None)
    return utc.to_numpy("datetime64[ns]")

def raw_rows(files, fidx, rown, reasons):
    # rebuild the original text of quarantined rows (source file, row number, reason, raw_row)
    out = []
    for k, f in enumerate(files):
        m = fidx == k
        if not m.any(): continue
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        sub = d.iloc[rown[m] - 1]
        out.append(pd.DataFrame({"source_file": f.name, "row_number": rown[m], "reason": reasons[m], "raw_row": sub.apply(",".join, axis=1).values}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["source_file", "row_number", "reason", "raw_row"])

DQ = []
def log(table, rule, rows, detail=""):
    DQ.append((table, rule, int(rows), detail)); print(f"[{table}] {rule}: {int(rows):,} {detail}")

# %%
meters = pd.read_csv(one("meters.csv*")); feeders = pd.read_csv(one("feeders.csv*"))
mids = sorted(meters.meter_id); mcode_of = {m: i for i, m in enumerate(mids)}; n_m = len(mids)
sanc = meters.set_index("meter_id").loc[mids].sanctioned_kw.to_numpy()
files = [args.meter_file] if args.meter_file else sorted(
    p for p in (RAW / "meter_readings").rglob("*.csv*") if p.is_file()
)
print(len(files), "monthly files:", files[0].name, "...", files[-1].name)

raw_ids = set(); A = {k: [] for k in ["fidx", "rown", "m", "ts", "val", "unit", "E"]}
for k, f in enumerate(files):
    d = pd.read_csv(f, dtype=str)
    raw_ids.update(d.meter_id.unique())
    A["fidx"].append(np.full(len(d), k, dtype=np.int8)); A["rown"].append(np.arange(1, len(d) + 1, dtype=np.int32))
    A["m"].append(d.meter_id.str.strip().str.upper().map(mcode_of).to_numpy(dtype="float64"))      # S4
    A["ts"].append(to_utc_fast(d.reading_ts))                                                      # S2
    A["val"].append(pd.to_numeric(d.value, errors="coerce").to_numpy())
    A["unit"].append(d.unit.to_numpy(dtype=object)); A["E"].append((d.quality == "E").to_numpy())
fidx, rown, mc, ts, val, unit, E_src = [np.concatenate(A[k]) for k in ["fidx", "rown", "m", "ts", "val", "unit", "E"]]; del A
N = len(mc); assert not np.isnan(mc).any(), "a meter ID is not in meters.csv"; mc = mc.astype("int16")
ts_i = ts.astype("int64")
log("meter_readings", "raw rows read", N, f"from {len(files)} files")
log("meter_readings", "distinct raw meter IDs -> after strip+upper", len(raw_ids), f"-> {len(np.unique(mc))} (all in meters.csv)")
print("first instant:", pd.Timestamp(ts.min(), tz="UTC"), "=", pd.Timestamp(ts.min(), tz="UTC").tz_convert(IST), "| last:", pd.Timestamp(ts.max(), tz="UTC").tz_convert(IST))

# %%
# S3 units: the unit is a property of the meter. Check that, then convert.
wh_row = (unit == "Wh"); assert set(np.unique(unit)) <= {"kWh", "Wh"}, "unknown unit"
u_per_meter = pd.Series(wh_row).groupby(mc).nunique(); assert (u_per_meter == 1).all(), "a meter mixes Wh and kWh"
kwh = np.where(wh_row, val / 1000.0, val)
log("meter_readings", "rows in Wh (divided by 1000)", wh_row.sum(), f"| meters in Wh: {int(pd.Series(wh_row).groupby(mc).first().sum())}")
log("meter_readings", "rows with quality E (kept, is_estimated = True)", E_src.sum())
log("meter_readings", "empty values (kept empty, never zero)", np.isnan(val).sum())

# %%
status = np.zeros(N, dtype=np.int8); REASONS = {1: "duplicate", 2: "negative_value", 3: "above_limit"}
raw_neg = int((kwh < 0).sum()); raw_big_team = int((kwh > TEAM_METER_X * sanc[mc]).sum()); raw_big_used = int((kwh > METER_LIMIT_X_SANCTIONED * sanc[mc]).sum())

gorder = np.arange(N)                                           # file order (files are sorted by month)
order = np.lexsort((gorder, ts_i, mc))
s_m, s_t = mc[order], ts_i[order]
is_last = np.ones(N, bool); is_last[:-1] = (s_m[:-1] != s_m[1:]) | (s_t[:-1] != s_t[1:])
dups = order[~is_last]; status[dups] = 1
log("meter_readings", "duplicate rows removed (older copy; keep last)", len(dups))
# how often did "keep last" keep an empty row while the removed copy had a value?
grp_end = np.where(is_last)[0]; gid = np.concatenate(([0], np.cumsum(is_last[:-1]))); twin = order[grp_end[gid[np.where(~is_last)[0]]]]
kept_empty_with_valued_twin = int((np.isnan(val[twin]) & ~np.isnan(val[dups])).sum())
print("duplicate pairs where the kept (last) copy is empty but the removed copy had a value:", kept_empty_with_valued_twin)

m_neg = (status == 0) & (kwh < 0); status[m_neg] = 2
log("meter_readings", "negative values set aside", m_neg.sum(), f"(raw rows with a negative value: {raw_neg})")
m_big = (status == 0) & (kwh > METER_LIMIT_X_SANCTIONED * sanc[mc]); status[m_big] = 3
log("meter_readings", f"above_limit ({METER_LIMIT_X_SANCTIONED} x sanctioned_kw) set aside", m_big.sum(), f"(raw rows above that limit: {raw_big_used}; above the team page's 1.0 x: {raw_big_team})")
print(pd.Series(status).map({0: "kept"} | REASONS).value_counts().to_string())

# %%
# Build the cleaned meter_readings table (contract columns) and the quarantine rows
keep = status == 0
o2 = np.lexsort((ts_i[keep], mc[keep]))
meter_readings = pd.DataFrame({
    "meter_id": pd.Categorical.from_codes(mc[keep][o2], categories=mids),
    "ts_start": pd.to_datetime(ts_i[keep][o2]).tz_localize("UTC"),
    "kwh": kwh[keep][o2],
    "is_estimated": E_src[keep][o2]})
q_read = pd.concat([raw_rows(files, fidx[status == s], rown[status == s], np.full(int((status == s).sum()), REASONS[s], dtype=object)) for s in (1, 2, 3)], ignore_index=True)
assert len(q_read) == int((status > 0).sum())
print(meter_readings.shape, "| empty kwh kept:", int(meter_readings.kwh.isna().sum()), "| is_estimated:", int(meter_readings.is_estimated.sum()))
print("minutes of ts_start in IST:", meter_readings.ts_start.dt.tz_convert(IST).dt.minute.value_counts().sort_index().to_dict())
meter_readings.head(3)

if args.meter_file:
    assert len(meter_readings) + len(q_read) == N, "reconciliation failed (meter readings)"
    month = pd.to_datetime(ts_i, utc=True).tz_convert(IST).strftime("%Y-%m")
    if not (month == args.month).all():
        parser.error("the raw shard contains timestamps outside the supplied IST month")
    q_read.to_csv(OUT / f"{args.month}-quarantine.csv", index=False)
    print(install_month(meter_readings, OUT, args.month))
    raise SystemExit(0)

# %%
fl_path = one("feeder_load_raw.csv*"); fl = pd.read_csv(fl_path, dtype=str)
assert set(fl.unit.unique()) <= {"kW", "MW"}, "unexpected load unit"
f_ids = sorted(feeders.feeder_id); f_code = pd.Categorical(fl.feeder_id.str.strip().str.upper(), categories=f_ids).codes; assert (f_code >= 0).all()
rated = feeders.set_index("feeder_id").loc[f_ids].rated_kw.to_numpy()
fts = to_utc_fast(fl.timestamp).astype("int64"); fkw = pd.to_numeric(fl.load_kw, errors="coerce").to_numpy() * np.where(fl.unit == "MW", 1000, 1)
n_f = len(fl); fstatus = np.zeros(n_f, dtype=np.int8); FREASONS = {1: "duplicate", 2: "negative_value", 3: "above_limit"}
log("feeder_load", "raw rows read", n_f, f"| MW rows converted x1000: {int((fl.unit == 'MW').sum()):,} | empty: {int(np.isnan(fkw).sum())}")
raw_neg_f = int((fkw < 0).sum()); raw_big_team_f = int((fkw > TEAM_FEEDER_KW).sum()); raw_big_used_f = int((fkw > rated[f_code]).sum())

fo = np.lexsort((np.arange(n_f), fts, f_code)); fl_last = np.ones(n_f, bool)
fl_last[:-1] = (f_code[fo][:-1] != f_code[fo][1:]) | (fts[fo][:-1] != fts[fo][1:]); fstatus[fo[~fl_last]] = 1
log("feeder_load", "duplicate rows removed (older copy; keep last)", int((~fl_last).sum()))
m = (fstatus == 0) & (fkw < 0); fstatus[m] = 2; log("feeder_load", "negative values set aside", m.sum(), f"(raw rows with a negative value: {raw_neg_f})")
m = (fstatus == 0) & (fkw > rated[f_code]); fstatus[m] = 3
log("feeder_load", "above_limit (above the feeder's rated_kw) set aside", m.sum(), f"(raw rows above rated_kw: {raw_big_used_f}; above the team page's 1,000 kW: {raw_big_team_f})")
print("highest load kept, as a share of rated_kw:", round(float(np.nanmax(np.where(fstatus == 0, fkw / rated[f_code], np.nan))), 2))

k = fstatus == 0; o3 = np.lexsort((fts[k], f_code[k]))
clean_load = pd.DataFrame({"feeder_id": pd.Categorical.from_codes(f_code[k][o3], categories=f_ids), "ts_start": pd.to_datetime(fts[k][o3]).tz_localize("UTC"),
                           "load_kw": fkw[k][o3], "is_estimated": False})
q_load = pd.concat([raw_rows([fl_path], np.zeros(int((fstatus == s).sum()), dtype=int), (np.where(fstatus == s)[0] + 1).astype(int), np.full(int((fstatus == s).sum()), FREASONS[s], dtype=object)) for s in (1, 2, 3)], ignore_index=True)
print(clean_load.shape, "| minutes of ts_start in IST:", clean_load.ts_start.dt.tz_convert(IST).dt.minute.value_counts().to_dict())

# %%
wx_path = one("weather_raw.csv*"); wx = pd.read_csv(wx_path, dtype=str)
assert set(wx.unit.unique()) <= {"C", "F"}, "unexpected temperature unit"
t_raw = pd.to_numeric(wx.temp, errors="coerce")
weather = pd.DataFrame({"zone": wx.zone.str.strip().str.upper(), "ts_start": pd.to_datetime(to_utc_fast(wx.timestamp)).tz_localize("UTC"),
                        "temp_c": np.where(wx.unit == "F", (t_raw - 32) * 5 / 9, t_raw), "humidity_pct": pd.to_numeric(wx.humidity_pct, errors="coerce")})
weather = weather.sort_values(["zone", "ts_start"], kind="stable").reset_index(drop=True)
log("weather", "raw rows read", len(wx), f"| Fahrenheit rows converted: {int((wx.unit == 'F').sum()):,} | zones: {sorted(weather.zone.unique())}")
print(weather.shape, "| first:", weather.ts_start.min().tz_convert(IST), "| last:", weather.ts_start.max().tz_convert(IST))

# %%
# ---- structural checks ----
assert meter_readings.meter_id.isin(meters.meter_id).all(), "unknown meter in standardized readings"
assert not meter_readings.duplicated(["meter_id", "ts_start"]).any(), "duplicate (meter, instant)"
assert (meter_readings.kwh.dropna() >= 0).all()
chk = keep & ~np.isnan(kwh); assert (kwh[chk] <= METER_LIMIT_X_SANCTIONED * sanc[mc[chk]]).all(), "a kept reading is above the limit"
assert len(meter_readings) + len(q_read) == N, "reconciliation failed (meter readings)"
assert not clean_load.duplicated(["feeder_id", "ts_start"]).any() and (clean_load.load_kw >= 0).all()
assert len(clean_load) + len(q_load) == n_f, "reconciliation failed (feeder load)"
print("all structural checks passed | meter rows:", N, "=", len(meter_readings), "kept +", len(q_read), "set aside | feeder rows:", n_f, "=", len(clean_load), "kept +", len(q_load), "set aside")

# ---- compare with docs/data-rules.md (raw-row counts) ----
cmp_ = pd.DataFrame([
    ("meter readings: empty value", 3817, int(np.isnan(val).sum())),
    ("meter readings: duplicate extra copies", 11633, len(dups)),
    ("meter readings: negative value (raw rows)", 765, raw_neg),
    ("meter readings: above 1.0 x sanctioned_kw (raw rows; the page's rule)", 2085, raw_big_team),
    ("meter readings: above 1.5 x sanctioned_kw (raw rows; the rule used here)", None, raw_big_used),
    ("meter readings: rows in Wh", 195324, int(wh_row.sum())),
    ("meter readings: quality E", 19606, int(E_src.sum())),
    ("meter readings: distinct raw IDs", 1798, len(raw_ids)),
    ("feeder load: duplicates", 546, int((~fl_last).sum())),
    ("feeder load: negative value (raw rows)", 90, raw_neg_f),
    ("feeder load: above 1,000 kW (raw rows; the page's rule)", 92, raw_big_team_f),
    ("feeder load: above rated_kw (raw rows; the rule used here)", None, raw_big_used_f),
    ("feeder load: rows in MW", 4315, int((fl.unit == "MW").sum())),
    ("weather: rows in Fahrenheit", 2168, int((wx.unit == "F").sum()))], columns=["item", "team page", "this run"])
cmp_

# %%
fmt = dict(date_format="%Y-%m-%dT%H:%M:%SZ")
def save(df, name, **kw):
    p = OUT / name; df.to_csv(p, index=False, **kw); print(f"{name:28s} {len(df):>10,} rows  {os.path.getsize(p) / 1e6:6.1f} MB")
quarantine = pd.concat([q_read, q_load], ignore_index=True)
print(quarantine.groupby("reason").size().to_dict())
save(meter_readings, "clean_meter_readings.csv.gz", compression="gzip", float_format="%.6f", **fmt)
save(clean_load, "clean_load.csv", float_format="%.3f", **fmt)
save(weather, "clean_weather.csv", float_format="%.3f", **fmt)
save(quarantine, "quarantine.csv")
dq = pd.DataFrame(DQ, columns=["table", "rule", "rows", "detail"]); save(dq, "data_quality_report.csv")
quarantine.groupby("reason").size().rename("rows").to_frame().join(quarantine.assign(file=quarantine.source_file.str.replace(r"_\d{4}-\d{2}", "", regex=True)).groupby(["reason", "file"]).size().unstack(fill_value=0))
