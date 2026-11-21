"""Reader tests on SMALL SYNTHETIC fixtures in tests/ingest/fixtures/ (made up; never client data).
PROPRIETARY (Blake Jones). CPU only: CUDA_VISIBLE_DEVICES is cleared before anything is imported.
Covers: LAS with DLM=TAB + repeated names + text DATE/TIME; wrapped LAS; LAS whose rows do not match ~C;
surface 'Time' LAS (depth first with repeats, numeric yymmdd/hhmmss); depth LAS with no clock (index mode);
.dat with a header block; CSV with a title line + header block (+ units row); 'key,value' record CSV;
SQL dumps with COPY blocks and with INSERTs; missing readings stay missing (never zero); engine runs on results.
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
from network_engine.viewer import ingest  # noqa: E402
from network_engine.kernel import run  # noqa: E402
from network_engine.kernel.io import load_npz, load_spec  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""))
    if not ok:
        fails.append(name)


def f(name):
    return os.path.join(FIX, name)


def nan_at(a, idx):
    return all(np.isnan(a[i]) for i in idx)


DAY = 86400.0

# ---- LAS, DLM=TAB, repeated names, text cells with spaces, text DATE + TIME across midnight
meta, cols, bad = ingest.read_las(f("las_tab_dupes.las"))
names = [c["name"] for c in meta["curves"]]
check("las tab: split on TAB as declared", meta["split"] == "TAB" and bad == 0, meta["split"])
check("las tab: repeated names made unique", names == ["Hole", "DATE", "TIME", "Flow", "Flow_2", "Note", "Mud"], names)
check("las tab: text column kept, spaces intact", cols["Note"].dtype == object and cols["Note"][0] == "on bottom")
check("las tab: NULL is missing (numeric)", nan_at(cols["Flow"], [1]) and nan_at(cols["Flow_2"], [2]) and nan_at(cols["Mud"], [1]))
check("las tab: a real 0.0 stays 0.0", cols["Flow"][3] == 0.0)
check("las tab: NULL / empty is missing (text)", cols["Note"][2] == "" and cols["Note"][4] == "")
ck = ingest.find_clock(cols, {c["name"]: c["unit"] for c in meta["curves"]}, "Hole")
d = np.diff(ck["seconds"]) if ck else None
check("las tab: clock from DATE + TIME text", ck is not None and ck["source"] == ["DATE", "TIME"] and np.allclose(d, 1.0), ck and ck["kind"])

# ---- wrapped LAS
meta, cols, bad = ingest.read_las(f("las_wrapped.las"))
check("las wrapped: 3 rows x 5 curves", len(cols["DEPT"]) == 3 and list(cols) == ["DEPT", "A", "B", "C", "D"], str(len(cols["DEPT"])))
check("las wrapped: values in place, NULL missing", cols["C"][1] == 31 and nan_at(cols["D"], [0]) and nan_at(cols["B"], [2]))

# ---- LAS whose data rows do not match ~C: skipped, counted, reported as unsure
meta, cols, bad = ingest.read_las(f("las_mismatch.las"))
check("las mismatch: 2 bad rows skipped", bad == 2 and list(cols["DEPT"]) == [1.0, 3.0, 4.0, 6.0], f"bad={bad}")
check("las mismatch: reported as unsure", any("did not have 3 columns" in u for u in meta["uncertain"]), str(meta["uncertain"]))
check("las mismatch: NULL missing", nan_at(cols["ROP"], [1]))

# ---- surface 'Time' LAS: DEPT first with repeats; numeric yymmdd + hhmmss
meta, cols, bad = ingest.read_las(f("las_surface_time.las"))
units = {c["name"]: c["unit"] for c in meta["curves"]}
ck = ingest.find_clock(cols, units, "DEPT")
s = ck["seconds"] - ck["seconds"][0]
check("time las: clock from numeric DATE + TIME", ck["source"] == ["DATE", "TIME"] and list(s) == [0, 1, 2, 2, 3, 5], str(list(s)))
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("las_surface_time.las"), tmp)
    z = load_npz(os.path.join(tmp, "data.npz"))
    check("time las: auto picks time axis", r["axis"] == "time" and r["run_with"] == "--preset clock_default", r["axis_reason"])
    check("time las: repeated second dropped, DEPT kept as channel",
          r["rows_used"] == 5 and r["rows_dropped"] == 1 and "DEPT" in r["channels"] and "DATE" not in r["channels"])
    check("time las: t from clock", list(z["data"]["t"]) == [0, 1, 2, 3, 5], str(list(z["data"]["t"])))
    check("time las: NULL stays missing after prepare", nan_at(z["data"]["HKLD"], [3]) and nan_at(z["data"]["SPP"], [1]))
    res = run(load_npz(os.path.join(tmp, "data.npz")), load_spec(os.path.join(tmp, "spec.json")), "clock_default")
    check("time las: engine runs", res is not None)

# ---- depth LAS with no clock -> index mode, said so
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("las_depth_no_time.las"), tmp)
    check("no-time las: index mode, reason given", r["axis"] == "index" and r["clock"] is None and r["axis_reason"] == "no clock found in the file", r["axis_reason"])
    check("no-time las: repeats dropped", r["rows_used"] == 3 and r["rows_dropped"] == 3)
    res = run(load_npz(os.path.join(tmp, "data.npz")), load_spec(os.path.join(tmp, "spec.json")), "index_default")
    check("no-time las: engine runs (index_default)", res is not None)
    r = ingest.prepare(f("las_surface_time.las"), tmp, axis="index")
    check("forced --axis index on a time file", r["axis"] == "index" and r["axis_reason"] == "requested --axis index")

# ---- .dat with a header block before one number per line
meta, cols, bad = ingest.read_delimited(f("dat_header_block.dat"))
a = cols[list(cols)[0]]
check(".dat: header block detected (8 lines + blank)", meta["layout"]["data_start_line"] == 9 and meta["header"] is False, str(meta["layout"]))
check(".dat: 6 readings, in order", len(a) == 6 and a[0] == 1.5 and a[2] == -0.5)
check(".dat: header-block labels only (no values)", "Start Time" in meta["header_keys"] and "SSN" in meta["header_keys"]
      and not any("2026" in k for k in meta["header_keys"]), str(meta["header_keys"]))
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("dat_header_block.dat"), tmp)
    check(".dat: no clock -> row order, single column is a channel (nothing dropped)", r["axis"] == "index" and r["rows_used"] == 6 and r["rows_dropped"] == 0, str(r["rows_used"]))
    sp = load_spec(os.path.join(tmp, "spec.json"))
    check(".dat: row-number guide declared as the index, noted", sp["selected_indices"][0]["channel"] == "row_number"
          and any("row number" in n for n in r["reader_notes"]) and "row_number" not in sp["relations"][0]["channels"])
    res = run(load_npz(os.path.join(tmp, "data.npz")), sp, "index_default")
    check(".dat: engine runs (index_default, row-number guide)", res is not None)
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("csv_clock_jump_forward.csv"), tmp)
    d = load_npz(os.path.join(tmp, "data.npz"))["data"]
    check("clock set forward by years: later stretch used, reported", r["rows_used"] == 6 and r["rows_dropped"] == 2
          and float(d["t"][-1]) == 300.0 and nan_at(d["VOLT"], [2]) and any("jumps forward" in u for u in r["unsure"]), str(r["unsure"]))
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("csv_constant.csv"), tmp)
    sp = load_spec(os.path.join(tmp, "spec.json"))
    fl = [c for c in sp["streams"][0]["channels"] if c["name"] == "FLAG"][0]
    check("constant channel: no lo/hi declared, said so", "lo" not in fl and "constant" in fl.get("description", "")
          and sp["relations"][0]["channels"] == ["VOLT"], str(fl))
    res = run(load_npz(os.path.join(tmp, "data.npz")), sp, "clock_default")
    check("constant channel: engine runs", res is not None)

# ---- CSV: title line + key: value lines + header + units row; empty cells missing; M/D/Y times
meta, cols, bad = ingest.read_delimited(f("csv_title_units.csv"))
check("csv units: header + units row found", meta["layout"]["header_line"] == 4 and meta["layout"]["units_line"] == 5, str(meta["layout"]))
check("csv units: names and units", list(cols) == ["Time", "Inclination", "Azimuth", "Temperature"]
      and [c["unit"] for c in meta["curves"]][1:] == ["deg", "deg", "C"])
check("csv units: empty cells are missing, 0.0 stays", nan_at(cols["Azimuth"], [1]) and nan_at(cols["Temperature"], [2]) and cols["Inclination"][3] == 0.0)
ck = ingest.find_clock(cols, {}, None)
check("csv units: clock from text Time (month first, sure since day 31)", ck and np.allclose(np.diff(ck["seconds"]), 5) and not ck["notes"], str(ck and ck["notes"]))
meta, cols, bad = ingest.read_delimited(f("csv_title_noun.csv"))
check("csv no units: header is the line right before data", meta["layout"]["header_line"] == 2 and meta["layout"]["units_line"] is None and len(cols["Pulse"]) == 6)
ck = ingest.find_clock(cols, {}, None)
check("csv no units: day/month order reported as unsure", ck and any("UNSURE" in n for n in ck["notes"]))
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("csv_title_units.csv"), tmp)
    check("csv: prepare uses the time axis", r["axis"] == "time" and r["channels"] == ["Inclination", "Azimuth", "Temperature"])
    res = run(load_npz(os.path.join(tmp, "data.npz")), load_spec(os.path.join(tmp, "spec.json")), "clock_default")
    check("csv: engine runs", res is not None)

# ---- 'key,value' record list
meta, cols, bad = ingest.read_delimited(f("csv_records.csv"))
check("records: pivoted into columns", meta.get("records") and list(cols) == ["RTC_TIME", "VOLT", "TEMP"] and len(cols["VOLT"]) == 4)
check("records: absent key is missing", nan_at(cols["TEMP"], [2]) and cols["TEMP"][3] == 31.5)
check("records: 'key: value' header lines are not records", meta["layout"]["data_start_line"] == 4
      and meta["header_keys"] == ["Tool", "Operator", "Job", "Comments"], str(meta["layout"]) + str(meta["header_keys"]))
check("records: a key repeated inside a record is reported", cols["VOLT"][3] == 12.2
      and any("twice inside one record" in u for u in meta["uncertain"]), str(meta["uncertain"]))

# ---- SQL dump with COPY blocks (read as text; no server)
tabs, create = ingest.read_sql_dump(f("dump_copy.sql"))
check("sql copy: tables found", set(tabs) == {"public.T0001", "public.timedata", "public.witsidcfg"}, str(sorted(tabs)))
check("sql copy: CREATE columns read", [c["name"] for c in create["public.T0001"]] == ["id", "timedate", "depth", "value", "hide"])
curves, cols, notes, bad = ingest._sql_table(tabs["public.T0001"])
check("sql copy: \\N is missing", nan_at(cols["value"], [1]) and cols["value"][2] == 2.5)
check("sql copy: escapes decoded", tabs["public.witsidcfg"]["rows"][1][1] == "Synthetic\tB")
curves, cols, notes, bad = ingest._sql_table(tabs["public.timedata"])
check("sql copy: id=value lists spread", set(cols) == {"timedate", "realtime:0001", "realtime:0002"} and nan_at(cols["realtime:0002"], [1])
      and cols["realtime:0002"][2] == 8, str(list(cols)))
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("dump_copy.sql"), tmp, table="timedata")
    check("sql copy: prepare one table on its clock", r["axis"] == "time" and r["rows_used"] == 3)
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("dump_unordered.sql"), tmp, table="T0002")
    d = load_npz(os.path.join(tmp, "data.npz"))["data"]
    check("sql: unordered rows sorted by the clock, repeated stamp dropped", r["rows_used"] == 4 and r["rows_dropped"] == 1
          and list(d["t"]) == [0, 10, 20, 30] and list(d["id"]) == [1, 2, 3, 4] and nan_at(d["value"], [3])
          and any("sorted by the clock" in x for x in r["reader_notes"]), str(r["reader_notes"]))
with tempfile.TemporaryDirectory() as tmp:
    r = ingest.prepare(f("csv_clock_reset.csv"), tmp)
    d = load_npz(os.path.join(tmp, "data.npz"))["data"]
    check("clock that jumps back: longest forward stretch used and reported", r["axis"] == "time" and r["rows_used"] == 6
          and r["rows_dropped"] == 2 and nan_at(d["TEMP"], [1]) and any("jumps back" in u for u in r["unsure"])
          and "UNSURE" in load_spec(os.path.join(tmp, "spec.json"))["description"], str(r["unsure"]) + str(r["rows_used"]))
    r = ingest.prepare_tables(f("dump_copy.sql"), tmp, ["T0001", "timedata"], channels=["value", "realtime:0001"])
    sp = load_spec(os.path.join(tmp, "spec.json"))
    check("sql copy: several tables -> streams on one clock", r["streams"] == 2 and all(s["clock"] == "dump" for s in sp["streams"]))
    res = run(load_npz(os.path.join(tmp, "data.npz")), sp, "clock_default")
    check("sql copy: engine runs on the multi-stream input", res is not None)

# ---- SQL dump with INSERTs
tabs, create = ingest.read_sql_dump(f("dump_insert.sql"))
rows = tabs["readings"]["rows"]
check("sql insert: rows incl. multi-line and column-less INSERT", len(rows) == 3, str(len(rows)))
check("sql insert: quoted comma / parens / '' kept", rows[0][1] == "a, (b)" and rows[1][1] == "it's")
curves, cols, notes, bad = ingest._sql_table(tabs["readings"])
check("sql insert: NULL is missing", nan_at(cols["v2"], [0]) and nan_at(cols["v1"], [2]) and cols["label"][2] == "")

# ---- inventory reports structure only
inv = ingest.inventory(FIX)
check("inventory: every fixture parsed", all("could not parse" not in str(i.get("parsed", "")) for i in inv), str([i["file"] for i in inv if "parsed" in i]))

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}  ({len(fails)} failing)")
sys.exit(1 if fails else 0)
