"""Read measurement files into the engine's input form, and list their structure.

    python -m network_engine.viewer.ingest inventory FOLDER -o inventory.json
    python -m network_engine.viewer.ingest prepare FILE OUT_FOLDER [--channels A,B,..] [--max-channels N]
            [--start-row K] [--max-rows N] [--axis auto|time|index] [--table NAME | --tables A,B,..] [--label TEXT]

Readable formats:
  * LAS 2.0 (.las): wrapped or unwrapped; the DLM line (SPACE / TAB / COMMA) is honoured; the ~Well NULL value
    becomes a missing reading (never zero); repeated curve names are made unique (NAME, NAME_2, ...).
  * Delimited text (.csv .tsv .txt .dat): a block of title / "key: value" lines before the table is detected and
    skipped; a units row under the column names is detected; single-column files and "key,value" record lists are read.
  * SQL dumps (.sql): table definitions, COPY blocks and INSERT statements are read as text. No SQL is run and no
    database server is needed. "id=value,id=value" cells are spread into one column per id.
A clock is looked for in each table: a numeric seconds column, a combined date-time column, a DATE + TIME pair
(text or numeric yymmdd / hhmmss), or a time-of-day column alone. Empty cells, \\N, NULL and the LAS NULL value are
missing readings.

'inventory' reports STRUCTURE ONLY: file names, formats, sizes, channel names and units, row counts and where
readings are missing. It never prints header identity lines or any reading values (for header blocks only the
labels before ':' or '=' are kept).
'prepare' writes OUT_FOLDER/data.npz + spec.json. Declared ranges in spec.json are the OBSERVED minimum and maximum of
each channel in the rows used (not physical limits) - see spec['description'].
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
import zipfile

import numpy as np

SKIP_DIRS = {".git", ".venv", "__pycache__"}
NULL_TEXT = {"", "\\N", "NULL", "null", "NaN", "nan", "N/A", "n/a"}
CHUNK = 5000


# ---------------------------------------------------------------------------- columns
def _to_column(raw, null=None):
    """list of str/None -> float array (missing = NaN), or object array of str (missing = '')."""
    try:
        a = np.array(raw, dtype=float)
    except (ValueError, TypeError):
        a = None
        vals = np.empty(len(raw))
        for i, x in enumerate(raw):
            x = "" if x is None else x.strip()
            if x in NULL_TEXT:
                vals[i] = np.nan
                continue
            try:
                vals[i] = float(x)
            except ValueError:
                break
        else:
            a = vals
        if a is None:
            out = np.array(["" if (x is None or x.strip() in NULL_TEXT) else x.strip() for x in raw], dtype=object)
            if null is not None:
                for i, x in enumerate(out):
                    try:
                        if x and np.isclose(float(x), null):
                            out[i] = ""
                    except ValueError:
                        pass
            return out
    if null is not None and a.size:
        a[np.isclose(a, null)] = np.nan
    return a


def _merge_chunks(chunks):
    if not chunks:
        return np.zeros(0)
    if all(c.dtype != object for c in chunks):
        return np.concatenate(chunks)
    parts = []
    for c in chunks:
        if c.dtype == object:
            parts.append(c)
        else:
            parts.append(np.array(["" if not np.isfinite(v) else repr(float(v)) for v in c], dtype=object))
    return np.concatenate(parts)


class _Columns:
    """Collect rows chunk by chunk and turn them into column arrays (keeps memory low for wide files)."""

    def __init__(self, names, keep=None, null=None):
        self.names, self.null = names, null
        self.sel = [j for j, n in enumerate(names) if keep is None or n in keep]
        self.parts = {names[j]: [] for j in self.sel}
        self.buf, self.n = [], 0

    def add(self, row):
        self.buf.append(row)
        if len(self.buf) >= CHUNK:
            self.flush()

    def flush(self):
        if self.buf:
            for j in self.sel:
                self.parts[self.names[j]].append(_to_column([r[j] for r in self.buf], self.null))
            self.n += len(self.buf)
            self.buf = []

    def result(self):
        self.flush()
        return {n: _merge_chunks(p) for n, p in self.parts.items()}


def _unique_names(names):
    seen, out, renamed = {}, [], []
    for j, n in enumerate(names):
        n = n.strip() or f"col{j}"
        if n in seen:
            seen[n] += 1
            m = f"{n}_{seen[n]}"
            while m in seen:
                seen[n] += 1
                m = f"{n}_{seen[n]}"
            renamed.append([n, m])
            seen[m] = 1
            n = m
        else:
            seen[n] = 1
        out.append(n)
    return out, renamed


def _isnum(s):
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------- LAS 2.0
def _las_header(path):
    meta = {"version": None, "wrap": None, "null": None, "dlm": None, "curves": [], "a_header": [], "renamed": []}
    fh = open(path, "r", encoding="latin-1", errors="replace")
    sec = None
    for line in fh:
        if line.startswith("~"):
            sec = line[1:2].upper()
            if sec == "A":
                meta["a_header"] = line.split()[1:]
                names, meta["renamed"] = _unique_names([c["name"] for c in meta["curves"]])
                for c, n in zip(meta["curves"], names):
                    c["name"] = n
                return meta, fh
            continue
        s = line.strip()
        if not s or s.startswith("#") or "." not in s:
            continue
        key, rest = s.split(".", 1)
        key = key.strip()
        if sec == "V":
            v = rest.split(":", 1)[0].split()
            if key.upper() == "VERS":
                meta["version"] = v[0] if v else None
            elif key.upper() == "WRAP":
                meta["wrap"] = v[0].upper() if v else None
            elif key.upper() == "DLM":
                meta["dlm"] = v[0].upper() if v else None
        elif sec == "W" and key.upper() == "NULL":     # only the NULL line is structural; nothing else is kept
            try:
                meta["null"] = float(rest.split(":", 1)[0].split()[0])
            except (IndexError, ValueError):
                pass
        elif sec == "C":
            unit = "" if (not rest or rest[0].isspace()) else rest.split(None, 1)[0].split(":", 1)[0]
            meta["curves"].append({"name": key, "unit": unit})
    fh.close()
    return meta, None


_SPLIT = {"TAB": "\t", "COMMA": ",", "SPACE": None, None: None}


def _las_splitter(d):
    if d is None:
        return str.split

    def f(line):
        t = [x.strip() for x in line.rstrip("\r\n").split(d)]
        return t
    return f


def read_las(path, start_row=0, max_rows=None, usecols=None):
    meta, fh = _las_header(path)
    if fh is None:
        raise ValueError("no ~A data section")
    names = [c["name"] for c in meta["curves"]]
    k = len(names)
    notes, uncertain = [], []
    first = []
    pos = fh.tell() if False else None
    # look at the first data lines to choose how to split them (declared DLM first)
    head = []
    for line in fh:
        if line.strip():
            head.append(line)
        if len(head) >= 300:
            break
    declared = _SPLIT.get(meta["dlm"], None)
    modes = [declared] + [m for m in ("\t", ",", None) if m != declared]
    def fit(m):
        sp = _las_splitter(m)
        return sum(len(_trim(sp(l), k)) == k for l in head)
    wrap = meta.get("wrap") == "YES"
    mode = declared
    if not wrap and head:
        scores = {m: fit(m) for m in modes}
        best = max(modes, key=lambda m: scores[m])
        if scores[best] > scores[declared]:
            mode = best
            notes.append(f"data lines split on {_mode_name(best)} (declared {meta['dlm'] or 'SPACE'}) because that matches the {k} curves")
        if k and scores[mode] == 0 and meta["a_header"] and fit(mode) == 0:
            pass
    sp = _las_splitter(mode)
    if not wrap and head and k and fit(mode) == 0:
        w = [len(sp(l)) for l in head]
        common = max(set(w), key=w.count)
        if len(meta["a_header"]) == common:
            names, ren = _unique_names(meta["a_header"])
            meta["renamed"] += ren
            meta["curves"] = [{"name": n, "unit": ""} for n in names]
            k = common
            uncertain.append(f"~C lists {len(names)} curves but data lines have {common} columns; column names taken from the ~A line")
    col = _Columns(names, usecols, meta["null"])
    widths, bad, i = {}, 0, 0

    def lines():
        yield from head
        yield from fh

    if wrap:
        flat = []
        for line in lines():
            flat.extend(line.split())
            while len(flat) >= k:
                row, flat = flat[:k], flat[k:]
                if i >= start_row:
                    col.add(row)
                i += 1
                if max_rows is not None and col.n + len(col.buf) >= max_rows:
                    break
            if max_rows is not None and col.n + len(col.buf) >= max_rows:
                break
        if flat and len(flat) < k and (max_rows is None or col.n + len(col.buf) < max_rows):
            bad += 1
    else:
        for line in lines():
            if not line.strip():
                continue
            t = _trim(sp(line), k)
            if len(t) != k:
                bad += 1
                widths[len(t)] = widths.get(len(t), 0) + 1
                continue
            if i >= start_row:
                col.add(t)
                if max_rows is not None and col.n + len(col.buf) >= max_rows:
                    break
            i += 1
    fh.close()
    cols = col.result()
    rows = col.n
    if bad:
        top = sorted(widths.items(), key=lambda x: -x[1])[:3]
        msg = f"{bad} data lines did not have {k} columns and were skipped" + (f" (seen widths {top})" if top else "")
        (uncertain if bad > 0.01 * max(1, rows + bad) else notes).append(msg)
    if meta["renamed"]:
        notes.append(f"{len(meta['renamed'])} repeated curve names made unique")
    meta.update({"notes": notes, "uncertain": uncertain, "split": _mode_name(mode) if not wrap else "wrapped"})
    return meta, cols, bad


def _trim(t, k):
    if len(t) == k + 1 and t[-1] == "":
        return t[:-1]
    if len(t) == k + 1 and t[0] == "":
        return t[1:]
    return t


def _mode_name(m):
    return {"\t": "TAB", ",": "COMMA", None: "SPACE", ";": "SEMICOLON", "|": "BAR"}[m]


# ---------------------------------------------------------------------------- delimited text
_UNIT_WORDS = {"deg", "degc", "degf", "ft", "m", "s", "sec", "ms", "min", "hr", "h", "psi", "kpa", "mpa", "rpm", "c", "f",
               "v", "mv", "a", "ma", "g", "mg", "nt", "ut", "gauss", "%", "api", "gapi", "bbl", "gpm", "klb", "klbs", "lbf",
               "ft/hr", "m/hr", "ft/h", "m/h", "kft-lb", "ft-lb", "n.m", "hz", "khz", "in", "mm", "cps", "counts", "rad"}


def _looks_like_units(cells):
    cells = [c for c in cells if c]
    if not cells:
        return True
    hit = sum(c.lower() in _UNIT_WORDS or len(c) <= 3 or "/" in c or ":" in c or c.startswith("(") or c.startswith("[")
              for c in cells)
    return hit >= 0.5 * len(cells)


_KEYVAL_LINE = re.compile(r"^[^:=]{1,40}(:\s|=)")


def _splitter(d):
    if d is None:
        return lambda l: l.split()
    return lambda l: [x.strip().strip('"') for x in l.rstrip("\r\n").split(d)]


def _detect_layout(head):
    """Find where the table starts in the first lines of a text file. Returns a layout dict or None."""
    best = None
    for d in (",", "\t", ";", "|", None):
        if d is not None and not any(d in l for l in head):
            continue
        sp = _splitter(d)
        toks = [sp(l) if l.strip() else None for l in head]
        for s in range(len(toks)):
            if toks[s] is None:
                continue
            win = [t for t in toks[s:s + 8] if t is not None][:5]
            n = len(toks[s])
            need = min(5, len([t for t in toks[s:] if t is not None]))
            if need < 2 and s + 1 < len(toks):
                continue
            if len(win) < need or any(len(t) != n for t in win):
                continue
            if n == 1 and not all(_isnum(t[0]) for t in win):
                continue
            # every row holds a number, except a row with blank cells (missing readings) that is not 'key: value'
            if not (any(_isnum(x) for x in win[0]) and all(any(_isnum(x) for x in t) or
                    ("" in t and not any(_KEYVAL_LINE.match(x) for x in t)) for t in win)):
                continue
            cand = {"delimiter": d, "data_start": s, "width": n}
            if best is None or n > best["width"] or (n == best["width"] and s < best["data_start"]):
                best = cand
            break
    if best is None:
        return None
    sp, s, n = _splitter(best["delimiter"]), best["data_start"], best["width"]
    prev = [j for j in range(s - 1, -1, -1) if head[j].strip()][:2]
    hdr = units = None
    def names_like(j):          # a column-name line: right width, not all numbers, not 'key: value' / 'key=value'
        c = sp(head[j])
        return len(c) == n and not all(_isnum(x) for x in c if x) and not any(_KEYVAL_LINE.match(x) for x in c)
    if prev and names_like(prev[0]):
        hdr = prev[0]
        if (len(prev) > 1 and names_like(prev[1]) and not any(_isnum(x) for x in sp(head[prev[1]]) if x)
                and _looks_like_units(sp(head[prev[0]]))):
            hdr, units = prev[1], prev[0]
    best.update({"header_line": hdr, "units_line": units, "preamble_lines": (hdr if hdr is not None else s)})
    return best


def _detect_records(head):
    """'key,value' record lists (one reading per line, a repeating key starts each record)."""
    for d in (",", "\t", ";", "|"):
        sp = _splitter(d)
        toks = [sp(l) for l in head if l.strip()]
        for s in range(len(toks)):
            win = toks[s:s + 30]
            if len(win) < 6:
                break
            ok = [len(t) == 2 and t[0] and not _isnum(t[0]) and not _KEYVAL_LINE.match(t[0]) for t in win]
            if sum(ok) >= 0.9 * len(win) and ok[0]:
                keys = [t[0] for t in win if len(t) == 2]
                if len(set(keys)) <= 50 and len(keys) >= 2 * len(set(keys)):
                    # line number (in the raw head) of the first record
                    nonblank = [j for j, l in enumerate(head) if l.strip()]
                    return {"delimiter": d, "data_start": nonblank[s], "start_key": win[0][0]}
    return None


def _preamble_keys(lines):
    """Labels of 'label: value' / 'label=value' header lines (the label only, never the value)."""
    keys = []
    for l in lines:
        for part in l.split(","):
            m = re.match(r"\s*([^:=]{1,40}?)\s*[:=]", part)
            if m and m.group(1).strip():
                keys.append(m.group(1).strip())
    return keys


def read_delimited(path, start_row=0, max_rows=None, usecols=None):
    with open(path, "r", encoding="latin-1", errors="replace") as fh:
        head = []
        for line in fh:
            head.append(line)
            if len(head) >= 400:
                break
    notes, uncertain = [], []
    lay = _detect_layout(head)
    rec = _detect_records(head) if lay is None or lay["width"] <= 2 else None
    if rec is not None and (lay is None or rec["data_start"] <= lay["data_start"]):
        return _read_records(path, rec, head, start_row, max_rows)
    if lay is None:
        raise ValueError("no table found in the first 400 lines")
    sp, n = _splitter(lay["delimiter"]), lay["width"]
    if lay["header_line"] is not None:
        raw_names = sp(head[lay["header_line"]])
    else:
        raw_names = [f"col{j}" for j in range(n)]
    names, renamed = _unique_names(raw_names)
    units = sp(head[lay["units_line"]]) if lay["units_line"] is not None else [""] * n
    col = _Columns(names, usecols)
    bad, i = 0, 0
    with open(path, "r", encoding="latin-1", errors="replace") as fh:
        for j, line in enumerate(fh):
            if j < lay["data_start"] or not line.strip():
                continue
            t = sp(line)
            if len(t) != n:
                bad += 1
                continue
            if i >= start_row:
                col.add(t)
                if max_rows is not None and col.n + len(col.buf) >= max_rows:
                    break
            i += 1
    cols = col.result()
    if lay["preamble_lines"]:
        notes.append(f"{lay['preamble_lines']} title / header-block lines before the table were skipped")
    if lay["units_line"] is not None:
        notes.append("a units row under the column names was read")
    if renamed:
        notes.append(f"{len(renamed)} repeated column names made unique")
    if bad:
        (uncertain if bad > 0.01 * max(1, col.n + bad) else notes).append(f"{bad} lines did not have {n} fields and were skipped")
    meta = {"delimiter": _mode_name(lay["delimiter"]), "header": lay["header_line"] is not None,
            "layout": {"preamble_lines": lay["preamble_lines"], "header_line": lay["header_line"],
                       "units_line": lay["units_line"], "data_start_line": lay["data_start"]},
            "header_keys": _preamble_keys(head[:lay["preamble_lines"]]),
            "curves": [{"name": a, "unit": u} for a, u in zip(names, units)], "notes": notes, "uncertain": uncertain,
            "renamed": renamed}
    return meta, cols, bad


def _read_records(path, rec, head, start_row, max_rows):
    sp, key0 = _splitter(rec["delimiter"]), rec["start_key"]
    order, rows, cur, bad, dup = [], [], None, 0, 0
    with open(path, "r", encoding="latin-1", errors="replace") as fh:
        for j, line in enumerate(fh):
            if j < rec["data_start"] or not line.strip():
                continue
            t = sp(line)
            if len(t) != 2:
                bad += 1
                continue
            k, v = t
            if k == key0:
                if cur is not None:
                    rows.append(cur)
                cur = {}
            if cur is None:
                continue
            if k not in order:
                order.append(k)
            if k in cur:
                dup += 1          # a key seen twice inside one record: the later reading is kept
            cur[k] = v
        if cur is not None:
            rows.append(cur)
    rows = rows[start_row:]
    if max_rows is not None:
        rows = rows[:max_rows]
    cols = {k: _to_column([r.get(k) for r in rows]) for k in order}
    notes = [f"'key,value' record list: each '{key0}' line starts a record; {len(order)} keys became columns",
             f"{rec['data_start']} title / header-block lines before the records were skipped"]
    meta = {"delimiter": _mode_name(rec["delimiter"]), "header": False, "records": True,
            "layout": {"preamble_lines": rec["data_start"], "data_start_line": rec["data_start"]},
            "header_keys": _preamble_keys(head[:rec["data_start"]]),
            "curves": [{"name": k, "unit": ""} for k in order], "notes": notes,
            "uncertain": ([f"{bad} lines were not 'key,value' pairs and were skipped"] if bad else [])
                         + ([f"{dup} keys appeared twice inside one record; only the later reading was kept"] if dup else []),
            "renamed": []}
    return meta, cols, bad


# ---------------------------------------------------------------------------- SQL dumps (read as text only)
_COPY = re.compile(r'^COPY\s+((?:"[^"]+"|[\w$]+)(?:\.(?:"[^"]+"|[\w$]+))?)\s*\(([^)]*)\)\s+FROM\s+stdin', re.I)
_CREATE = re.compile(r'^\s*CREATE\s+(?:UNLOGGED\s+|TEMPORARY\s+|TEMP\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?'
                     r'((?:[`"\[][^`"\]]+[`"\]]|[\w$]+)(?:\.(?:[`"\[][^`"\]]+[`"\]]|[\w$]+))?)', re.I)
_INSERT = re.compile(r'^\s*INSERT\s+INTO\s+((?:[`"\[][^`"\]]+[`"\]]|[\w$]+)(?:\.(?:[`"\[][^`"\]]+[`"\]]|[\w$]+))?)'
                     r'\s*(\(([^)]*)\))?\s*VALUES\s*', re.I)
_PG_ESC = re.compile(r"\\(\\|b|f|n|r|t|v|[0-7]{1,3})")


def _tname(s):
    return ".".join(p.strip('`"[]') for p in re.findall(r'[`"\[][^`"\]]+[`"\]]|[^.]+', s))


def _short(t):
    return t.split(".")[-1]


def _pg_unescape(x):
    if x == "\\N":
        return None
    if "\\" not in x:
        return x
    m = {"\\": "\\", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}
    return _PG_ESC.sub(lambda g: m.get(g.group(1)) or chr(int(g.group(1), 8)), x)


def _sql_values(s):
    """Parse '(a, 'b', NULL), (...)' into lists of str/None. Quotes: '' and backslash escapes."""
    rows, row, i, n = [], None, 0, len(s)
    while i < n:
        c = s[i]
        if c == "(" and row is None:
            row, i = [], i + 1
            continue
        if row is None:
            i += 1
            continue
        if c in " \t\r\n,":
            i += 1
            continue
        if c == ")":
            rows.append(row)
            row, i = None, i + 1
            continue
        if c == "'":
            j, buf = i + 1, []
            while j < n:
                if s[j] == "\\" and j + 1 < n:
                    buf.append({"n": "\n", "t": "\t", "r": "\r", "0": "\0"}.get(s[j + 1], s[j + 1]))
                    j += 2
                elif s[j] == "'" and j + 1 < n and s[j + 1] == "'":
                    buf.append("'")
                    j += 2
                elif s[j] == "'":
                    break
                else:
                    buf.append(s[j])
                    j += 1
            row.append("".join(buf))
            i = j + 1
            continue
        j = i
        while j < n and s[j] not in ",)":
            j += 1
        tok = s[i:j].strip()
        row.append(None if tok.upper() == "NULL" else tok)
        i = j
    return rows


def read_sql_dump(path, tables=None, max_rows=None):
    """Read table definitions and rows from a SQL dump as text. Returns {table: {"columns":[...], "rows":[...]}}."""
    out, create, cur, stmt, ins = {}, {}, None, None, None
    want = None if tables is None else {(_short(t)) for t in tables} | set(tables)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if cur is not None:                                          # inside a COPY block
                if line.startswith("\\."):
                    cur = None
                    continue
                if cur is False or (max_rows is not None and len(out[cur]["rows"]) >= max_rows):
                    continue
                out[cur]["rows"].append([_pg_unescape(x) for x in line.rstrip("\r\n").split("\t")])
                continue
            if stmt is not None:                                         # a CREATE TABLE body
                if re.match(r"\s*\)", line):
                    stmt = None
                    continue
                c = re.match(r'\s*[`"\[]?([\w$ ]+?)[`"\]]?\s+([\w$]+)', line)
                if c and c.group(1).upper() not in ("PRIMARY", "KEY", "UNIQUE", "CONSTRAINT", "INDEX", "FOREIGN", "CHECK"):
                    create[stmt].append({"name": c.group(1), "type": c.group(2)})
                continue
            if ins is not None:                                          # INSERT continued on further lines
                ins[1].append(line)
                if line.rstrip().endswith(";"):
                    _finish_insert(out, create, ins, max_rows)
                    ins = None
                continue
            m = _COPY.match(line)
            if m:
                t = _tname(m.group(1))
                if want is not None and t not in want and _short(t) not in want:
                    cur = False
                    continue
                cols = [c.strip().strip('"') for c in m.group(2).split(",")]
                out.setdefault(t, {"columns": cols, "rows": [], "source": "COPY"})
                cur = t
                continue
            m = _CREATE.match(line)
            if m:
                stmt = _tname(m.group(1))
                create[stmt] = []
                if line.rstrip().endswith(";"):
                    stmt = None
                continue
            m = _INSERT.match(line)
            if m:
                t = _tname(m.group(1))
                if want is not None and t not in want and _short(t) not in want:
                    continue
                cols = [c.strip().strip('`"[] ') for c in m.group(3).split(",")] if m.group(3) else None
                ins = (t, [line[m.end():]], cols)
                if line.rstrip().endswith(";"):
                    _finish_insert(out, create, ins, max_rows)
                    ins = None
    for t, cs in create.items():
        if t in out and not out[t]["columns"]:
            out[t]["columns"] = [c["name"] for c in cs]
    return out, create


def _finish_insert(out, create, ins, max_rows):
    t, parts, cols = ins
    rows = _sql_values("".join(parts).rstrip().rstrip(";"))
    if cols is None:
        cols = [c["name"] for c in create.get(t, [])] or [f"col{j}" for j in range(len(rows[0]) if rows else 0)]
    d = out.setdefault(t, {"columns": cols, "rows": [], "source": "INSERT"})
    for r in rows:
        if max_rows is not None and len(d["rows"]) >= max_rows:
            break
        d["rows"].append(r)


_KV = re.compile(r"^\s*[\w.\-]+\s*=[^,]*(,\s*[\w.\-]+\s*=[^,]*)*\s*$")


def _expand_keyvals(name, a):
    """Spread a text column of 'id=value,id=value' cells into one column per id (missing where an id is absent)."""
    cells = [x for x in a[:2000] if x]
    if not cells or sum(bool(_KV.match(x)) for x in cells) < 0.9 * len(cells):
        return None
    dicts = []
    for x in a:
        d = {}
        if x:
            for p in x.split(","):
                if "=" in p:
                    k, v = p.split("=", 1)
                    d[k.strip()] = v.strip()
        dicts.append(d)
    keys = []
    for d in dicts:
        for k in d:
            if k not in keys:
                keys.append(k)
    return {f"{name}:{k}": _to_column([d.get(k) for d in dicts]) for k in keys}


def _sql_table(tab):
    """One dump table -> (curves, cols, notes)."""
    names, renamed = _unique_names(tab["columns"])
    k = len(names)
    rows = [r for r in tab["rows"] if len(r) == k]
    bad = len(tab["rows"]) - len(rows)
    cols, notes = {}, []
    for j, n in enumerate(names):
        a = _to_column([r[j] for r in rows])
        ex = _expand_keyvals(n, a) if a.dtype == object else None
        if ex:
            cols.update(ex)
            notes.append(f"column '{n}' holds 'id=value' lists; spread into {len(ex)} columns")
        else:
            cols[n] = a
    if bad:
        notes.append(f"{bad} rows with the wrong number of fields were skipped")
    return [{"name": n, "unit": ""} for n in cols], cols, notes, bad


def _wits_names(tabs):
    for t, tab in tabs.items():
        if _short(t).lower() == "witsidcfg" and {"witsid", "description"} <= set(tab["columns"]):
            i, j = tab["columns"].index("witsid"), tab["columns"].index("description")
            return {r[i]: r[j] for r in tab["rows"] if len(r) > max(i, j) and r[i] and r[j] and r[j] != r[i]}
    return {}


# ---------------------------------------------------------------------------- clocks
_DT = re.compile(r"^\s*(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})(?:[ T_-]+(\d{1,2})[:.](\d{2})(?:[:.](\d{2}(?:\.\d+)?))?)?\s*(?:[AP]M)?\s*$", re.I)
_TOD = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?\s*$")
_SECONDS_NAMES = {"TIME", "ETIM", "ETIME", "SECS", "TIM", "T", "DATETIME", "EPOCH", "ELAPSEDTIME", "SECONDS"}
_SECONDS_UNITS = {"s", "sec", "secs", "second", "seconds"}


def _norm(n):
    return re.sub(r"[^A-Z0-9]", "", n.upper().split("[")[0])


def _days(y, m, d):
    if y < 100:
        y += 2000 if y < 70 else 1900
    return _dt.date(y, m, d).toordinal() - 719163


def _parse_text_dt(a, need_time=True):
    """Text date(-time) cells -> seconds (NaN when unreadable), plus notes. Decides the day/month order from the data."""
    m = [(_DT.match(x) if x else None) for x in a]
    good = [g for g in m if g and (g.group(4) is not None or not need_time)]
    if not good or len(good) < 0.5 * max(1, sum(bool(x) for x in a)):
        return None, []
    notes = []
    if len(good[0].group(1)) == 4:
        order = "ymd"
    else:
        f1 = max(int(g.group(1)) for g in good)
        f2 = max(int(g.group(2)) for g in good)
        order = "dmy" if f1 > 12 >= f2 else "mdy"
        if f1 <= 12 and f2 <= 12:
            notes.append("UNSURE: day/month order cannot be told from the data; month-first assumed")
    cache, out = {}, np.full(len(a), np.nan)
    for i, g in enumerate(m):
        if g is None:
            continue
        a1, a2, a3 = int(g.group(1)), int(g.group(2)), int(g.group(3))
        y, mo, d = {"ymd": (a1, a2, a3), "mdy": (a3, a1, a2), "dmy": (a3, a2, a1)}[order]
        key = (y, mo, d)
        if key not in cache:
            try:
                cache[key] = _days(y, mo, d) * 86400.0
            except ValueError:
                cache[key] = np.nan
        sec = 0.0
        if g.group(4) is not None:
            sec = int(g.group(4)) * 3600 + int(g.group(5)) * 60 + float(g.group(6) or 0)
        out[i] = cache[key] + sec
    return out, notes


def _num_date(a, unit):
    u = unit.lower()
    out = np.full(len(a), np.nan)
    f = np.isfinite(a)
    v = a[f].astype(np.int64)
    if not len(v):
        return out
    if u in ("yyyymmdd",) or v.max() > 991231:
        y, mo, d = v // 10000, (v // 100) % 100, v % 100
    elif u in ("ddmmyy",):
        d, mo, y = v // 10000, (v // 100) % 100, v % 100
    elif u in ("mmddyy",):
        mo, d, y = v // 10000, (v // 100) % 100, v % 100
    else:                                                  # yymmdd (stated by the file, or assumed)
        y, mo, d = v // 10000, (v // 100) % 100, v % 100
    cache, res = {}, np.empty(len(v))
    for i, key in enumerate(zip(y.tolist(), mo.tolist(), d.tolist())):
        if key not in cache:
            try:
                cache[key] = _days(*key) * 86400.0
            except ValueError:
                cache[key] = np.nan
        res[i] = cache[key]
    out[f] = res
    return out


def _num_tod(a):
    v = np.floor(a)
    return (v // 10000) * 3600 + ((v // 100) % 100) * 60 + (v % 100) + (a - v)


def _text_tod(a):
    out = np.full(len(a), np.nan)
    for i, x in enumerate(a):
        g = _TOD.match(x) if x else None
        if g:
            out[i] = int(g.group(1)) * 3600 + int(g.group(2)) * 60 + float(g.group(3) or 0)
    return out


def _unroll_days(s):
    """Time of day only: add a day each time the clock falls back by more than 12 hours."""
    out, add, prev = s.copy(), 0.0, None
    for i, v in enumerate(s):
        if not np.isfinite(v):
            continue
        if prev is not None and v < prev - 43200:
            add += 86400.0
        prev = v
        out[i] = v + add
    return out


def find_clock(cols, units, index=None):
    """Look for a clock. Returns {"seconds": array (absolute), "source": [names], "kind": str, "notes": [...]} or None."""
    names = list(cols)
    u = {n: (units.get(n) or "") for n in names}
    # 1. numeric seconds (the index itself first, as before)
    for n in ([index] if index else []) + names:
        if n is None or n not in cols or cols[n].dtype == object:
            continue
        if _norm(n) in _SECONDS_NAMES and (u[n].lower() in _SECONDS_UNITS or (n == index and u[n] == "")):
            if u[n].lower() in ("hhmmss",):
                continue
            return {"seconds": cols[n].astype(float), "source": [n], "kind": "seconds column", "notes": []}
    # 2. one text column holding date and time
    pref = sorted([n for n in names if cols[n].dtype == object],
                  key=lambda n: (0 if re.search("TIME|DATE|RTC|CLOCK|STAMP", _norm(n)) else 1))
    for n in pref:
        s, notes = _parse_text_dt(cols[n])
        if s is not None:
            return {"seconds": s, "source": [n], "kind": "date-time text column", "notes": notes}
    # 3. DATE + TIME pair
    dates = [n for n in names if "DATE" in _norm(n) and "UPDATE" not in _norm(n)]
    times = [n for n in names if _norm(n) in ("TIME", "TIMEOFDAY", "CLOCKTIME", "HHMMSS") or u[n].lower() == "hhmmss"]
    for dn in dates:
        for tn in times:
            if dn == tn:
                continue
            if cols[dn].dtype == object:
                ds, notes = _parse_text_dt(cols[dn], need_time=False)
            else:
                ds, notes = _num_date(cols[dn], u[dn]), ([] if u[dn] else ["UNSURE: numeric date without a unit; yymmdd assumed"])
            if ds is None:
                continue
            ts = _text_tod(cols[tn]) if cols[tn].dtype == object else _num_tod(cols[tn].astype(float))
            if np.isfinite(ts).sum() == 0:
                continue
            return {"seconds": ds + ts, "source": [dn, tn], "kind": "DATE + TIME columns", "notes": notes}
    # 4. time of day alone
    for tn in times:
        ts = _text_tod(cols[tn]) if cols[tn].dtype == object else _num_tod(cols[tn].astype(float))
        if np.isfinite(ts).sum():
            return {"seconds": _unroll_days(ts), "source": [tn], "kind": "time of day only",
                    "notes": ["UNSURE: time of day without a date; a day is added at each midnight roll-over"]}
    return None


# ---------------------------------------------------------------------------- structure only
def _null_pattern(a):
    if a.dtype == object:
        m = np.array([x in ("", None) for x in a], dtype=bool)
    else:
        m = ~np.isfinite(a)
    n = len(a)
    if n == 0:
        return {"rows": 0}
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    lead = int(ends[0]) if len(starts) and starts[0] == 0 else 0
    trail = int(n - starts[-1]) if len(ends) and ends[-1] == n else 0
    interior = int(len(starts) - (lead > 0) - (trail > 0))
    return {"missing_fraction": round(float(m.mean()), 4), "missing_runs": int(len(starts)),
            "leading_missing_rows": lead, "trailing_missing_rows": trail, "interior_gaps": max(0, interior),
            "kind": "text" if a.dtype == object else "number"}


def _order_info(a):
    f = a[np.isfinite(a)]
    dif = np.diff(f)
    return {"numeric": True, "increasing": bool(len(dif) and (dif > 0).all()),
            "decreasing": bool(len(dif) and (dif < 0).all()), "repeats": int((dif == 0).sum()),
            "steps_increasing_fraction": round(float((dif > 0).mean()), 4) if len(dif) else None,
            "regular_step": bool(len(dif) and np.allclose(dif, np.median(dif), rtol=1e-3))}


def _index_info(cols, name):
    a = cols.get(name) if name else None
    if a is None or a.dtype == object:
        return {"index": name, "numeric": False}
    return {"index": name, **_order_info(a)}


def _clock_info(cols, units, index):
    c = find_clock(cols, units, index)
    if c is None:
        return None
    s = c["seconds"]
    return {"source": c["source"], "kind": c["kind"], "readable_fraction": round(float(np.isfinite(s).mean()), 4) if len(s) else 0,
            "notes": c["notes"], **{k: v for k, v in _order_info(s).items() if k != "numeric"}}


def _table_info(meta, cols, bad, index):
    units = {c["name"]: c["unit"] for c in meta["curves"]}
    return {"rows": len(next(iter(cols.values()))) if cols else 0, "malformed_rows_skipped": bad,
            "index": _index_info(cols, index) if index else None,
            "clock": _clock_info(cols, units, index),
            "notes": meta.get("notes", []), "uncertain": meta.get("uncertain", []),
            "channels": [{"name": c["name"], "unit": c["unit"], **_null_pattern(cols[c["name"]])}
                         for c in meta["curves"] if c["name"] in cols]}


def _is_binary(path):
    with open(path, "rb") as fh:
        head = fh.read(4096)
    return b"\x00" in head or sum(b < 9 or 13 < b < 32 for b in head) > 0.05 * max(1, len(head))


def _sql_info(path):
    tabs, create = read_sql_dump(path)
    out = []
    wn = _wits_names(tabs)
    for t in sorted(set(tabs) | set(create)):
        if t not in tabs:
            out.append({"table": t, "columns": create[t], "rows": 0})
            continue
        curves, cols, notes, bad = _sql_table(tabs[t])
        info = _table_info({"curves": curves, "notes": notes}, cols, bad, None)
        info.update({"table": t, "source": tabs[t]["source"], "columns": [{"name": c, "type": next(
            (x["type"] for x in create.get(t, []) if x["name"] == c), "")} for c in tabs[t]["columns"]]})
        if wn and _short(t).lstrip("T") in wn:
            info["named_in_dump"] = wn[_short(t).lstrip("T")]
        out.append(info)
    return {"tables": out}


def describe(path):
    ext = os.path.splitext(path)[1].lower()
    info = {"file": path, "format": ext.lstrip(".") or "none", "bytes": os.path.getsize(path)}
    try:
        if ext == ".las":
            meta, cols, bad = read_las(path)
            names = [c["name"] for c in meta["curves"]]
            info.update({"las_version": meta["version"], "wrapped": meta["wrap"], "delimiter_declared": meta["dlm"],
                         "split_used": meta["split"], "null_marker_declared": meta["null"] is not None,
                         "renamed_curves": meta["renamed"], **_table_info(meta, cols, bad, names[0] if names else None)})
        elif ext in (".csv", ".tsv", ".txt", ".dat"):
            if _is_binary(path):
                info["parsed"] = "binary content, not parsed"
            else:
                meta, cols, bad = read_delimited(path)
                names = [c["name"] for c in meta["curves"]]
                idx = _delimited_index(meta, cols, names)
                info.update({"delimiter": meta["delimiter"], "header_row": meta["header"], "layout": meta["layout"],
                             "header_block_keys": meta["header_keys"], "records": bool(meta.get("records")),
                             **_table_info(meta, cols, bad, idx)})
        elif ext == ".sql":
            info.update(_sql_info(path))
        elif ext in (".zip",):
            with zipfile.ZipFile(path) as z:
                info["members"] = len(z.infolist())
                info["member_formats"] = sorted({os.path.splitext(i.filename)[1].lower() for i in z.infolist() if not i.is_dir()})
        else:
            info["parsed"] = "not parsed (format listed only)"
    except Exception as e:  # structure listing must not stop on one odd file
        info["parsed"] = f"could not parse: {type(e).__name__}: {str(e)[:120]}"
    return info


def inventory(root):
    out = []
    for d, sub, files in os.walk(root):
        sub[:] = sorted(s for s in sub if s not in SKIP_DIRS)
        for f in sorted(files):
            p = os.path.join(d, f)
            i = describe(p)
            i["file"] = os.path.relpath(p, root)
            out.append(i)
    return out


# ---------------------------------------------------------------------------- engine input
def _unit_for_engine(u):
    from network_engine.units import parse
    try:
        return parse(u).symbol if u else "1", None
    except Exception:
        return "1", u


def _safe(n):
    return re.sub(r"[^A-Za-z0-9_ .%#()+:\-]", "_", n.replace("/", "-")).strip() or "col"


_DEPTH = re.compile(r"^(DEPT|DEPTH|MD|TVD|HOLE|HOLEDEPTH|BITDEPTH|BITD|BDEP|DMEA|DBTM|INDEX)$")


def _delimited_index(meta, cols, names):
    """First column is the index only if it is numeric, there are other columns, and it looks like one."""
    if not names or meta.get("records") or len(names) < 2 or cols[names[0]].dtype == object:
        return None
    a, n = cols[names[0]], _norm(names[0])
    if _DEPTH.match(n) or n in _SECONDS_NAMES or (_order_info(a)["steps_increasing_fraction"] or 0) >= 0.9:
        return names[0]
    return None


def _load(path, start_row, max_rows, usecols=None, table=None):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".las":
        meta, cols, bad = read_las(path, start_row, max_rows, usecols)
        names = [c["name"] for c in meta["curves"]]
        return meta, cols, bad, names[0]
    if ext == ".sql":
        if not table:
            raise SystemExit("a SQL dump holds several tables: give --table NAME or --tables A,B,..")
        tabs, _ = read_sql_dump(path, [table])
        key = next((t for t in tabs if t == table or _short(t) == table), None)
        if key is None:
            raise SystemExit(f"table {table!r} not found (with rows) in the dump")
        tab = tabs[key]
        tab["rows"] = tab["rows"][start_row:] if max_rows is None else tab["rows"][start_row:start_row + max_rows]
        curves, cols, notes, bad = _sql_table(tab)
        return {"curves": curves, "notes": notes, "uncertain": []}, cols, bad, None
    meta, cols, bad = read_delimited(path, start_row, max_rows, usecols)
    names = [c["name"] for c in meta["curves"]]
    idx = _delimited_index(meta, cols, names)
    return meta, cols, bad, idx


def _increasing_rows(a):
    keep, mx = np.zeros(len(a), bool), -np.inf
    for j in np.flatnonzero(np.isfinite(a)):
        if a[j] > mx:
            keep[j], mx = True, a[j]
    return keep


def _time_rows(sec, unordered=False):
    """Which rows to use on a clock, in order. Returns (row numbers, notes, unsure).
    - unordered (SQL tables, whose row order means nothing): sort by the clock, drop repeated stamps.
    - otherwise keep file order and drop rows that do not move the clock forward. If the clock jumps
      back (for example a tool clock that was reset), that would drop everything after the jump, so the
      longest stretch where the clock runs forward is used instead, and that is reported as UNSURE."""
    fin = np.flatnonzero(np.isfinite(sec))
    if unordered:
        o = fin[np.argsort(sec[fin], kind="stable")]
        if o.size:
            o = o[np.r_[True, np.diff(sec[o]) > 0]]
        notes = ["the table's rows have no set order, so they were sorted by the clock"]
        if len(o) < len(fin):
            notes.append(f"{len(fin) - len(o)} rows repeating an earlier time stamp were dropped")
        return o, notes, []
    run = np.flatnonzero(_increasing_rows(sec))
    d = np.diff(sec[fin])
    back = np.flatnonzero(d < 0)
    pos = d[d > 0]
    # a forward jump of more than 30 days and over 1000 typical steps is a clock break too (a reset clock that was set
    # right again); running on across it would stretch the time grid over years of nothing
    big = max(30 * 86400.0, 1000 * float(np.median(pos))) if pos.size else np.inf
    fwd = np.flatnonzero(d > big)
    if not back.size and not fwd.size:
        return run, [], []
    cuts = np.r_[0, np.union1d(back, fwd) + 1, len(fin)]
    k = int(np.argmax(np.diff(cuts)))
    seg = fin[cuts[k]:cuts[k + 1]]
    seg = seg[_increasing_rows(sec[seg])]
    what = " and ".join(([f"jumps back {len(back)} time(s)"] if back.size else [])
                        + ([f"jumps forward by more than 30 days {len(fwd)} time(s)"] if fwd.size else []))
    if fwd.size or len(seg) > len(run):
        return seg, [], [f"the clock {what} (for example a tool clock that was reset); only the "
                         f"longest stretch where it runs forward was used: file rows {int(seg[0])} to {int(seg[-1])} "
                         f"of {len(sec)}, {len(sec) - len(seg)} rows left out"]
    return run, [], [f"the clock {what}; rows that do not move it forward were dropped"]


def _choose(cols, units, idx, channels, max_channels, exclude):
    cand = [n for n in cols if n not in exclude and cols[n].dtype != object]
    empty = []
    if channels:
        missing = [c for c in channels if c not in cols or cols[c].dtype == object]
        if missing:
            raise SystemExit(f"channels not found or not numeric: {missing}")
        empty = [c for c in channels if not np.isfinite(cols[c]).any()]
        cand = [c for c in channels if c not in empty]
    else:
        empty = [c for c in cand if not np.isfinite(cols[c]).any()]
        cand = [c for c in cand if c not in empty]
        if max_channels is not None and len(cand) > max_channels:
            share = {c: float(np.isfinite(cols[c]).mean()) for c in cand}
            varies = {c: bool(np.nanmax(cols[c]) > np.nanmin(cols[c])) for c in cand}
            # channels that change come first, then the ones with the most readings (file order breaks ties)
            top = set(sorted(cand, key=lambda c: (not varies[c], -share[c]))[:max_channels])
            cand = [c for c in cand if c in top]
    return cand, empty


def _channel_dicts(st, cols, keep, names, units, notes):
    chans = []
    for n in names:
        a = cols[n][keep].astype(float)
        u, orig = _unit_for_engine(units.get(n, ""))
        fin = a[np.isfinite(a)]
        cd = {"name": _safe(n), "unit": u}
        if fin.size and fin.max() > fin.min():
            cd["lo"], cd["hi"] = float(fin.min()), float(fin.max())
        elif fin.size:      # one value only in the rows used: no observed range to declare
            cd["description"] = "constant in the rows used; no observed range declared"
        if orig:
            cd["description"] = (cd["description"] + "; " if "description" in cd else "") + f"file unit '{orig}'"
            notes.append(n)
        st[_safe(n)] = a
        chans.append(cd)
    return chans


def prepare(path, out_dir, channels=None, start_row=0, max_rows=None, label=None, axis="auto", max_channels=None,
            table=None):
    keepcols = None
    if channels and os.path.splitext(path)[1].lower() == ".las":
        meta0, fh = _las_header(path)
        if fh:
            fh.close()
        nm = [c["name"] for c in meta0["curves"]]
        keepcols = set(channels) | {nm[0]} | {n for n in nm if re.search("DATE|TIME|RTC|CLOCK|STAMP|EPOCH", _norm(n))}
    meta, cols, bad, idx = _load(path, start_row, max_rows, keepcols, table)
    units = {c["name"]: c["unit"] for c in meta["curves"]}
    clock = find_clock(cols, units, idx)
    ia = cols[idx] if idx else None
    idx_num = ia is not None and ia.dtype != object
    # ---- which axis
    if axis == "time" and clock is None:
        raise SystemExit("--axis time: no clock column found in this file")
    if axis == "auto":
        if clock is not None and clock["source"] == [idx]:
            axis, why = "time", f"the index '{idx}' is a clock in seconds"
        elif idx_num and _DEPTH.match(_norm(idx)) and (_order_info(ia)["steps_increasing_fraction"] or 0) >= 0.9:
            axis, why = "index", f"'{idx}' is a depth-like index that mostly increases"
        elif clock is not None:
            axis, why = "time", f"clock built from {clock['kind']} {clock['source']}"
        else:
            axis, why = "index", "no clock found in the file"
    else:
        why = f"requested --axis {axis}"
    data, notes = {}, []
    if axis == "time":
        s = clock["seconds"]
        keep, tnotes, tunsure = _time_rows(s, unordered=os.path.splitext(path)[1].lower() == ".sql")
        notes_axis, unsure_axis = tnotes, tunsure
        t = s[keep] - s[keep][0]
        exclude = set(clock["source"])
        if clock["source"] == [idx]:      # the index itself is the clock: same wording as before
            axis_note = f"position axis: '{idx}' (time, seconds from the first kept row)"
        else:
            axis_note = (f"position axis: time in seconds from the first kept row, from {clock['kind']} {clock['source']}"
                         + (f"; '{idx}' is kept as an ordinary channel" if idx_num and idx not in exclude else ""))
    else:
        exclude = {idx} | (set(clock["source"]) if clock else set())
        notes_axis, unsure_axis = [], []
        if idx_num:
            keep = _increasing_rows(ia)
            axis_note = f"position axis: '{idx}' is not a clock; readings are ordered by row and '{idx}' is used as the guide"
        else:
            keep = np.ones(len(next(iter(cols.values()))), bool)
            axis_note = "no numeric index; readings are ordered by row number"
        t = np.arange(int(keep.sum()), dtype=float)
    num, empty = _choose(cols, units, idx, channels, max_channels, exclude)
    if axis == "time" and idx_num and idx not in exclude and idx not in num and not channels:
        num = [idx] + num
    n_drop = int(len(keep) - keep.sum()) if keep.dtype == bool else int(len(next(iter(cols.values()))) - len(keep))
    st = {"t": t}
    chans = _channel_dicts(st, cols, keep, num, units, notes)
    guide = None
    if axis == "index" and idx_num:
        g = _channel_dicts(st, cols, keep, [idx], units, notes)
        chans = g + chans
        guide = _safe(idx)
    elif axis == "index":
        # no numeric index in the file: the file row number is the guide (a position, not a measurement)
        guide = "row_number"
        while guide in st:
            guide = "_" + guide
        st[guide] = np.arange(start_row, start_row + len(t), dtype=float)
        chans = [{"name": guide, "unit": "", "lo": float(start_row), "hi": float(start_row + max(len(t) - 1, 1)),
                  "description": "file row number (position only, not a measurement)"}] + chans
        notes_axis = [f"a '{guide}' channel (the file row number, not a measurement) was added as the index guide"]
    data["data"] = st
    what = ("non-increasing or blank-clock" if axis == "time" and clock["source"] != [idx]
            else "non-increasing or blank-index")
    unsure = (list(meta.get("uncertain", [])) + ([x for x in clock["notes"]] if (clock and axis == "time") else [])
              + unsure_axis)
    spec = {"description": (f"{label or os.path.basename(path)} | {axis_note} | declared lo/hi are OBSERVED min/max "
                            f"in the rows used, not physical limits | rows used {len(t)} (start row {start_row}"
                            f"{'' if max_rows is None else f', at most {max_rows}'}; {n_drop} {what} rows dropped)"
                            + (f" | {'; '.join(notes_axis)}" if notes_axis else "")
                            + (f" | UNSURE: {'; '.join(unsure)}" if unsure else "")),
            "streams": [{"name": "data", "clock": "file", "channels": chans}],
            "relations": []}
    ranged = {c["name"] for c in chans if "lo" in c}
    rel_ch = [_safe(n) for n in num if _safe(n) in ranged]    # a constant channel has no range to scale a relation by
    if rel_ch:
        spec["relations"] = [{"type": "time_adjacency", "stream": "data", "channels": rel_ch}]
    if guide:
        spec["selected_indices"] = [{"stream": "data", "channel": guide, "direction": 1}]
    _write(out_dir, data, spec)
    return {"rows_used": len(t), "rows_dropped": n_drop, "malformed_rows_skipped": bad, "channels": [_safe(n) for n in num],
            "axis": axis, "axis_reason": why, "by_time": axis == "time",
            "clock": ({"source": clock["source"], "kind": clock["kind"]} if clock else None),
            "unit_not_understood": notes, "left_out_no_readings_in_rows_used": empty,
            "reader_notes": meta.get("notes", []) + notes_axis, "unsure": unsure,
            "run_with": "--preset clock_default" if axis == "time" else "--preset index_default (position = guide channel)"}


def prepare_tables(path, out_dir, tables, channels=None, max_rows=None, label=None):
    """Several tables of one SQL dump -> one stream per table on a shared clock (each keeps its own timestamps)."""
    tabs, _ = read_sql_dump(path, tables + ["witsidcfg"], max_rows)
    wn = _wits_names(tabs)
    data, streams, rel, info, t0 = {}, [], [], {}, None
    loaded = []
    for want in tables:
        key = next((t for t in tabs if t == want or _short(t) == want), None)
        if key is None:
            info[want] = "not found (with rows) in the dump"
            continue
        curves, cols, notes, bad = _sql_table(tabs[key])
        units = {c["name"]: "" for c in curves}
        ck = find_clock(cols, units, None)
        if ck is None:
            info[want] = "no clock column; left out"
            continue
        loaded.append((want, key, cols, ck, bad, notes))
        f = ck["seconds"][np.isfinite(ck["seconds"])]
        if f.size:
            t0 = f.min() if t0 is None else min(t0, f.min())
    if not loaded:
        raise SystemExit(f"no usable tables: {info}")
    unit_notes = []
    for want, key, cols, ck, bad, notes in loaded:
        keep, tnotes, tunsure = _time_rows(ck["seconds"], unordered=True)
        excl = set(ck["source"]) | {c for c in cols if c.lower() in ("id", "uid", "pid")}
        num, empty = _choose(cols, {}, None, [c for c in (channels or []) if c in cols] or None, None, excl)
        if not num:
            info[want] = "no numeric readings; left out"
            continue
        sname = _safe(_short(key))
        st = {"t": ck["seconds"][keep] - t0}
        chans = _channel_dicts(st, cols, keep, num, {}, unit_notes)
        nm = wn.get(_short(key).lstrip("T"))
        if nm:
            for c in chans:
                c["description"] = (c.get("description", "") + f" | named in dump: {nm}").strip(" |")
        data[sname] = st
        streams.append({"name": sname, "clock": "dump", "channels": chans})
        rel_ch = [c["name"] for c in chans if "lo" in c]    # a constant channel has no range to scale a relation by
        if rel_ch:
            rel.append({"type": "time_adjacency", "stream": sname, "channels": rel_ch})
        info[want] = {"rows_used": int(len(keep)), "rows_dropped": int(len(ck["seconds"]) - len(keep)),
                      "channels": [c["name"] for c in chans],
                      "clock": ck["source"], "named_in_dump": nm, "notes": notes + tnotes, "left_out_no_readings": empty}
    spec = {"description": (f"{label or os.path.basename(path)} | {len(streams)} tables of a SQL dump, one stream each on a "
                            f"shared clock (seconds from the earliest reading in any table) | declared lo/hi are OBSERVED "
                            f"min/max, not physical limits"
                            + ("" if max_rows is None else f" | at most {max_rows} rows per table")),
            "streams": streams, "relations": rel}
    _write(out_dir, data, spec)
    return {"streams": len(streams), "tables": info, "run_with": "--preset clock_default"}


def _write(out_dir, data, spec):
    os.makedirs(out_dir, exist_ok=True)
    from network_engine.kernel.io import save_npz, save_spec
    save_npz(os.path.join(out_dir, "data.npz"), data)
    save_spec(os.path.join(out_dir, "spec.json"), spec)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m network_engine.viewer.ingest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inventory"); a.add_argument("folder"); a.add_argument("-o", "--output", required=True)
    b = sub.add_parser("prepare"); b.add_argument("file"); b.add_argument("out")
    b.add_argument("--channels"); b.add_argument("--max-channels", type=int)
    b.add_argument("--start-row", type=int, default=0); b.add_argument("--max-rows", type=int)
    b.add_argument("--axis", choices=("auto", "time", "index"), default="auto")
    b.add_argument("--table"); b.add_argument("--tables"); b.add_argument("--label")
    x = ap.parse_args(argv)
    if x.cmd == "inventory":
        inv = inventory(x.folder)
        with open(x.output, "w", encoding="utf-8") as fh:
            json.dump(inv, fh, indent=1)
        print(f"{len(inv)} files -> {x.output}")
    elif x.tables:
        r = prepare_tables(x.file, x.out, x.tables.split(","), x.channels.split(",") if x.channels else None, x.max_rows, x.label)
        print(json.dumps(r))
    else:
        r = prepare(x.file, x.out, x.channels.split(",") if x.channels else None, x.start_row, x.max_rows, x.label,
                    x.axis, x.max_channels, x.table)
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
