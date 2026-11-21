# network-engine

**Confidential. Proprietary to Blake Jones. Local use only.** See `LICENSE` and `NOTICE`.

## What it is

network-engine takes streams of measurements, from any source in any field, and
turns them into a **living network**: a map of how every measurement relates to
every other one, how strongly, and **when those relationships change**.

Most tools treat data as a table of values to summarize. This engine treats the
values as evidence of relationships. What you get out is not one number per
sensor. You get the structure that ties the sensors together, and a record of
how that structure shifts over time.

It is **domain-agnostic**. It doesn't know or care whether a channel is a
pressure, a rotation rate, a depth, a price or a temperature. You declare what
each channel is: its name, its unit, and its possible range. The engine handles
everything else the same way every time.

## Who it's for

- **Engineers and analysts** with multi-sensor data who care about how signals
  move together, not just what each one reads.
- **Teams with messy real-world feeds**, where channels report at different
  rates, drop out, or only switch on under certain conditions.
- **Anyone who needs reproducible results.** Every run is tied to a fingerprint
  of its exact settings, so the same input and the same settings always give the
  same answer.

## What goes in

1. **Your data.** One or more streams. Each stream is a series of timestamps
   plus the channel values recorded at those moments. Streams don't need to
   share a clock, a sample rate or a start time.
2. **A short declaration (`spec.json`).** It says what the channels are (unit and
   possible range), which channels should be compared, any channels made from
   others, and any conditions a channel depends on. An example is "this channel
   only counts while that one is in a certain state".
3. **A mode.** These are the settings the whole run works under (see below).

Missing readings are handled honestly. A gap is recorded as *no reading*. It is
never filled in, and it is never treated as zero.

## What comes out

Each run writes a folder with three files:

| File | What it holds |
|---|---|
| `summary.json` | The network in readable form: what relates to what, how strongly, where things agree or disagree, and when the structure changes |
| `mode.json` | The exact settings used, plus a fingerprint (hash) of them, so any result can be traced and repeated |
| `arrays.npz` | The full numerical detail behind the summary, for your own analysis or plotting |

In plain terms, the output tells you:

- **What relates to what**, and how strong each relationship is.
- **Where the data agrees with itself**, and where it doesn't.
- **When relationships appear, fade, or break**: the moments the system changed
  behavior.
- **How each signal behaves at different time scales**, and whether those
  changes line up with changes in the network.

## Modes: one engine, many ways of looking

Instead of one fixed recipe, you pick a mode, and the whole run is wrapped in
it. A mode answers questions like:

- **What is the backbone?** Clock time, or a measured channel you choose. Some
  data is best read against something other than time, like progress along a
  path. The engine handles that even when the chosen channel pauses or backs up.
- **What counts as "a lot"?** Values can be judged against what is physically
  possible for that channel, or against what was actually observed.
- **What counts as an event?** For example, a level being crossed, a jump, or a
  sensor hitting its limit.
- **How wide a window** to use when watching for change.
- **How deep to go**: just the basic relationships, or the relationships between
  relationships as well.
- **What to do when a channel's condition isn't met**: leave those readings out,
  or keep them and flag them.

Ready-made presets cover the common cases:

| Preset | Use it when |
|---|---|
| `clock_default` | You want everything read against time (the general starting point) |
| `index_default` | You want the data read against a chosen measured channel instead of time |
| `clock_structure` | You want a deeper look at structure and less at change over time |
| `events_crossings` | You care most about the moments a signal crosses a level |

You can start from a preset and change any setting. If a combination doesn't
make sense for your data, the engine refuses it up front and tells you which
setting caused the problem. It won't quietly give you a misleading result.

## Install (Windows, on this PC)

The repository lives at `C:\Users\DEVn-1\MathPhysicsLab\network-engine`. You
need Python 3.10 or newer. On this PC, plain `python` opens the Microsoft Store
shortcut, so use the full path to the installed Python 3.12:

```powershell
cd C:\Users\DEVn-1\MathPhysicsLab\network-engine
C:\Users\DEVn-1\AppData\Local\Programs\Python\Python312\python.exe -m venv C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe -m pip install -e "C:\Users\DEVn-1\MathPhysicsLab\network-engine[test]"
```

## Run it

### Try it on the synthetic examples

```powershell
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe -m network_engine.viewer.demo C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\viewer_demo
```

This builds four small **synthetic** runs (made-up data from fixed seeds) and
one viewer page. Each run's results go to
`C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\viewer_demo\run1` … `run4`, and the page is
`C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\viewer_demo\viewer.html`. The commands below use `run1` as
the example.

### Command line

```powershell
# list the presets and their fingerprints
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\network-engine.exe presets

# run a spec and data file, and write results to a folder
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\network-engine.exe run C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\viewer_demo\run1\spec.json C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\viewer_demo\run1\data.npz -o C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_run --preset clock_default
```

Options: `--preset NAME` picks a preset. `--mode mode.json` applies your own
settings, alone or on top of a preset. `--plugin file.py` loads your own
derived-channel definitions.

### From Python

```python
from network_engine.kernel import run
from network_engine.kernel.io import load_npz, load_spec

base = r"C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\viewer_demo\run1"
result = run(load_npz(base + r"\data.npz"), load_spec(base + r"\spec.json"), "clock_default")
print(result.mode_hash)        # fingerprint of the settings used
result.save(base + r"\from_python")
```

### Data file layout

`data.npz` is a standard NumPy archive with one entry per stream and channel:
`<stream>/t` holds the timestamps, and `<stream>/<channel>` holds the values.
Missing readings can be stored as NaN, or marked with an optional
`<stream>/<channel>__present` true/false array.

## Viewing results

Every run folder now also contains `involvement.json`, a list of every element
the run produced and what each one is involved with. The viewer turns one or
more run folders into a **single page that works offline**. Everything it needs
is inside the file. It loads nothing from the internet and sends nothing anywhere.

```powershell
# build the page from one or more run folders (add --label to name each run)
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\network-engine.exe view C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_run -o C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_run\viewer.html --label "my run"

# open it in the default browser
Start-Process C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_run\viewer.html

# or serve it on this PC only (http://127.0.0.1:8765), then press Ctrl+C to stop
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\network-engine.exe view C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_run -o C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_run\viewer.html --serve
```

On the page:

- **Overview** shows every element in columns: streams, then channels, then
  links, proportions and event sets, then timing links and stretches, then
  changes. Click any element to see what it touches.
- **Points & links** shows the joined readings and their links inside the
  current window. Links are colored by how badly they disagree.
- **Variability** shows the grid of channels by scale.
- **Higher levels** shows the links between links, and between event sets.
- The **level selector** limits what is shown. The **time scrubber** (with
  **Play**, or the left and right arrow keys) moves through the windows.
- The **detail panel** for a selected element shows:
  - its facts and what it is linked to, grouped by reason
  - the stretches where it is present (gaps are shown as gaps, never as zeros)
  - when it starts or stops
  - its weight over time
  - how much it adds to the disagreement in each window
  - its variability at each scale
  - the changes it touches, each one clickable
- Runs whose label contains "synthetic" show a **SYNTHETIC** banner.

### Your own files (LAS, delimited text, or SQL dumps)

```powershell
# list structure only (file names, formats, channels, units, row counts, where readings are missing)
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe -m network_engine.viewer.ingest inventory C:\path\to\folder -o C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\inventory.json

# turn one file into data.npz + spec.json, run it, and view it
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe -m network_engine.viewer.ingest prepare C:\path\to\file.las C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_file --label "my file"
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\network-engine.exe run C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_file\spec.json C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_file\data.npz -o C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_file\run --preset clock_default
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\network-engine.exe view C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_file\run -o C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\my_file\viewer.html --label "my file"
```

`prepare` prints the preset to use (`clock_default` or `index_default`).

What the reader handles:

- **LAS 2.0.** It reads the declared `DLM` (or picks tab, comma or space and
  says so), wrapped files (`WRAP. YES`), and repeated curve names (renamed
  `NAME_2`, ...). If the `~A` line has a different number of columns than the
  `~Curve` section, it uses the names on the `~A` line when they fit, and marks
  the result **UNSURE**. Rows with the wrong number of values are skipped and
  counted, never padded.
- **Delimited text** (`.csv`, `.txt`, `.dat`). Title lines and `key: value`
  header blocks before the data are found and skipped, and their labels are
  listed. A units row under the column names is used as units. Files that are
  lists of `name,value` records are turned into one column per name.
- **SQL dumps** (`.sql`). They are read as text only. No SQL is run and no
  database server is needed. `CREATE TABLE`, `COPY ... FROM stdin` blocks and
  `INSERT` statements are turned into tables. Use `--table NAME` to prepare one
  table, or `--tables A,B,C` to prepare several as separate streams.
- **Missing readings stay missing.** The LAS `NULL` value, empty cells, `\N`,
  `NULL`, `NaN` and `N/A` become gaps, never zeros.

How the guide (the axis) is chosen, with `--axis auto` (the default):

- If the file has a clock (a seconds column, a date-time column, a date and
  time pair, or a time of day), it is run on that clock. This includes surface
  "Time" logs whose first column is depth.
- A first column that is depth (or that rises steadily) is used as the guide
  in row order, run with `index_default`.
- If there is no clock, the file is run in row order and `prepare` says
  "no clock found in the file". When there is no numeric first column either,
  a `row_number` channel (the file row number, not a measurement) is added as
  the guide, and this is noted.
- If the clock jumps back (for example a tool clock that was reset), the
  longest stretch where it runs forward is used when that keeps more rows,
  and this is reported as UNSURE. SQL table rows have no set order, so they
  are sorted by the clock and repeated time stamps are dropped.
- `--axis time` or `--axis index` forces one or the other.

Uncertain choices, such as a day/month order that can't be told apart, are
printed and written into the spec's description as **UNSURE**.

`prepare` sets each channel's range to the lowest and highest reading it
actually found. These are **observed** ranges, not physical limits, and the
spec says so. A channel with only one value in the rows used gets no range
and is left out of the relation (there is nothing to scale it by). Units the engine doesn't recognize (for example ft or psi) are
kept as text in the channel's description. Use `--channels A,B,C`,
`--max-channels N`, `--start-row K` and `--max-rows N` to work on part of a
large file. Keep your results in `outputs\`. That folder is never committed.

The reader's own tests use small synthetic files in
`tests\ingest\fixtures\`:

```powershell
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe C:\Users\DEVn-1\MathPhysicsLab\network-engine\tests\ingest\run_ingest_tests.py
```

## What's tested

All tests run on **synthetic data only** (fixed seeds, no real measurements).

- **Engine suite: 15 of 15 checks pass.** These cover reproducing known
  results, repeatable output and fingerprints, the command line round trip,
  different modes giving properly different results, bad settings being refused,
  missing readings staying separate from zeros, conditional channels, and
  channels that report at different rates.
- **Foundation suite: 38 of 43 checks pass.** The 5 that don't are open research
  items that were recorded honestly ahead of time. They're kept visible on
  purpose, not hidden.

The pass/fail rules were fixed and fingerprinted **before** the code was tested,
and the test runners confirm those fingerprints before they run. The rule files
are kept privately outside this repository, so the tests need that private
folder to run:

```powershell
C:\Users\DEVn-1\MathPhysicsLab\network-engine\.venv\Scripts\python.exe C:\Users\DEVn-1\MathPhysicsLab\network-engine\tests\run_all.py
```

Results are written to `C:\Users\DEVn-1\MathPhysicsLab\network-engine\outputs\test_results\`.

## Repository layout

```
network-engine/
  src/network_engine/      the engine
  src/network_engine/kernel/   the mode-driven runner, command line and file I/O
  src/network_engine/examples/ SYNTHETIC example generators
  src/network_engine/viewer/   the offline viewer, file reader and SYNTHETIC demo
  tests/                   test runners
  tests/ingest/fixtures/   small SYNTHETIC files for the reader's tests
  examples/                real drilling data files, tracked in this local
                           repository only (not synthetic, never pushed)
  ARTICULATION.md          the idea behind the engine
  LICENSE, NOTICE          proprietary, confidential
```

## Status

Version 0.2.0. Local only: this repository has no remote and isn't published
anywhere. Git on this PC is at `C:\Program Files\Git\cmd\git.exe` (it isn't on
PATH), for example:
`& 'C:\Program Files\Git\cmd\git.exe' -C C:\Users\DEVn-1\MathPhysicsLab\network-engine log --oneline`
