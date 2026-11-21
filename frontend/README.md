# Renigma Workbench frontend

The frontend is a local React and TypeScript app. It uses same-origin workbench APIs and bundles every browser dependency. The charts render engine outputs with Canvas 2D and use the device pixel ratio when available.

## Build

From this directory, with Node 24 and pnpm 11.25.0:

~~~powershell
pnpm install --frozen-lockfile --store-dir .pnpm-store
pnpm build
~~~

The source service and portable build serve the files in `dist/`. The optional Vite development server proxies `/api` to the source service on port 8765.

## Verify

From the workbench root, point the browser check at a running workbench. Use your Playwright browser directory if it differs from the default.

~~~powershell
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $PWD '.cache\playwright'
.\.venv\Scripts\python.exe -B tests\ui_workbench.py --base http://127.0.0.1:8769
~~~

The checks submit synthetic jobs to each available engine, exercise a local CSV upload and evidence export, and confirm that GPU requests reach the GPU when one is available. The recorded charts and screenshots use the actual returned results.
