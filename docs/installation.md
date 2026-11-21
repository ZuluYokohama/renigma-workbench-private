# Install from the private release

Everyone with read access to `ZuluYokohama/renigma-workbench-private` can download its releases. The installer runs offline once downloaded. It has no repository login or activation requirement.

1. Sign in to GitHub and open the repository's Releases page.
2. Download the `Setup.exe` asset for the chosen release. Its SHA-256 is recorded in `release-manifest.json` and `SHA256SUMS.txt`.
3. Run the installer and choose an application folder. Select **NVIDIA GPU runtime** for Network Analysis CUDA execution. The planar CUDA solver and Network Analysis have the tested scopes in the release evidence.
4. Open Renigma Workbench from the Start menu. Choose an example or upload a dataset, select a compute option, and run it.

Requirements: Windows x64 with AVX2/FMA3, WebView2 for the desktop interface, and a compatible NVIDIA driver for CUDA. The first release is unsigned. A separate clean-machine qualification remains outstanding; workstation isolation checks and installer lifecycle checks are recorded explicitly.

For an authenticated command-line download and hash check, run the repository script:

```powershell
.\scripts\install_from_release.ps1 -Tag v0.1.0-rc.1 -DownloadDirectory D:\Downloads\Renigma -Gpu
```

It uses `gh auth login` credentials. Add `-DownloadOnly` to save the installer, or `-Silent` for a silent install. You can also download the portable ZIP, extract the whole folder, and run `RenigmaWorkbench.exe`. Keep its `_internal` folder alongside the executable.

Results default to `Renigma Workbench` in the Windows user directory. To put research data on another drive:

```powershell
RenigmaWorkbench.exe --data-dir D:\ResearchRuns
```

For computers without WebView2, `--browser` opens the same offline local interface in your browser. Closing a desktop session cancels its active worker. Run exports contain input snapshots and should be shared only with authorized readers.

# The complete archive

GitHub limits each release asset to less than 2 GiB. The installer, portable ZIP, and source ZIP are available individually. The larger consolidated ZIP is also supplied as ordered `.part001`, `.part002`, and `.part003` files, with a machine-readable inventory and part hashes.

Download all parts and `github-assets.json` to one folder, then use Python 3.12:

```powershell
python .\scripts\restore_private_bundle.py D:\Downloads\Renigma
```

The script verifies each part and the reconstructed ZIP, refuses to overwrite an existing ZIP, and removes an incomplete reconstruction if verification fails. You do not need the combined archive to install the application.
