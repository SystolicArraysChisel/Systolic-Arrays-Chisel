# Making a release

A release has three files: `tpu_app` for Windows and for Linux, built by CI,
and the bitstreams, built with Vivado by hand (CI has no Vivado).

| File | Made by | Content |
|---|---|---|
| `tpu_app-windows-x64.zip` | CI (`.github/workflows/release.yml`) | `tpu_app.exe` with Qt and the MinGW runtime, `demo/` (models), `fpga/program.tcl` |
| `tpu_app-linux-x86_64.AppImage` | CI | the same, as one executable file (glibc 2.39 or newer: Ubuntu 24.04, Debian 13, Fedora 40...) |
| `bitstreams.zip` | you | `bitstreams/<size>/BoardTop.bit` and `config.json` for 2x2, 4x4 and 8x8 |

CI also builds both packages, and runs the host tests, on every pull request
that touches `host/`; they are under the run's artifacts.

## Steps

Release from `main`, after every pull request of the release is merged and CI
is green. Run every step from the repository root, on that commit.

1. **Build the bitstreams**. PowerShell:

   ```powershell
   foreach ($c in "2x2", "4x4", "8x8") {
       sbt "runMain tpu.board.EmitBoard $c"
       vivado -mode batch -source fpga/build.tcl -tclargs $c
   }
   ```

   Then check that every `build/<size>/BoardTop.bit` is new. If Vivado stops
   early, for example out of memory during the 8x8, `build.tcl` leaves the
   reports but keeps the old bitstream. In that case build that size again.

2. **Check them on the board.** For each size, program the bitstream, then run
   the board tests and the measurements from `host/cpp/` (set `TPU_PORT` and
   `TPU_CONFIG` as in [host/README.md](../host/README.md#on-the-board)):

   ```powershell
   vivado -mode batch -source fpga/program.tcl -tclargs 8x8
   cd host/cpp
   ./build/tpu_host_tests --gtest_filter=Board.*
   ./build/run_board; ./build/run_mlp; ./build/run_mlp demo/shapes_model.json
   ```

   The outputs of `run_board` and `run_mlp` must match `docs/data/run_*_<size>.txt`.
   If the hardware changed since the last release, refresh the synthesis
   excerpts with `bash scripts/refresh_vivado_docs.sh 2x2 4x4 8x8`, and update
   the tables of the README and of [board validation](board-validation.md) to
   match them.

3. **Pack them** in the layout the app looks for. PowerShell:

   ```powershell
   foreach ($c in "2x2", "4x4", "8x8") {
       New-Item -ItemType Directory -Force "bitstreams/$c" | Out-Null
       Copy-Item "build/$c/BoardTop.bit", "build/$c/config.json" "bitstreams/$c/"
   }
   Compress-Archive -Path bitstreams -DestinationPath bitstreams.zip -Force
   ```

   or bash:

   ```
   for c in 2x2 4x4 8x8; do mkdir -p bitstreams/$c; cp build/$c/BoardTop.bit build/$c/config.json bitstreams/$c/; done
   zip -r bitstreams.zip bitstreams
   ```

4. **Tag and push**: `git tag -a v1.0.0 -m "Final release"`, then
   `git push origin v1.0.0`. CI builds both packages and creates a **draft**
   release with them, with a generated list of the merged pull requests as its
   notes.

5. **Finish the draft** on the release page (or `gh release upload v1.0.0 bitstreams.zip`):
   attach `bitstreams.zip`, write the notes above the generated list (what is
   new since the previous release, the downloads and how to start, the main
   results), and choose between a pre-release (for example the MVP,
   `v1.0.0-beta`) and the latest release. Then publish.

## Where the app looks for its files

The app finds its models and `program.tcl` next to its executable, and opens
**Program FPGA...** on a `bitstreams/` folder beside the app (beside the
`.AppImage` file on Linux). Built from the source tree, it falls back to
`host/cpp/demo/`, `fpga/program.tcl` and `build/`. The lookup is in
`host/cpp/gui/paths.cpp`.
