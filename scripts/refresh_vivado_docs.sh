#!/usr/bin/env bash
# Copies the Vivado report excerpts of build/<size> (written by fpga/build.tcl)
# into docs/data/vivado_<size>/, with the build machine's name and the absolute
# paths removed. From the repository root:
#   bash scripts/refresh_vivado_docs.sh 2x2 4x4 8x8
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root="$(pwd -W 2>/dev/null || pwd)/"   # Vivado writes Windows paths on Windows
clean() { sed -e "s#${root}##g" -e 's#^\(| Host *: \).*#\1(build machine)#' -e 's/\r$//'; }
for c in "$@"; do
  src=build/$c
  dst=docs/data/vivado_$c
  mkdir -p "$dst"
  clean < "$src/summary.txt" > "$dst/summary.txt"
  for f in power.rpt utilization.rpt utilization_hier.rpt; do
    clean < "$src/reports/$f" > "$dst/$f"
  done
  grep -E "Slack \(|  Source:|  Destination:|  Requirement:|  Data Path Delay:" \
    "$src/reports/timing_paths.rpt" | head -6 | clean > "$dst/critical_path.txt"
  # Block RAM and distributed RAM mapping tables from the synthesis log.
  awk '/Block RAM: Final Mapping Report/{p=1} p{print} p&&/Distributed RAM/{d=1} d&&/^\+/{n++} n==3{exit}' \
    "$src/vivado.log" | grep -v '^[[:space:]]*$' | clean > "$dst/ram_mapping.txt"
  echo "$c: $(grep LUT "$dst/summary.txt")"
done
