#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
generator=${SYNTHDATA:-"$PWD/../../bin/synthdata"}
precision=${1-double}
if (( $# > 1 )) || [[ ! $precision =~ ^(double|float|int64|int32|int16)$ ]]; then
  printf 'Usage: gen.sh [double|float|int64|int32|int16]\n' >&2
  exit 1
fi
if [[ ! -x $generator ]]; then
  printf 'Missing %s. Run make synthdata at the SkyRay root or set SYNTHDATA.\n' "$generator" >&2
  exit 1
fi

export LC_ALL=C
seed=20260224
sizes=(1 2 4 6 8)
dimensions=(3 6 12 24 4 8 16)
partial=''
trap 'if [[ -n $partial ]]; then rm -f -- "$partial"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p -- "$precision"
for distribution in AC CO UI; do
  for dim in "${dimensions[@]}"; do
    for size in "${sizes[@]}"; do
      printf -v filename '%s/%s%02dD%02dM.csv' "$precision" "$distribution" "$dim" "$size"
      if [[ -f $filename ]]; then
        printf 'Skipping %s\n' "$filename"
        continue
      fi

      printf 'Generating %s\n' "$filename"
      partial=$(mktemp -- "$filename.part.XXXXXX")
      if ! "$generator" "$distribution" "$dim" "$((size * 1000000))" "$precision" --seed "$seed" > "$partial"; then
        printf 'Failed to generate %s\n' "$filename" >&2
        exit 1
      fi
      mv -nT -- "$partial" "$filename"
      if [[ -f $partial ]]; then rm -f -- "$partial"; fi
      partial=''
    done
  done
done
