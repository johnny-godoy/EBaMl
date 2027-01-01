#!/usr/bin/env bash
# Check that the vendored Lean files are the files of their upstream commit.
#
# Each directory has the upstream commit in COMMIT. A change that EBaMl needs is in local.patch, so a reviewer sees it,
# and any other difference fails. A file that EBaMl wrote is named in the call at the end of this script.
#
# Usage: proofs/vendor/check.sh [DIRECTORY FOR THE SOURCES]   (the default is a temporary directory)
set -euo pipefail

vendor="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -gt 0 ]]; then
  sources="$1"
else
  sources="$(mktemp -d)"
  trap 'rm -rf "$sources"' EXIT
fi
status=0

# check NAME REPOSITORY PREFIX [FILE OF EBAML]...
check() {
  local name="$1" repository="$2" prefix="$3"
  shift 3
  local source="$sources/$name" commit file relative count=0
  commit="$(cat "$vendor/$name/COMMIT")"
  git init -q "$source"
  git -C "$source" fetch -q --depth 1 "https://github.com/$repository" "$commit"
  git -C "$source" checkout -q FETCH_HEAD
  if [[ -f "$vendor/$name/local.patch" ]]; then
    patch --quiet --strip 1 --directory "$source/$prefix" < "$vendor/$name/local.patch"
  fi
  while IFS= read -r file; do
    relative="${file#"$vendor/$name/"}"
    if [[ " $* " == *" $relative "* ]]; then
      continue
    fi
    count=$((count + 1))
    if ! cmp -s "$file" "$source/$prefix/$relative"; then
      echo "::error file=proofs/vendor/$name/$relative::differs from $prefix/$relative of $repository at $commit"
      status=1
    fi
  done < <(find "$vendor/$name" -name '*.lean' | sort)
  echo "$name: compared $count files with $repository at $commit"
}

check aeneas michaeljancsy/aeneas backends/lean
check lean-ieee754 tunnellm/lean-ieee754 . FP/Native/Division.lean
exit "$status"
