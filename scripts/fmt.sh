#!/bin/bash
# Every source file in the tree in its language's standard form, as the
# Piquito app's scripts/fmt.sh keeps the app's: run before each commit.
#
#     scripts/fmt.sh            format in place
#     scripts/fmt.sh --check    change nothing; list what isn't formatted,
#                               and exit 1 if anything isn't
#
# Each formatter at its defaults, pinned as the app pins them: prettier for
# JavaScript, CSS, HTML, JSON and Markdown (what it leaves alone is in
# .prettierignore), cargo fmt for Rust, ruff for Python, gofmt for Go. C has
# none. A formatter this machine has no way to run is said and skipped,
# never silently.
set -u
cd "$(dirname "$0")/.."

PRETTIER=prettier@3.6.2
RUFF=ruff@0.14.3

check=0
[ "${1:-}" = "--check" ] && check=1
bad=0
skip() { echo "fmt: $1 skipped: $2" >&2; }

# JavaScript, CSS, HTML, JSON, Markdown
web=$(git ls-files '*.js' '*.mjs' '*.css' '*.html' '*.json' '*.md')
if [ -n "$web" ]; then
  if command -v npx >/dev/null; then
    if [ $check = 1 ]; then npx --yes $PRETTIER --check --log-level warn $web || bad=1
    else npx --yes $PRETTIER --write --log-level warn $web; fi
  else skip prettier "no npx (Node.js)"; fi
fi

# Rust, each package
rust=$(git ls-files '*Cargo.toml')
if [ -n "$rust" ]; then
  if command -v cargo >/dev/null; then
    for m in $rust; do
      if [ $check = 1 ]; then cargo fmt --manifest-path "$m" --check >/dev/null || { echo "fmt: Rust ($m)"; bad=1; }
      else cargo fmt --manifest-path "$m"; fi
    done
  else skip Rust "no cargo"; fi
fi

# Python
py=$(git ls-files '*.py')
if [ -n "$py" ]; then
  if command -v uvx >/dev/null; then
    if [ $check = 1 ]; then uvx -q $RUFF format --check $py || bad=1
    else uvx -q $RUFF format -q $py; fi
  else skip Python "no uvx (uv)"; fi
fi

# Go
go=$(git ls-files '*.go')
if [ -n "$go" ]; then
  if command -v gofmt >/dev/null; then
    if [ $check = 1 ]; then
      out=$(gofmt -l $go)
      [ -z "$out" ] || { echo "$out" | sed 's/^/fmt: /'; bad=1; }
    else gofmt -w $go; fi
  else skip Go "no gofmt"; fi
fi

exit $bad
