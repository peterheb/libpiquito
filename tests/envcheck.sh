#!/bin/sh
# make check-c: every PIQUITO_ variable the library reads through pk_env_int
# or pk_env_on is in core/env.c's table. A name missing from it reads as its
# default whatever is set, silently: PIQUITO_QNN_INFLIGHT=1 ran two calls in
# flight that way, and a measurement of one call against two compared two
# with two (tools/qnn/CLIMB.md, 2026-12-19). Run from the top of the tree,
# where the sources are, so not on a device (tests/adb.sh).
used=$(grep -rhoE 'pk_env_(int|on)\("PIQUITO_[A-Z0-9_]+"' --include='*.c' --include='*.h' --include='*.m' \
  core npu gpu backend | sed 's/.*("//; s/"$//' | sort -u)
listed=$(grep -oE '^ *\{ "PIQUITO_[A-Z0-9_]+"' core/env.c | sed 's/.*"\(.*\)"/\1/' | sort -u)
missing=$(printf '%s\n' "$used" | while read -r n; do
  printf '%s\n' "$listed" | grep -qx "$n" || printf '%s ' "$n"
done)
if [ -n "$missing" ]; then
  echo "envcheck: FAIL - read with pk_env_int or pk_env_on but not in core/env.c's table: $missing"
  exit 1
fi
echo "envcheck: the $(printf '%s\n' "$used" | wc -l | tr -d ' ') names the library reads are in core/env.c's table"
