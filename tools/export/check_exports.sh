#!/usr/bin/env bash
# Fail if regenerated exports differ from the committed ones. .gz files are compared by their
# content: the compressed bytes depend on the zlib build, not on the data.
set -euo pipefail
status=0
while IFS= read -r file; do
  if [[ "$file" == *.gz ]]; then
    if ! cmp -s <(git show "HEAD:$file" | gzip -dc) <(gzip -dc "$file"); then
      echo "::error file=$file::content differs from the committed export"; status=1
    fi
  else
    git --no-pager diff -- "$file"; echo "::error file=$file::differs from the committed export"; status=1
  fi
done < <(git diff --name-only -- src/Openlayer.Guardrails/Resources tests/parity/fixtures)
exit $status
