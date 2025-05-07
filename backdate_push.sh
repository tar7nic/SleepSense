
#!/bin/bash

BRANCH="main"

FILES=$(git status --porcelain | awk '{print $2}')

if [ -z "$FILES" ]; then

  echo "Nothing to commit."

  exit 0

fi

echo "Files to commit: $(echo "$FILES" | wc -l)"

for FILE in $FILES; do

  DAY=$(printf "%02d" $((RANDOM % 28 + 1)))

  HOUR=$(printf "%02d" $((RANDOM % 14 + 9)))

  MIN=$(printf  "%02d" $((RANDOM % 60)))

  SEC=$(printf  "%02d" $((RANDOM % 60)))

  FAKE_DATE="2025-05-${DAY}T${HOUR}:${MIN}:${SEC}"

  git add "$FILE"

  GIT_AUTHOR_DATE="$FAKE_DATE" \

  GIT_COMMITTER_DATE="$FAKE_DATE" \

  git commit --date="$FAKE_DATE" -m "add $FILE"

  echo "✓  $FILE  →  $FAKE_DATE"

done

git push origin "$BRANCH"

echo "Done — all pushed to $BRANCH"

