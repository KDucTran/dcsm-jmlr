#!/usr/bin/env bash
# Push this initialized Git repository to GitHub.
# Usage:
#   bash push_to_github.sh
# or with a custom remote URL:
#   bash push_to_github.sh https://github.com/<username>/<repo>.git
set -euo pipefail

REMOTE_URL="${1:-https://github.com/kimphuctran/dcsm-jmlr.git}"
cd "$(dirname "$0")"

if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "$REMOTE_URL"
else
    git remote add origin "$REMOTE_URL"
fi

git branch -M main
echo "Pushing branch 'main' to $REMOTE_URL ..."
git push -u origin main
