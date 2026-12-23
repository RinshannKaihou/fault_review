#!/usr/bin/env bash
# Called under the checkout's fault-catalog.lock by scan, audit and RAG.
# Keep tools/fault_sync_main.sh in both catalogs and the Hermes copy identical.
set -euo pipefail
block() { echo "BLOCKED: $PWD: $*" >&2; exit 1; }
check_tree() {
    local dirty
    [[ $(git symbolic-ref -q HEAD) == refs/heads/main ]] || block 'not on main'
    [[ $(git rev-parse --symbolic-full-name '@{upstream}' 2>/dev/null) == refs/remotes/origin/main ]] || block 'upstream is not origin/main'
    dirty=$(git status --porcelain -uall) || block 'git status failed'
    [[ -z $dirty ]] || block 'dirty worktree or index'
}
check_tree
base=$(git rev-parse HEAD)
git fetch -q origin main || block 'fetch failed'
tip=$(git rev-parse refs/remotes/origin/main)
[[ $(git rev-parse FETCH_HEAD) == "$tip" ]] || block 'stale origin/main'
if [[ $base != "$tip" ]]; then
    if ! git merge-base --is-ancestor "$base" "$tip"; then
        if git merge-base --is-ancestor "$tip" "$base"; then block 'unpushed commits ahead of origin/main'; fi
        block 'diverged from origin/main or unknown ancestry'
    fi
    check_tree
    [[ $(git rev-parse HEAD) == "$base" ]] || block 'HEAD changed during fetch'
    git merge --ff-only --no-autostash --no-overwrite-ignore --quiet "$tip" || block 'fast-forward failed'
fi
check_tree
[[ $(git rev-parse HEAD) == "$tip" && $(git rev-parse refs/remotes/origin/main) == "$tip" ]] || block 'origin/main verification failed'
