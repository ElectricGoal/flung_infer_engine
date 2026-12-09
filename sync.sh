#!/usr/bin/env bash
# Sync this repo to the laptop and optionally run a command there: FLUNG_HOST=user@host ./sync.sh ['cmd']
set -e
HOST=${FLUNG_HOST:?set FLUNG_HOST=user@host}
DIR=Workspace/flung_infer_engine
rsync -a --exclude models/ --exclude golden/ --exclude eval/ --exclude env/ --exclude .venv/ --exclude .git/ --exclude out/ --exclude build/ "$(dirname "$0")/" "$HOST:$DIR/"
[ -n "$1" ] && ssh "$HOST" "bash -lc 'cd ~/$DIR; export PATH=${FLUNG_REMOTE_PATH:-\$PATH}; $1'"
true
