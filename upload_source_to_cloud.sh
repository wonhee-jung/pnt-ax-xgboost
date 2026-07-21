#!/usr/bin/env bash
set -euo pipefail

# Upload this project to a remote workspace through SSH/rsync.
#
# Required environment variables:
#   REMOTE_USER=...
#   REMOTE_HOST=...
#   REMOTE_PORT=...
#   SSH_KEY_PATH=...
#   REMOTE_ROOT=/NHNHOME/WORKSPACE/26kdca001_A/
#
# Optional:
#   REMOTE_PROJECT_DIR=/remote/path/xgboost
#   SSH_STRICT_HOST_KEY_CHECKING=no
#   SSH_USER_KNOWN_HOSTS_FILE=/dev/null
#   UPLOAD_SAMPLE_V16=1
#   UPLOAD_OUTPUTS=1
#   DELETE_REMOTE=1

: "${REMOTE_USER:?Set REMOTE_USER.}"
: "${REMOTE_HOST:?Set REMOTE_HOST.}"
: "${REMOTE_PORT:?Set REMOTE_PORT.}"
: "${SSH_KEY_PATH:?Set SSH_KEY_PATH.}"
: "${REMOTE_ROOT:?Set REMOTE_ROOT.}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_PROJECT_DIR="${REMOTE_PROJECT_DIR:-${REMOTE_ROOT%/}/xgboost}"

SSH_STRICT_HOST_KEY_CHECKING="${SSH_STRICT_HOST_KEY_CHECKING:-no}"
SSH_USER_KNOWN_HOSTS_FILE="${SSH_USER_KNOWN_HOSTS_FILE:-/dev/null}"

UPLOAD_SAMPLE_V16="${UPLOAD_SAMPLE_V16:-0}"
UPLOAD_OUTPUTS="${UPLOAD_OUTPUTS:-0}"
DELETE_REMOTE="${DELETE_REMOTE:-0}"

SSH_CMD=(
  ssh
  -i "$SSH_KEY_PATH"
  -p "$REMOTE_PORT"
  -o "StrictHostKeyChecking=$SSH_STRICT_HOST_KEY_CHECKING"
  -o "UserKnownHostsFile=$SSH_USER_KNOWN_HOSTS_FILE"
  -o "LogLevel=ERROR"
)

RSYNC_ARGS=(
  -avz
  --human-readable
  --progress
  --prune-empty-dirs
  --exclude ".git/"
  --exclude ".DS_Store"
  --exclude "__pycache__/"
  --exclude "*.pyc"
  --exclude ".pytest_cache/"
  --exclude ".mypy_cache/"
  --exclude ".ruff_cache/"
  --exclude "venv/"
  --exclude ".venv/"
  --exclude "sample/.~lock.*"
)

if [[ "$UPLOAD_SAMPLE_V16" != "1" ]]; then
  RSYNC_ARGS+=(--exclude "sample/v16/")
  RSYNC_ARGS+=(--exclude "sample/v16_training_data_design_md/")
fi

if [[ "$UPLOAD_OUTPUTS" != "1" ]]; then
  RSYNC_ARGS+=(--exclude "outputs/")
fi

if [[ "$DELETE_REMOTE" == "1" ]]; then
  RSYNC_ARGS+=(--delete)
fi

remote_mkdir_cmd="$(printf 'mkdir -p -- %q' "$REMOTE_PROJECT_DIR")"

echo "Remote: ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PROJECT_DIR}"
echo "Source: ${SCRIPT_DIR}/"
echo "UPLOAD_SAMPLE_V16=${UPLOAD_SAMPLE_V16}, UPLOAD_OUTPUTS=${UPLOAD_OUTPUTS}, DELETE_REMOTE=${DELETE_REMOTE}"

# 원격 디렉터리 생성.
# stdout/stderr를 차단해서 locale, echo, banner 등이 rsync 프로토콜에 섞이지 않게 함.
# Fix noisy remote shell for rsync.
# ~/.bashrc 안의 단독 locale 출력 줄을 주석 처리함.
"${SSH_CMD[@]}" "${REMOTE_USER}@${REMOTE_HOST}" '
  if [ -f ~/.bashrc ] && grep -qE "^[[:space:]]*locale[[:space:]]*$" ~/.bashrc; then
    cp ~/.bashrc ~/.bashrc.bak_before_rsync
    sed -i "s/^[[:space:]]*locale[[:space:]]*$/# locale  # disabled for rsync clean shell/" ~/.bashrc
  fi
' >/dev/null 2>&1

# rsync 실행.
# --rsync-path를 통해 원격 shell 초기화 출력이 있어도 rsync 자체 실행 명령을 명확히 지정.
rsync "${RSYNC_ARGS[@]}" \
  -e "${SSH_CMD[*]}" \
  --rsync-path="env -i PATH=/usr/bin:/bin LANG=C LC_ALL=C rsync" \
  "${SCRIPT_DIR}/" \
  "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PROJECT_DIR}/"

echo "Upload complete."