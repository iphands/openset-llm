# myscripts/lib.sh: shared by build, run and publish. Sourced, not run.
# shellcheck shell=bash disable=SC2034  # the variables are used by the scripts that source this
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${IMAGE:-iphands/openset-llm}      # Docker Hub: <user>/<repo>
VARIANT=qwen4                            # tags are $VARIANT-<commit> (never moves) and $VARIANT (the newest)
read -r -a DOCKER <<<"${DOCKER:-docker}" # DOCKER="sudo docker" or DOCKER=podman

die() { printf '## %s\n' "$@" >&2; exit 1; }

command -v "${DOCKER[0]}" >/dev/null || die "${DOCKER[0]} not found (set DOCKER=...)."
git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 || die "$ROOT is not a git checkout: the image tag is the commit."

SHA=$(git -C "$ROOT" rev-parse HEAD)
# untracked files count: a new kernel or patch that is not committed yet is still built into the image
if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all)" ]; then DIRTY=1; else DIRTY=0; fi
TAG_COMMIT=$IMAGE:$VARIANT-${SHA:0:7}    # what publish pushes: built from exactly this commit
TAG_LOCAL=$TAG_COMMIT
[ "$DIRTY" = 0 ] || TAG_LOCAL=$TAG_COMMIT-dirty   # a build of uncommitted work: for testing here, never published
TAG_MOVING=$IMAGE:$VARIANT

dry=0; [ "${DRY_RUN:-0}" != 1 ] || dry=1
run() {   # print the command; run it unless DRY_RUN=1
  printf '+'; printf ' %q' "$@"; printf '\n'
  [ "$dry" = 1 ] || "$@"
}
