#!/bin/bash
# Download the trained models from the GitHub release of this repository (public, no sign-in needed)
# and put them where the code looks for them. Each file is checked against its SHA-256.
#
#   scripts/fetch_assets.sh            # everything (about 115 MB)
#   scripts/fetch_assets.sh --no-det   # skip the 52 MB detector (only needed for live play)
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${ASSETS_REPO:-sjdoane/clash-royale-project}     # GitHub repository that holds the release
TAG=${ASSETS_TAG:-v3}
BASE="https://github.com/$REPO/releases/download/$TAG"
command -v curl >/dev/null || { echo "fetch_assets.sh: curl not found" >&2; exit 1; }
if command -v shasum >/dev/null; then SHA="shasum -a 256"; else SHA=sha256sum; fi

# release file                  sha256                                                            destination
ASSETS="
final_ep0686969.pth  06e10c1f6a6521bcd4f01fd28e88db90b56e29ed90928b43d9e496af3aad0e67   checkpoints/final/ep0686969.pth
demo_final.pth       f1ec3c2f356801b7f8c073914222a1e8306270504e9257c7a290cdc58832a685    checkpoints/demo_final.pth
il_g3j_L13_ep4.pth   4e1abcc3eb59d6fe453433206c0aa135caf68f0a29b2e80e07c3342cd83b5d39      checkpoints/il_g3j_L13_ep4.pth
clone_all3j_ep5.pth  60938004b9f464722f6dd22080eddeb57bcc66c6fac349e63d20edb9c50dc3be   checkpoints/clone_all3j_ep5.pth
detector_r6.pt       54b62188709c592c9c92ad24bb0a91f4f06c21f40a7593764bb122173a96aae0     data/det/runs/r6/weights/best.pt
"
echo "$ASSETS" | while read -r name sum dest; do
    [ -z "$name" ] && continue
    [ "$name" = detector_r6.pt ] && [ "${1:-}" = "--no-det" ] && continue
    if [ -s "$dest" ] && [ "$($SHA "$dest" | cut -d' ' -f1)" = "$sum" ]; then echo "have $dest"; continue; fi
    mkdir -p "$(dirname "$dest")"
    curl -fL --retry 3 -o "$dest.part" "$BASE/$name"
    got=$($SHA "$dest.part" | cut -d' ' -f1)
    if [ "$got" != "$sum" ]; then rm -f "$dest.part"; echo "fetch_assets.sh: $name: SHA-256 $got, expected $sum" >&2; exit 1; fi
    mv "$dest.part" "$dest"; echo "got  $dest"
done
echo "done. Next: scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/final/ep0686969.pth --out result.json"
