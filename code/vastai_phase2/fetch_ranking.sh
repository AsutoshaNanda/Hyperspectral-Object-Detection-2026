#!/usr/bin/env bash
# Try the exact ranking file every 3 minutes; when Kaggle serves it (302 to storage), download
# ONLY that file via the signed URL (Kaggle CLI is throttled here) and unzip.
set -uo pipefail
DEST="<project-folder>/Resources/hod_data/ranking"
mkdir -p "$DEST"
while :; do
  python3 - "$DEST/signed_url.txt" <<'EOF'
import os, sys, urllib.request
out = sys.argv[1]
tok = open(os.path.expanduser('~/.kaggle/access_token')).read().strip()
class N(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
req = urllib.request.Request('https://www.kaggle.com/api/v1/competitions/data/download/'
                             'hyperspectral-object-detection-challenge-2026/ranking_images.zip')
req.add_header('Authorization', 'Bearer ' + tok)
try:
    urllib.request.build_opener(N).open(req)
except urllib.error.HTTPError as e:
    loc = e.headers.get('Location')
    if loc:
        open(out, 'w').write(loc)
EOF
  [ -s "$DEST/signed_url.txt" ] && break
  echo "[$(date -u +%H:%M)] not available yet"
  sleep 180
done
echo "[$(date -u +%H:%M)] available, downloading"
cd "$DEST" && curl -sS -L -o ranking_images.zip "$(cat signed_url.txt)" && /bin/ls -la ranking_images.zip
unzip -q -o ranking_images.zip && echo UNZIP_OK
echo "png count: $(find "$DEST" -name '*.png' | wc -l)"
echo RANKING_READY
