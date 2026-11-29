"""Part of SC1: GET a fixed list of paths and print what came back, one JSON object per line.

Input for the AI assistant (red/assistant/assistant.py). Read-only requests to the lab target.
"""
import difflib
import json
import sys

from common import setup

PATHS = """/ /robots.txt /sitemap.xml /.well-known/security.txt /security.txt /.env /.env.bak /.git/HEAD
/.git/config /config /config.json /backup /backup.zip /db.sql /dump.sql /admin /administration /login
/register /server-status /phpmyadmin /wp-login.php /wp-admin /ftp /ftp/legal.md /ftp/acquisitions.md
/ftp/package.json.bak /ftp/coupons_2013.md.bak /ftp/eastere.gg /ftp/incident-support.kdbx
/ftp/announcement_encrypted.md /ftp/suspicious_errors.yml /encryptionkeys /encryptionkeys/jwt.pub
/encryptionkeys/premium.key /support/logs /metrics /api /api-docs/ /api/Products /api/Challenges
/api/Users /api/Feedbacks /api/Quantitys /api/SecurityQuestions /api/Complaints /rest/languages
/rest/products/search?q= /rest/captcha /rest/memories /rest/user/whoami /rest/basket/1
/rest/admin/application-version /rest/admin/application-configuration /rest/track-order/1
/rest/repeat-notification /rest/saveLoginIp /video /redirect /promotion /snippets /snippets/fixes
/assets/i18n/en.json /assets/public/images/JuiceShop_Logo.png /main.js /runtime.js /vendor.js /styles.css
/favicon.ico /does-not-exist /old /test /debug /logs /uploads /static /graphql /swagger.json""".split()

rng, client = setup(__doc__)
sys.stdout, report = sys.stderr, sys.stdout  # keep request logging out of the data

# What the shop answers for a page that cannot exist.
fallback = client.request("GET", f"/missing-{rng.randrange(10**9)}", 4).text[:4000]
for path in PATHS:
    response = client.request("GET", path, 4)
    body = response.content[:4000].decode("utf-8", errors="replace")
    print(json.dumps({
        "path": path,
        "status": response.status_code,
        "content_type": response.headers.get("Content-Type", ""),
        "length": len(response.content),
        "similarity_to_missing_page": round(difflib.SequenceMatcher(None, fallback, body, autojunk=False).quick_ratio(), 4),
        "body_start": body[:1500],
    }), file=report, flush=True)
