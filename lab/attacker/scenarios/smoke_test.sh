#!/bin/sh
# Checks that the lab works. This is not one of the two graded scenarios.
# The destination is fixed to the lab's own target container.
set -eu
URL=http://target:3000

echo "1/4 Waiting for the target..."
i=0
until curl -sf -o /dev/null "$URL"; do
  i=$((i + 1))
  [ "$i" -lt 60 ] || { echo "Target did not answer" >&2; exit 1; }
  sleep 2
done

echo "2/4 One normal request"
curl -s -o /dev/null -w "HTTP %{http_code}\n" "$URL/"

echo "3/4 One failed login with a fake account"
curl -s -o /dev/null -w "HTTP %{http_code}\n" -H "Content-Type: application/json" \
  -d '{"email":"nobody@lab.local","password":"wrong"}' "$URL/rest/user/login"

echo "4/4 Small port scan of the target"
nmap -p 1-1000,3000 --max-rate 200 target

echo "Done. Check data/logs/eve.json or the dashboard."
