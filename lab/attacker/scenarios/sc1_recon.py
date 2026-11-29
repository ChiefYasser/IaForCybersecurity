"""SC1: authorized reconnaissance of the lab target (port scan, then web paths)."""
import subprocess

from common import MAX_PACKET_RATE, TARGET_HOST, setup

PATHS = [
    "/", "/robots.txt", "/.well-known/security.txt", "/sitemap.xml", "/ftp", "/api", "/api-docs/",
    "/rest/admin/application-version", "/rest/admin/application-configuration", "/rest/languages",
    "/metrics", "/administration", "/login", "/backup", "/config", "/.env", "/.git/HEAD",
    "/server-status", "/phpmyadmin", "/wp-login.php",
]

rng, client = setup(__doc__)

last_port = rng.randrange(1000, 2501, 500)
rate = rng.randint(100, MAX_PACKET_RATE)
command = ["nmap", "-sS", "-sV", "--version-light", "-p", f"1-{last_port},3000", "--max-rate", str(rate), TARGET_HOST]
print(" ".join(command), flush=True)
subprocess.run(command, check=True, timeout=180)

http_rate = rng.uniform(2, 5)
for path in rng.sample(PATHS, k=rng.randint(14, len(PATHS))):
    client.request("GET", path, http_rate)
