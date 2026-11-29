"""SC2: simulated repeated failed logins using invented accounts only."""
from common import setup

rng, client = setup(__doc__)

accounts = [f"fake{rng.randrange(10000):04d}@lab.local" for _ in range(rng.randint(1, 5))]
attempts = rng.randint(30, 80)
rate = rng.uniform(1, 4)
succeeded = 0
for number in range(attempts):
    body = {"email": rng.choice(accounts), "password": f"wrong-{rng.randrange(10**8):08d}"}
    if client.request("POST", "/rest/user/login", rate, json=body).status_code == 200:
        succeeded += 1
        break  # an invented account must never log in
print(f"{attempts} attempts planned on {len(accounts)} invented accounts, {succeeded} successful logins")
raise SystemExit(1 if succeeded else 0)
