"""Baseline: ordinary browsing with an occasional login typo."""
from common import setup

PAGES = [
    "/", "/rest/products/search?q=apple", "/rest/products/search?q=juice", "/rest/products/search?q=lemon",
    "/api/Challenges/?name=Score%20Board", "/rest/languages", "/api/Quantitys/",
    "/rest/admin/application-configuration", "/assets/public/images/JuiceShop_Logo.png", "/favicon.ico",
]

rng, client = setup(__doc__)

for _ in range(rng.randint(40, 80)):
    if rng.random() < 0.07:
        client.request("POST", "/rest/user/login", 1, json={"email": "visitor@lab.local", "password": "typo"})
    else:
        client.request("GET", rng.choice(PAGES), rng.uniform(0.4, 2.5))
