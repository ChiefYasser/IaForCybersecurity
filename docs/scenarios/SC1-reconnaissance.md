# Scenario SC1: authorized reconnaissance

| Field | Content |
|---|---|
| Author and date | Yassir Nmar, 2026-11-26 |
| Hypothesis | A port scan followed by web path probing leaves traces that differ clearly from normal browsing |
| Context | First phase of an attack: finding open services and interesting pages |
| Scope: containers and network | `attacker` to `target` only, on the internal `lab` network |
| Steps and tools | 1. Nmap SYN and light service scan, ports 1 to 1000 up to 1 to 2500 plus 3000, 100 to 200 packets/s. 2. 14 to 20 GET requests to common paths, 2 to 5 requests/s maximum. Script: `lab/attacker/scenarios/sc1_recon.py` |
| Expected events | Many short flows to different ports, port scan alert, requests to unusual paths |
| Observed evidence (logs, traces) | See below |
| Limitations | See below |
| Approval | _Pending_ |

## Observed (3 runs, 2026-11-29)

| Run | Duration | Ports scanned | Flow records | HTTP events | Port scan alerts |
|---|---|---|---|---|---|
| sc1-01 | 31 s | 1,001 | 1,018 | 23 | 1 |
| sc1-02 | 33 s | 1,001 | 1,025 | 23 | 3 |
| sc1-03 | 27 s | 1,501 | 1,516 | 21 | 2 |

- The scan always includes port 3000, where the shop listens.
- Each run also produced 5 protocol anomaly events.

## Limitations

- Observations for the AI assistant are collected separately by `collect_observations.py` (read-only GET requests).
- Juice Shop answered 200 for paths such as `/.env` and `/wp-login.php`. A 200 here does not show that the file or page exists.
- The sensor rules flagged the port scan only. No alert was raised for the web path probing.
- One tool (Nmap), one target and one source address: a model could learn these particular runs rather than reconnaissance in general.
- Flow records vastly outnumber HTTP events, so class imbalance has to be handled (B3, C2).
