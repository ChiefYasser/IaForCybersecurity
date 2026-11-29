# Scenario SC2: simulated repeated failed logins

| Field | Content |
|---|---|
| Author and date | Yassir Nmar, 2026-11-26 |
| Hypothesis | Repeated failed logins can be told apart from an occasional typo by their frequency and proportion, not by a single event |
| Context | Password guessing against a web login |
| Scope: containers and network | `attacker` to `target` only, on the internal `lab` network. Invented `@lab.local` accounts, random wrong passwords |
| Steps and tools | 30 to 80 POST requests to `/rest/user/login`, 1 to 4 requests/s maximum. The script stops if a login succeeds. Script: `lab/attacker/scenarios/sc2_failed_logins.py` |
| Expected events | A series of HTTP 401 responses and one alert for each |
| Observed evidence (logs, traces) | See below |
| Limitations | See below |
| Approval | _Pending_ |

## Observed (3 runs, 2026-11-29)

| Run | Duration | Attempts | Successful | HTTP 401 | Failed login alerts |
|---|---|---|---|---|---|
| sc2-01 | 20 s | 37 | 0 | 37 | 37 |
| sc2-02 | 23 s | 35 | 0 | 35 | 35 |
| sc2-03 | 16 s | 34 | 0 | 34 | 34 |

## Comparison with normal traffic

The ten normal runs (45 to 86 s) raised 1 to 5 failed login alerts each from simulated typos.
The current rule therefore alerts on innocent visitors too. Failed logins per time window, or their share
of all requests, are candidate features.

## Limitations

- A random share of requests opens a new connection, so flow counts vary a lot between runs.
- No real password list, distributed sources or slow attack is simulated.
- The attack is much more regular than a real one could be, which may make detection look better than it is.
