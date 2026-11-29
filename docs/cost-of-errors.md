# Cost of false negatives and false positives (requirement C1)

C1 asks us to "expliquer le cout des faux negatifs et des faux positifs dans le
contexte etudie". This is that explanation, and it is also where the numbers used by
the SOAR and by the reinforcement learning agent come from, so the two are consistent
rather than invented separately.

## The context

The lab is one deliberately vulnerable web application (OWASP Juice Shop) watched by
one Suricata sensor, with a single analyst reviewing what the detector raises. Our
responses are simulated, and every containment action needs a human approval before it
is recorded as executed. That last point matters for the cost argument: a false
positive here costs analyst attention, not an outage, because nothing is blocked
automatically.

## The two errors

**A false negative is an attack we called normal.** The attacker keeps going and
nothing in the chain fires: no alert, no priority, no playbook, no audit entry. Our
sensor is the only thing watching this target, so a miss is not caught later by
another control. The cost is open ended, because it is the cost of whatever the
attacker does next.

**A false positive is normal traffic we called an attack.** It costs one analyst
review. The analyst opens the ticket, looks at the flow, rejects the action, and the
rejection is written to the audit log. Nothing is blocked, so no user is affected.

The two are not symmetric, and the asymmetry is bounded. One wasted review is
recoverable. One missed intrusion may not be. But false positives are not free either:
an analyst who reviews hundreds of useless alerts stops reading them carefully, and the
real one gets approved or rejected without thought. That is alert fatigue, and it turns
a precision problem into a recall problem.

## Putting numbers on it

`blue/soar/rl_triage.py` encodes this trade as the reward table its agent optimises:

| | attack | benign |
|---|---|---|
| ignore | **-10** | +1 |
| analyze | +4 | -1 |
| escalate | +10 | -6 |

Ignoring a real attack is the worst outcome at -10. Wasting an investigation on benign
traffic is -1, ten times cheaper. Escalating benign traffic is -6, because a false
escalation pulls in a second person and is the main driver of alert fatigue.

These weights are a declared modelling choice, not a measurement. They encode a policy
we can defend: **we would rather read ten useless alerts than miss one intrusion, but
we would not rather read a hundred.**

## What follows from it

- **Recall is the primary metric, precision is the budget.** We accept low precision to
  keep recall high, but only up to the point where the analyst can still keep up.
- **Accuracy is not reported on its own** (C2). After deduplication the test set is
  about 38 percent attack, so a classifier that answers "normal" every time scores
  around 62 percent accuracy while catching nothing.
- **The threshold is an explicit choice.** `train_baselines.py` maximises F1 by
  default, which lands the Suricata profile near a 43 percent false positive rate.
  `--max-fpr` restricts the search to a false positive budget. Whichever is used, the
  resulting false positive rate is written into the metrics report, so the operating
  point is never invisible.
- **An anomaly score is never on its own treated as proof** (C3). Isolation Forest
  output is one vote among four in the ensemble, and the SOAR records
  `is_anomaly` separately from `is_attack`. The S5 incident described in
  [contribution-abdellah.md](contribution-abdellah.md) is what happens when that rule
  is broken: an always-positive anomaly detector scored F1 0.9995 and looked like the
  best model in the project.
- **The cost of a missed attack is why responses stay simulated.** If automated
  blocking were live, a false positive would cost an outage instead of a review, the
  asymmetry would narrow, and the thresholds above would have to change.
