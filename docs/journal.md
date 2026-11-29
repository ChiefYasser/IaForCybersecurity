# Progress and contribution journal

Keep abandoned ideas and failures too, with what they taught us.

| Day | Member | Task ID | Done | Problems or abandoned ideas |
|---|---|---|---|---|
| 2026-11-29 | Abdellah | B3 / 7.6 | Q-learning triage mini-experiment: 27 discrete states (gravite, confiance, cout), 3 actions, reference policy taken from the P1/P2/P3 rule in playbooks.py. Agent beats the rule, 26.5% to 3.9% missed attacks. | First version of the comparison chart claimed "only the learned policy keeps both errors low". That was false: "always analyze" also reaches 0% on both, it just costs 100% analyst load. Added analyst load as a third series instead of dropping the inconvenient baseline. |
| 2026-11-29 | Abdellah | E5 / E6 | ART adversarial evaluation and defense. Targeted PGD takes recall from 0.929 to 0.004; ART adversarial training plus input repair restores it to 0.993. | First attempt used an untargeted attack, which raised recall instead of lowering it, because it flips benign rows into attacks too. Switched to a targeted attack towards the benign class, applied only to attack rows. Also had to add an ART feature mask: without it FGSM edited 159 of 164 columns including the one-hot protocol flags, which breaks E3. |
| 2026-11-29 | Abdellah | D4 | Four simulated action types (ticket, analysis request, mock block, analyst escalation) with the human-in-the-loop gate, written into the audit log. | None. |
| 2026-11-29 | Abdellah | Bonus 8 | Learned RL policy wired into the dashboard as an advisory panel, plus a full policy table. | The dashboard container only mounts data/logs, so the policy file was invisible inside Docker. Added a read-only mount of blue/soar/reports and made the log paths overridable by environment variable so the app can also run straight from a clone. |
| 2026-11-29 | Abdellah | tests | 100 tests over the RL experiment, the ART defense, the playbooks and the dashboard. | Noticed while writing them that prioritize_alert is duplicated in playbooks.py and dashboard/app.py. Did not merge them, since the dashboard image only copies app.py, but added a test that asserts the two stay in agreement. |
