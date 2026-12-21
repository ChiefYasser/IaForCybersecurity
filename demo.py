"""One command that drives the whole section 9 demonstration, for screen recording.

The five steps of section 9 normally mean running five separate commands and explaining
what each one did. On a recording that is dead air. This runs them in order, prints a
banner before each step saying what is about to happen and which requirement it answers,
and pauses between steps so the narration has room.

    python demo.py                 # paced for recording, pauses between steps
    python demo.py --fast          # no pauses, for checking it still works
    python demo.py --step 3        # run a single step

The attack is a replay of an authorised dataset and every response is simulated. Nothing
here touches a live host, which is the point: the laboratory rule holds even in the demo.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "blue" / "data" / "demo_trace"

BLUE = "\033[94m"
RED = "\033[91m"
GREEN = "\033[92m"
GREY = "\033[90m"
BOLD = "\033[1m"
OFF = "\033[0m"


def banner(number: int, team: str, title: str, requirement: str, says: str) -> None:
    colour = RED if team == "RED" else BLUE
    print()
    print(f"{colour}{BOLD}{'=' * 78}{OFF}")
    print(f"{colour}{BOLD}  STEP {number}  [{team} TEAM]  {title}{OFF}")
    print(f"{colour}  cahier: {requirement}{OFF}")
    print(f"{colour}{BOLD}{'=' * 78}{OFF}")
    print(f"{GREY}  {says}{OFF}")
    print()


def run(command: list[str], label: str) -> bool:
    """Run one step and report plainly whether it worked."""
    print(f"{GREY}  $ {' '.join(command)}{OFF}\n")
    result = subprocess.run(command, cwd=ROOT)
    ok = result.returncode == 0
    mark = f"{GREEN}OK{OFF}" if ok else f"{RED}FAILED{OFF}"
    print(f"\n  {label}: {mark}")
    return ok


def pause(seconds: float, enabled: bool) -> None:
    if enabled:
        time.sleep(seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true", help="No pauses; just check every step still runs.")
    parser.add_argument("--step", type=int, default=None, help="Run one step only (1 to 5).")
    parser.add_argument("--rows", type=int, default=200)
    args = parser.parse_args()

    paced = not args.fast
    python = sys.executable
    results = {}

    print()
    print(f"{BOLD}  AI Cyber Lab, end to end demonstration{OFF}")
    print(f"{GREY}  Red attacks, Blue detects, SOAR responds, the model explains itself,{OFF}")
    print(f"{GREY}  and the whole thing is then attacked again adversarially.{OFF}")
    print(f"{GREY}  Every response is simulated. Nothing touches a live host.{OFF}")
    pause(3, paced)

    steps = {}

    # ---------------------------------------------------------------- step 1
    def step1():
        banner(1, "RED", "Produce the attack traffic", "A1, section 9 step 1",
               "An authorised trace is replayed: real UNSW-NB15 attack and normal flows, "
               "rendered exactly as Suricata would have written them.")
        ok = run([python, "blue/data/replay_to_eve.py", "--rows", str(args.rows),
                  "--out", str(DEMO / "eve.json")], "attack traffic generated")
        pause(4, paced)
        return ok
    steps[1] = step1

    # ---------------------------------------------------------------- step 2
    def step2():
        banner(2, "BLUE", "The AI detectors score every flow", "C, section 9 steps 2 and 3",
               "Four models vote: logistic regression, random forest, a Keras MLP and an "
               "isolation forest. Two or more votes, or a probability above 0.85, raises an alert.")
        ok = run([python, "blue/detection/predict_alerts.py",
                  "--eve-path", str(DEMO / "eve.json"),
                  "--out-jsonl", str(DEMO / "ai_alerts.jsonl")], "flows scored")
        pause(4, paced)
        return ok
    steps[2] = step2

    # ---------------------------------------------------------------- step 3
    def step3():
        banner(3, "BLUE", "Measure the detectors against the truth", "C2, R2 caveat",
               "The replay carries the dataset's own labels, so the detectors can be scored "
               "honestly rather than demonstrated on faith.")
        attacker_ips = ",".join(f"192.0.2.{i}" for i in range(1, 13))
        ok = run([python, "blue/detection/evaluate_unseen.py",
                  "--eve-path", str(DEMO / "eve.json"),
                  "--attack-ips", attacker_ips], "detectors scored")
        pause(4, paced)
        return ok
    steps[3] = step3

    # ---------------------------------------------------------------- step 4
    def step4():
        banner(4, "BLUE", "SOAR picks a playbook and simulates the response", "D1 to D5, section 9 step 4",
               "Each alert gets a documented priority, a playbook, four simulated actions, and "
               "an audit record. A human approves; the machine never acts alone.")
        audit = DEMO / "soar_audit.jsonl"
        if audit.exists():
            audit.unlink()
        ok = run([python, "blue/soar/playbooks.py",
                  "--alerts-path", str(DEMO / "ai_alerts.jsonl"),
                  "--audit-path", str(audit),
                  "--auto-decision", "approve"], "responses simulated and logged")
        pause(4, paced)
        return ok
    steps[4] = step4

    # ---------------------------------------------------------------- step 5
    def step5():
        banner(5, "RED then BLUE", "Attack the model itself, then defend it", "E1 to E6, section 9 step 5",
               "The Red side perturbs the traffic to evade the detector while keeping the flow "
               "physically coherent. The Blue side measures the damage and the defense.")
        ok = run([python, "blue/soar/adversarial_art.py"], "adversarial evaluation complete")
        pause(3, paced)
        return ok
    steps[5] = step5

    chosen = [args.step] if args.step else [1, 2, 3, 4, 5]
    for number in chosen:
        results[number] = steps[number]()

    print()
    print(f"{BOLD}{'=' * 78}{OFF}")
    print(f"{BOLD}  RESULT{OFF}")
    print(f"{BOLD}{'=' * 78}{OFF}")
    for number, ok in results.items():
        mark = f"{GREEN}passed{OFF}" if ok else f"{RED}FAILED{OFF}"
        print(f"   step {number}: {mark}")
    if all(results.values()):
        print(f"\n{GREEN}  Every step ran.{OFF} Now open the dashboard to show the result:")
        print(f"{BOLD}     streamlit run dashboard/app.py{OFF}\n")
    else:
        print(f"\n{RED}  At least one step failed. The demo is not ready to record.{OFF}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
