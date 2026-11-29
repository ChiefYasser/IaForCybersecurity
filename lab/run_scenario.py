"""Run lab scenarios and save one labelled trace per run in data/traces/.

Usage (from the repository root, lab running):
    python lab/run_scenario.py normal sc1 sc2 --runs 3
"""
import argparse
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVE = ROOT / "data" / "logs" / "eve.json"
OUT = ROOT / "data" / "traces"
SCENARIOS = {  # name: (script, label)
    "normal": ("normal_traffic.py", "normal"),
    "sc1": ("sc1_recon.py", "reconnaissance"),
    "sc2": ("sc2_failed_logins.py", "failed_logins"),
}
FIELDS = ["run_id", "scenario", "label", "seed", "start", "end", "attacker_ip", "events", "alerts", "exit_code"]


def attacker(*command, capture=True):
    return subprocess.run(["docker", "compose", "exec", "-T", "attacker", *command],
                          cwd=ROOT, capture_output=capture, text=True)


def now():
    """Time taken from the lab itself, so it matches the sensor's clock."""
    result = attacker("date", "-u", "+%Y-%m-%dT%H:%M:%S.%6N+0000")
    result.check_returncode()
    return parse(result.stdout.strip())


def parse(stamp):
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%f%z")


def extract(start, end, ip):
    """Events from this run: attacker traffic that began between start and end."""
    selected = []
    with EVE.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ip not in (event.get("src_ip"), event.get("dest_ip")):
                continue
            # Flow records are written after the connection closes, so use their start time.
            stamp = event.get("flow", {}).get("start") if event.get("event_type") == "flow" else event.get("timestamp")
            if stamp and start <= parse(stamp) <= end:
                selected.append(event)
    return selected


def write_labelled(rows):
    """All runs in one file with label 0/1, readable by blue/detection/evaluate_unseen.py."""
    with (OUT / "labelled.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            with (OUT / f"{row['run_id']}.jsonl").open(encoding="utf-8") as trace:
                for line in trace:
                    event = json.loads(line)
                    event.update(label=int(row["label"] != "normal"), run_id=row["run_id"])
                    print(json.dumps(event), file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="+", choices=SCENARIOS)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--settle", type=int, default=90, help="seconds to wait for the sensor to write flows")
    args = parser.parse_args()

    ip = attacker("hostname", "-i")
    if ip.returncode:
        raise SystemExit("The lab is not running. Start it with: docker compose up -d")
    ip = ip.stdout.split()[0]
    sensor = subprocess.run(["docker", "compose", "ps", "--status", "running", "--services"],
                            cwd=ROOT, capture_output=True, text=True).stdout.split()
    if "sensor" not in sensor:
        raise SystemExit("The sensor is not running. Check: docker compose logs sensor")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.csv"
    done = []
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as f:
            done = list(csv.DictReader(f))

    pending = []
    for name in args.scenarios:
        script, label = SCENARIOS[name]
        for _ in range(args.runs):
            seed = 1 + sum(row["scenario"] == name for row in done + pending)
            run_id = f"{name}-{seed:02d}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
            print(f"\n=== {run_id} ===", flush=True)
            attacker("true").check_returncode()
            start = now()
            code = attacker("python", f"/scenarios/{script}", "--seed", str(seed), capture=False).returncode
            end = now()
            pending.append(dict(run_id=run_id, scenario=name, label=label, seed=seed, start=start.isoformat(),
                                end=end.isoformat(), attacker_ip=ip, exit_code=code))
            time.sleep(2)  # keeps consecutive runs apart

    print(f"\nWaiting {args.settle}s for the sensor to finish writing...", flush=True)
    time.sleep(args.settle)

    for row in pending:
        events = extract(datetime.fromisoformat(row["start"]), datetime.fromisoformat(row["end"]), row["attacker_ip"])
        row["events"] = len(events)
        row["alerts"] = sum(e["event_type"] == "alert" for e in events)
        with (OUT / f"{row['run_id']}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in events)
        print(f"{row['run_id']}: {row['events']} events, {row['alerts']} alerts, exit code {row['exit_code']}")

    write_labelled(done + pending)
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(done + pending)
    if any(row["exit_code"] or not row["events"] for row in pending):
        raise SystemExit("At least one run failed or recorded nothing.")


if __name__ == "__main__":
    main()
