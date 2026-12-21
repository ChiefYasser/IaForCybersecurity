"""Render real UNSW-NB15 rows as Suricata eve.json flow records, for the section 9 demo.

Why this exists
---------------
Section 9 step 1 allows either a controlled event produced in the laboratory **or**
a replay of an authorised trace:

    « Un evenement controle est produit dans le laboratoire, ou une trace autorisee
      est rejouee. »

The laboratory path needs Docker. The replay path did not work either, for a reason
that is worth stating plainly: the whole `data/` directory is gitignored, so on a fresh
clone there is no trace at all, and the eve.json fixture that existed locally carried
only `timestamp`, `event_type`, `src_ip`, `dest_ip` and `dest_port`. None of the packet,
byte or duration fields the detector actually reads were present, so every flow fell
back to the same default values and all 170 rows produced identical model scores.
A demonstration built on that is not a demonstration.

This script closes that gap using real data rather than invented data. It takes rows
from the UNSW-NB15 CSV, which is the dataset the models are trained on and is explicitly
authorised by the cahier, and writes them in the shape Suricata would have emitted.

What is real and what is not
----------------------------
REAL: every predictive field. dur, spkts, dpkts, sbytes, dbytes, proto, service and
state are copied from the dataset row, so the detector sees genuine traffic statistics
and the ground truth label is the dataset's own.

NOT REAL: the addressing. UNSW-NB15 does not ship source and destination IPs, so each
flow is given a laboratory address from the documentation range. The addresses are
cosmetic, they are not model inputs, and no claim is made about them. Timestamps are
likewise synthesised as a regular cadence, because the dataset has no wall-clock time.

This is a replay of authorised public data, not a capture of live traffic, and it is
labelled as such in the output itself: every record carries `"replay": true` and names
its source row, so a reader of the log can never mistake it for a lab capture.

    python blue/data/replay_to_eve.py --rows 400 --out data/logs/eve.json
"""

import argparse
import ipaddress
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

RAW_CANDIDATES = [
    Path("data/raw/UNSW_NB15_testing-set.csv"),
    Path("data/raw/UNSW_NB15_training-set.csv"),
]

# Suricata writes a state name; the dataset uses its own vocabulary. Only the names
# that differ are mapped, everything else is passed through unchanged.
STATE_TO_SURICATA = {
    "FIN": "closed",
    "CON": "established",
    "INT": "new",
    "REQ": "new",
    "RST": "closed",
    "CLO": "closed",
}


def find_source(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        return path
    for candidate in RAW_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No UNSW-NB15 CSV found. Run blue/data/download_dataset.py first, or pass --source."
    )


def build_records(df: pd.DataFrame, start: datetime, seed: int) -> list[dict]:
    rng = random.Random(seed)
    # RFC 5737 documentation range for the attacker side, so the addresses in the demo
    # can never be mistaken for real hosts.
    attacker_pool = [str(ipaddress.ip_address("192.0.2.1") + i) for i in range(12)]
    victim_pool = [str(ipaddress.ip_address("198.51.100.10") + i) for i in range(4)]

    records = []
    for i, row in enumerate(df.itertuples(index=False)):
        when = start + timedelta(seconds=i * 3)
        duration = max(float(row.dur), 0.0)
        is_attack = int(row.label) == 1
        src = rng.choice(attacker_pool) if is_attack else rng.choice(victim_pool)
        service = str(row.service).strip().lower()
        record = {
            "timestamp": when.strftime("%Y-%m-%dT%H:%M:%S.%f%z"),
            "event_type": "flow",
            "src_ip": src,
            "src_port": rng.randint(1024, 65535),
            "dest_ip": rng.choice(victim_pool),
            "dest_port": rng.choice([80, 443, 22, 53, 3000]),
            "proto": str(row.proto).lower(),
            "flow": {
                "pkts_toserver": int(row.spkts),
                "pkts_toclient": int(row.dpkts),
                "bytes_toserver": int(row.sbytes),
                "bytes_toclient": int(row.dbytes),
                "start": when.strftime("%Y-%m-%dT%H:%M:%S.%f%z"),
                "end": (when + timedelta(seconds=duration)).strftime("%Y-%m-%dT%H:%M:%S.%f%z"),
                "age": duration,
                "state": STATE_TO_SURICATA.get(str(row.state).upper(), str(row.state).lower()),
            },
            # Provenance, so this can never be read as a live capture. These keys are
            # not features: the detector never looks at them.
            "replay": True,
            "replay_source": "UNSW-NB15",
            "replay_ground_truth": "attack" if is_attack else "normal",
            "replay_attack_category": str(row.attack_cat),
        }
        if service not in {"", "-", "none"}:
            record["app_proto"] = service
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None, help="UNSW-NB15 CSV; found automatically if omitted.")
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--attack-share", type=float, default=0.35, help="Share of attack rows in the replay.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="data/logs/eve.json")
    args = parser.parse_args()

    source = find_source(args.source)
    df = pd.read_csv(source)
    print(f"[source] {source} ({len(df)} rows)")

    n_attack = int(args.rows * args.attack_share)
    n_normal = args.rows - n_attack
    attacks = df[df["label"] == 1].sample(n=min(n_attack, (df["label"] == 1).sum()), random_state=args.seed)
    normals = df[df["label"] == 0].sample(n=min(n_normal, (df["label"] == 0).sum()), random_state=args.seed)
    # Interleave rather than concatenate, so the demo timeline is not all attacks first.
    mixed = pd.concat([attacks, normals]).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    start = datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)
    records = build_records(mixed, start, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    attack_rows = sum(1 for r in records if r["replay_ground_truth"] == "attack")
    print(f"[OK] wrote {len(records)} flow records to {out}")
    print(f"     {attack_rows} attack, {len(records) - attack_rows} normal (ground truth from the dataset)")
    print("     every record is tagged replay=true; this is a replay, not a lab capture")


if __name__ == "__main__":
    main()
