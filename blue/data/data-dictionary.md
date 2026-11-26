# Data Dictionary — Blue Team AI Detection (`S1`)

## 1. Selected Dataset
* **Name:** UNSW-NB15 (Training & Testing CSV Partitions)
* **Source:** Australian Centre for Cyber Security (ACCS) / UNSW Canberra
* **Local Storage:** `data/raw/UNSW_NB15_training-set.csv` (175,341 records) & `data/raw/UNSW_NB15_testing-set.csv` (82,332 records) — *excluded from Git via `.gitignore`.*
* **Rationale:** Contains modern synthetic attack traffic alongside normal background traffic with compact flow-level features that map cleanly to Suricata `eve.json` (`flow`, `http`, `dns`, `alert`) records for unseen lab evaluation (`S5`).

---

## 2. Target Variables & Classes

| Column | Type | Role | Description |
| :--- | :--- | :--- | :--- |
| `label` | `int64` | Binary Target | `0` = Normal traffic, `1` = Attack traffic (used for binary classifiers & Isolation Forest validation). |
| `attack_cat` | `object` | Multi-Class Target | Attack family string (`Normal`, plus 9 attack categories below). |

### Attack Classes (`attack_cat`)
1. **Normal:** Legitimate, non-malicious network flows.
2. **Fuzzers:** Sending random/malformed data to crash or discover vulnerabilities in services.
3. **Analysis:** Port scans, spam, and HTML file penetrations.
4. **Backdoors:** Mechanisms bypassing normal authentication to retain covert access.
5. **DoS:** Denial-of-Service attempts exhausting target host or network resources.
6. **Exploits:** Payloads leveraging known software or protocol vulnerabilities.
7. **Generic:** Techniques working against all block ciphers regardless of structure.
8. **Reconnaissance:** Information-gathering probes (e.g., Nmap scans, service fingerprinting).
9. **Shellcode:** Small code payloads injected to spawn command shells.
10. **Worms:** Self-replicating malware propagating across network hosts.

---

## 3. Feature Variables (43 Input Features + `id`)

### Identifier (Drop before training)
| Feature | Type | Description |
| :--- | :--- | :--- |
| `id` | `int64` | Row sequence identifier (must be dropped in `S2` to prevent data leakage). |

### Basic Flow & Protocol Features (Suricata-Compatible Core)
| Feature | Type | Description | Suricata `eve.json` Mapping |
| :--- | :--- | :--- | :--- |
| `dur` | `float64` | Total flow duration in seconds | `flow.end - flow.start` |
| `proto` | `object` | Transaction protocol (`tcp`, `udp`, `arp`, `unas`, etc.) | `proto` |
| `service` | `object` | Application protocol (`http`, `ftp`, `smtp`, `ssh`, `dns`, `-`) | `app_proto` |
| `state` | `object` | Connection state (`FIN`, `INT`, `CON`, `REQ`, `RST`, etc.) | `flow.state` / TCP flags |
| `spkts` | `int64` | Source-to-destination packet count | `flow.pkts_toserver` |
| `dpkts` | `int64` | Destination-to-source packet count | `flow.pkts_toclient` |
| `sbytes` | `int64` | Source-to-destination byte volume | `flow.bytes_toserver` |
| `dbytes` | `int64` | Destination-to-source byte volume | `flow.bytes_toclient` |
| `rate` | `float64` | Packets per second across the flow | Derived: `(spkts + dpkts) / dur` |
| `sttl` | `int64` | Source-to-destination Time-to-Live (TTL) | IP header / packet metadata |
| `dttl` | `int64` | Destination-to-source Time-to-Live (TTL) | IP header / packet metadata |
| `sload` | `float64` | Source bits per second | Derived: `(sbytes * 8) / dur` |
| `dload` | `float64` | Destination bits per second | Derived: `(dbytes * 8) / dur` |
| `sloss` | `int64` | Source packets retransmitted or dropped | TCP retransmission counters |
| `dloss` | `int64` | Destination packets retransmitted or dropped | TCP retransmission counters |

### Timing, Jitter & TCP Handshake Features
| Feature | Type | Description |
| :--- | :--- | :--- |
| `sinpkt` | `float64` | Source inter-packet arrival time (ms) |
| `dinpkt` | `float64` | Destination inter-packet arrival time (ms) |
| `sjit` | `float64` | Source jitter (ms) |
| `djit` | `float64` | Destination jitter (ms) |
| `swin` | `int64` | Source TCP window advertisement value |
| `stcpb` | `int64` | Source TCP base sequence number |
| `dtcpb` | `int64` | Destination TCP base sequence number |
| `dwin` | `int64` | Destination TCP window advertisement value |
| `tcprtt` | `float64` | TCP connection setup round-trip time (`synack + ackdat`) |
| `synack` | `float64` | Time between SYN and SYN-ACK packets |
| `ackdat` | `float64` | Time between SYN-ACK and ACK packets |

### Payload Size & Application Layer Features
| Feature | Type | Description |
| :--- | :--- | :--- |
| `smean` | `int64` | Mean packet size transmitted by the source |
| `dmean` | `int64` | Mean packet size transmitted by the destination |
| `trans_depth` | `int64` | Pipelined depth into the HTTP request/response transaction |
| `response_body_len` | `int64` | Actual uncompressed content size transferred from the HTTP server |

### Connection Tracking & Behavioral Window Features
| Feature | Type | Description |
| :--- | :--- | :--- |
| `ct_srv_src` | `int64` | Connections containing the same service and source address in last 100 connections |
| `ct_state_ttl` | `int64` | Count of states for specific `sttl`/`dttl` value ranges |
| `ct_dst_ltm` | `int64` | Connections to the same destination address in last 100 connections |
| `ct_src_dport_ltm` | `int64` | Connections with same source address and destination port in last 100 connections |
| `ct_dst_sport_ltm` | `int64` | Connections with same destination address and source port in last 100 connections |
| `ct_dst_src_ltm` | `int64` | Connections between the same source and destination addresses in last 100 connections |
| `is_ftp_login` | `int64` | Binary flag (`1` if FTP session accessed with user/password, else `0`) |
| `ct_ftp_cmd` | `int64` | Number of flows with a command in an FTP session |
| `ct_flw_http_mthd` | `int64` | Number of flows with HTTP methods (`GET`, `POST`, etc.) |
| `ct_src_ltm` | `int64` | Connections from the same source address in last 100 connections |
| `ct_srv_dst` | `int64` | Connections containing the same service and destination address in last 100 connections |
| `is_sm_ips_ports` | `int64` | Binary flag (`1` if source/destination IPs and ports are equal, else `0`) |

---

## 4. Preprocessing Notes for Task `S2`
* **Categorical columns to encode:** `proto`, `service`, `state` (handle unseen categories and `'-'` placeholders).
* **Dual Feature Set Strategy:** Train models on (1) the full UNSW-NB15 feature set for benchmark metrics (`S3`/`S4`), and (2) a **Suricata-aligned feature subset** (`dur`, `proto`, `service`, `state`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `rate`, `sload`, `dload`, `smean`, `dmean`) so live `eve.json` traces from Yassir's attacks can be scored seamlessly in `S5`.