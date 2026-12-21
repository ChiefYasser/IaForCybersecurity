# Scope and authorization (task T1)

Complete and validate this before running any offensive scenario.

## Authorized targets

| Container | Image | Network |
|---|---|---|
| target | bkimminich/juice-shop:v17.1.1 | `lab` (internal, no Internet) |

Nothing else is in scope: no host machine, school network, Internet address or real account.

## Limits

| Limit | Value |
|---|---|
| Maximum request rate (proposed) | 5 HTTP requests/s; 200 Nmap packets/s |
| Maximum scenario duration (proposed) | 5 minutes per run |
| Forbidden | Exfiltration, persistence, destructive payloads, propagation outside the lab |
| Automated responses | Simulated only, validated by a person |

## Scenarios

| ID | Title | Sheet | Approved by | Date |
|---|---|---|---|---|
| SC1 | Authorized reconnaissance | [SC1](scenarios/SC1-reconnaissance.md) | | |
| SC2 | Simulated repeated failed logins | [SC2](scenarios/SC2-failed-logins.md) | | |

Both come from the suggested list in requirement A1. A normal-traffic run serves as the baseline.

## Validation

| Name | Role | Date |
|---|---|---|
| Yassir NMAR | Red | |
| Yazid ASSAL | Red | |
| Soufiane BAANNOU | Blue | |
| Mohamed Abdellah LAGRINI | Blue | |
| _Instructor_ | Approval | |
