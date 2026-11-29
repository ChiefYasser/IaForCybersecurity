# AI assistant against simple rules (Y3: A2, A4)

78 observations, 22 labelled worth investigating. The assistant is scored leave-one-out.

| Method | Precision | Recall | F1 | Average precision | Flagged |
|---|---|---|---|---|---|
| AI assistant (logistic regression) | 0.583 | 0.636 | 0.609 | 0.76 | 24 |
| Rule 1: status is 200 | 0.239 | 0.727 | 0.36 | 0.251 | 67 |
| Rule 2: status 200 and keyword in path | 0.371 | 0.591 | 0.456 | 0.335 | 35 |
| Rule 3: status 200 and differs from the missing page | 0.432 | 0.727 | 0.542 | 0.391 | 37 |

## Top 15 observations according to the assistant

| Score | Path | Status | Human label |
|---|---|---|---|
| 0.91 | `/ftp/suspicious_errors.yml` | 403 | yes |
| 0.90 | `/ftp/eastere.gg` | 403 | yes |
| 0.90 | `/ftp/coupons_2013.md.bak` | 403 | yes |
| 0.88 | `/encryptionkeys/premium.key` | 200 | yes |
| 0.88 | `/api` | 500 | yes |
| 0.88 | `/encryptionkeys` | 200 | yes |
| 0.88 | `/redirect` | 500 | yes |
| 0.85 | `/ftp/package.json.bak` | 403 | yes |
| 0.83 | `/ftp/legal.md` | 200 | no |
| 0.83 | `/ftp` | 200 | yes |
| 0.80 | `/ftp/incident-support.kdbx` | 200 | yes |
| 0.76 | `/rest/repeat-notification` | 200 | no |
| 0.71 | `/rest/user/whoami` | 200 | no |
| 0.70 | `/encryptionkeys/jwt.pub` | 200 | yes |
| 0.69 | `/support/logs` | 200 | yes |
