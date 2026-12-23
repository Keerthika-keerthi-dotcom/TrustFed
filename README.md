# TrustFed platform

Trust-weighted federated learning with an API server, database, authentication, a web console, tests and Docker.
The aggregation engine (`trustfed/engine.py`) uses the same formulas as the experiment script `fl_trust_v4.py`.

**Status: industrial-style prototype.** Production-style structure (modules, API, database, roles, audit log, tests, CI,
container), but not a production system: SQLite, one server process, no TLS termination, no load testing.
![TrustFed dashboard](docs/images/dashboard.png)

## Measured results

Digits dataset, 10 clients, 3 attackers, 40 rounds, mean of 3 seeds:

| Attack | FedAvg | TrustFed |
|---|---|---|
| Label flip | 81.4% | 94.0% |
| Sign flip | 8.8% | 93.6% |

Honest limit: on strongly non-IID data, TrustFed behaves like FedAvg (see Known limits).

![Live client network](docs/images/network.png)

## Architecture

```
 clients (any language) --HTTP/JSON--> Flask API --> TrustEngine (numpy) --> SQLite
                                         |  \--> /  web console (reads the API)
 admin: create experiment, issue keys, trigger aggregation, read audit log
```

| Part | File |
|---|---|
| Trust engine (clip, median reference, cosine score, EMA trust, warm-up, floor, adaptive gamma, flags) | `trustfed/engine.py` |
| API (v1), roles, validation, audit | `trustfed/api.py` |
| Storage (SQLite, WAL, parameterised queries) | `trustfed/db.py` |
| API keys (hashed), rate limiter | `trustfed/security.py` |
| Web console | `trustfed/static/index.html` |
| Live simulation | `trustfed/live.py` |
| Detection metrics | `trustfed/metrics.py` |
| Phone demo helpers, client web app | `trustfed/phone.py`, `trustfed/static/client.html`, `scripts/phone_bots.py` |
| Tests | `tests/` |

## Quick start (Windows PowerShell)

```
python -m pip install -r requirements-dev.txt
python -m pytest -q
$env:TRUSTFED_ADMIN_KEY = "put-a-long-random-value-here"
python -m trustfed            # http://127.0.0.1:8080
```
Without `TRUSTFED_ADMIN_KEY` an admin key is generated and printed once.
Open http://127.0.0.1:8080 and paste the admin key into the console.

Load our real MNIST experiment runs and run the HTTP demo (second terminal):
```
python scripts/import_experiments.py --admin-key <KEY>
python scripts/simulate_clients.py   --admin-key <KEY> --rounds 15
```
`simulate_clients.py` is an integration demo (10 HTTP clients, numpy softmax model on scikit-learn digits, 3 label-flipping
clients, FedAvg vs TrustFed). It is not the MNIST CNN experiment.

## Live demo (near-real-time)
In the console press **Start** (admin key). FedAvg and TrustFed learn side by side on 10 simulated clients, one round per second,
and the page shows cards (clients, round, accuracy, trusted/suspicious), five graphs (accuracy, trust, aggregation weight,
detection timeline, update size), trust history, a client table and security alerts. Press **Attack ON** to make clients 0-2 flip
labels and watch the trust scores drop. Same thing over the API: `POST /api/v1/live/start | attack | stop`, `GET /api/v1/live/status`.
Needs scikit-learn. Honest scope: clients are simulated inside the server (digits dataset, small softmax model), not real devices;
no client online/offline simulation yet (every client takes part in every round). Each live run is stored as two normal experiments.

## Monitoring, history, metrics, export
Select an experiment in the console to see (all of it also available through the API, admin or viewer key):
- **Client status** (`GET /api/v1/experiments/{id}/clients/status`): online or offline (a client is online if it called the server in the last
  15 s, set `TRUSTFED_ONLINE_WINDOW_S` to change), whether its update for the current round has arrived, last seen, trust, weight, flag.
- **Client activity history** (`GET .../activity?client=&kind=&limit=`): joined, back online after N seconds, update sent, flagged, no longer flagged.
- **Detection metrics** (`GET .../detection`): precision, recall, F1, false positive rate and rounds-to-detection for the relative rule and the
  fixed 0.3 rule. Ground truth exists only in the live simulation and when phone/bot clients declare `declared_malicious` for evaluation
  (the engine never sees it). A real deployment has no ground truth, so these numbers evaluate the detector in the demo.
- **Export**: `GET .../export.csv` (Download CSV button), `GET .../report.pdf` (Download PDF report button, see below) and "Print this page".

Partial participation, explanations, comparison, the PDF report and trust recovery are described in the next section.

## Partial participation, explanations, comparison, PDF report, trust recovery
Details, commands and the real measured results: `docs/NEW_FEATURES.md`.
- **Partial participation**: config `min_clients` (>= 3) and `round_timeout_s`. When at least `min_clients` have sent and the timeout since the first
  update has passed, the server aggregates with the clients that are there. Absent clients keep their last trust and get weight 0. Without
  `min_clients` every client is still required. Status: `GET .../round-status` (and the Round status card). Phone demo: Min clients / Wait fields.
- **Explainable detection**: `GET .../explain?round=&client=` and the "Why was a client flagged?" card: similarity to the group, update size,
  the trust update formula, the thresholds, flag history. Built only from numbers the engine stored.
- **Experiment comparison**: `GET /api/v1/compare?ids=1,2` (2 to 4 experiments) and the Compare card (FedAvg vs TrustFed, or any two runs).
- **PDF report**: `GET .../report.pdf` (needs `reportlab`, in requirements.txt): details, accuracy and trust graphs, detection, metrics,
  conclusion generated from the numbers, limitations.
- **Adaptive trust recovery** (config `recovery`, default OFF, so the published results are unchanged): consistent good updates raise trust,
  repeated suspicious updates lower it. It has a real trade-off, see `docs/NEW_FEATURES.md`.
- Live demo: "Offline clients" and "Trust recovery" options.

## Version 5 features
`docs/V5_FEATURES.md`: client-own CSV data (`scripts/make_client_csvs.py`, `data_mode: "local"`), differential-privacy clipping and noise with an epsilon estimate (`dp`), five attack types (`attack_type`),
per-client performance history (`GET /api/v1/experiments/<id>/clients/<i>/history`) and a method recommendation (`POST /api/v1/recommend`). Reproduce the tables: `python scripts/privacy_attack_experiments.py`.

## Baselines, healthcare dataset, multiple devices
`docs/BASELINES_AND_DATASETS.md` (real comparison of TrustFed with FedAvg, FedProx, median, trimmed mean and Krum on digits and Breast Cancer, including where TrustFed does NOT win)
and `docs/MULTI_DEVICE.md` (several real devices). Config `mode` can be `trustfed`, `fedavg`, `median`, `trimmed_mean` or `krum`. Datasets `digits` and `breast-cancer` are selectable in the live demo and for phone experiments
(`"dataset"` in `POST /api/v1/live/start` and `POST /api/v1/phone/experiments`). Reproduce the table: `python scripts/baseline_comparison.py`.

## HTTPS / cloud
See `docs/DEPLOY.md` (tunnel for a quick demo, or `deploy/docker-compose.prod.yml` with Caddy for automatic HTTPS). Not deployed or load-tested by the author.

## Phone / web client app
A client app that runs in the phone browser (`/client`): it registers with an experiment ID and client key, downloads its own data shard,
trains locally in JavaScript, sends only the model update, and shows the server's response (round, global accuracy, its own trust
score and aggregation weight, a banner if it is flagged). A "malicious client" checkbox flips its labels for the demo.

1. Start the server reachable from the phone: `python -m trustfed --host 0.0.0.0 --port 8090 --db demo.db`
   (allow Python through the Windows firewall; find the laptop address with `ipconfig`, e.g. 192.168.1.5; phone and laptop on the same Wi-Fi).
2. Console, card **Phone / client app**: set "Address the phones use" to `http://192.168.1.5:8090`, press **Create phone experiment**.
3. Open client 0's link on the phone, press **Connect** then **Start training**.
4. On the laptop run the printed `phone_bots.py` command; it plays the other clients (one of them malicious).
5. The server aggregates by itself when every client has sent its update. Watch the experiment in the console (accuracy, trust, flags).

Limits, stated honestly: it is a web app, not a native APK (over plain HTTP Chrome can add it to the home screen as a shortcut; a real
installable PWA needs HTTPS). The data shard is served by the server (demo dataset), the model is a small softmax regression, and every
client must send an update each round (no offline handling yet). With 3 attackers out of 6 clients (half) the method fails, because the
median reference then follows the attackers; keep attackers well below half.

Docker: `copy .env.example .env`, edit the key, then `docker compose up --build`.

## API (all JSON, header `X-API-Key`)

| Method and path | Role | Purpose |
|---|---|---|
| GET `/healthz` | none | liveness |
| POST `/api/v1/experiments` | admin | create (`name`, `n_clients`, `param_dim`, `config`) |
| GET `/api/v1/experiments`, `/{id}` | admin, viewer | list, details |
| POST `/api/v1/experiments/{id}/clients` | admin | issue one key per client (shown once) |
| GET `/api/v1/experiments/{id}/model` | client, admin, viewer | current round and global model (base64 float32) |
| POST `/api/v1/experiments/{id}/updates` | client | submit `round`, `n_samples`, `update` (base64 float32) |
| POST `/api/v1/experiments/{id}/aggregate` | admin | run the trust engine, store trust/weights/flags |
| POST `/api/v1/experiments/{id}/metrics` | admin | attach test accuracy to a round |
| GET `/api/v1/experiments/{id}/rounds` | admin, viewer | per-round data |
| GET `/api/v1/experiments/{id}/round-status`, `/explain`, `/report.pdf`; GET `/api/v1/compare?ids=` | admin, viewer | participation, explanations, PDF, comparison |
| POST `/api/v1/live/start`, `/api/v1/live/attack`, `/api/v1/live/stop` | admin | control the live demo |
| GET `/api/v1/live/status` | admin, viewer | live demo state |
| POST `/api/v1/viewer-keys`, `/api/v1/import`, GET `/api/v1/audit`, `/metrics` | admin | keys, import results, audit, counters |

## Security measures in the code
API keys stored only as SHA-256 hashes; roles enforced per endpoint; a client key works only for its own experiment and
client slot; input validation (length, NaN/inf, round, duplicates, size limit); per-key rate limit; raw client updates are
deleted after aggregation; audit log; security headers; non-root container user.

## Known limits
SQLite and a single process (no horizontal scaling); no TLS (put it behind a reverse proxy); updates travel as plain
float32 (no secure aggregation or differential privacy); the engine assumes the median update is mostly honest.
The engine breaks down on strongly non-IID data (2 classes per client in our MNIST runs): see the results report.

## Security and privacy layer (v6)
Accounts, organisations, MFA, sessions, device/IP monitoring, live security alerts, privacy-protected client views, tamper-evident audit log with CSV/PDF export. See `docs/SECURITY.md` for setup and honest limits.

## Automated attack comparison (v7)
Console card and `POST /api/v1/compare-attacks`: every attack type plus a clean baseline against FedAvg and TrustFed, really trained (default 3 seeds). Boost, noise and free-rider barely hurt FedAvg here, so they are weak tests; label flip and sign flip are the damaging ones.

## Live network view and research results (v11)
Live demo shows a client network (size and link thickness follow aggregation weight, orange = flagged, hollow = offline). `POST /api/v1/research` and the Research card compare IID vs non-IID, with and without a label-flip attack, FedAvg vs TrustFed (accuracy, macro precision, recall, F1 on a held-out split). In the non-IID setups all trust scores fall under the floor, so TrustFed equals FedAvg there (a known limit).
