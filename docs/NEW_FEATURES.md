# New features (version 3): what they do, how to test them, real results

All numbers below were produced by `python scripts/feature_experiments.py --seeds 3` (raw output: `data/new_feature_results.json`).
Setup: 10 simulated clients, 3 label-flipping attackers, scikit-learn digits, softmax regression, warm-up 2, 3 seeds.
This is the small live-demo model, not the MNIST CNN. Tests: `python -m pytest` (72 tests in the sandbox).

## 1. Partial participation
- Config: `min_clients` (at least 3) and `round_timeout_s`. The round closes when `min_clients` have sent and the timeout since the first update has passed, or when everybody has sent.
- Maths: the median reference, clipping cap, gamma and median trust are computed over the clients that took part; absent clients keep their last trust, get weight 0 and are not counted in precision/recall for that round.
- Check it: create a phone experiment with Min clients 4 of 6, Wait 20 s, start 4 clients, leave 2 offline: the Round status card shows "quorum reached", then the round closes by itself and the round data shows `participated 4/6`.
- Live demo: "Offline clients" (about 20% or 30% each round).
- Limit: with timeout 0 the server waits for everybody. Rounds close when someone calls the API (an update, a model fetch or a status poll), not by a background timer.
- Measured effect (attack scenario, recovery off): with 20% of clients offline each round the relative rule's recall fell from 91.3% to 75.2% and the average detection delay rose from 3.6 to 6.0 rounds. Final accuracy stayed 94.9%.

## 2. Explainable detection
`GET /api/v1/experiments/{id}/explain?round=&client=`. For each client: status, trust, cosine similarity to the group median, update size relative to the median,
and reasons such as "update points against the group (cosine -0.21)", "clipped, 8.5x the median size", "trust fell 0.52 -> 0.49 = 0.80 x 0.52 + 0.20 x 0.11",
"trust below 0.5 x median trust", plus the flag/unflag history. Every sentence is built from stored numbers; reasons that need a number that was not stored (old imported runs) are left out.
Observation from a real run: late in training, the attackers' updates can still be large (clipped) but their cosine to the group is no longer negative, so "weak agreement" and "size" are the useful reasons then.

## 3. Experiment comparison
`GET /api/v1/compare?ids=1,2`: accuracy per round, final / best / last-5 accuracy, attackers' share of the aggregate, trust of attackers vs honest, flagged count, precision / recall / F1 / false positive rate, differences (B minus A), and a note when the runs have different lengths or client counts.
In the console: Compare experiments card, with a one-click "Latest live run: FedAvg vs TrustFed".

## 4. Automated PDF report
`GET /api/v1/experiments/{id}/report.pdf` (button "Download PDF report"). Contents: experiment details and settings, accuracy graph (attack rounds shaded when known), trust per client and trust over time,
detection results with reasons, evaluation metrics (only when ground truth exists), generated conclusion (including the paired FedAvg run for live runs), fixed limitations list. Needs `reportlab`.

## 5. Adaptive trust recovery (opt-in, default OFF)
Config `recovery=true`, parameters `recovery_rate=0.1`, `recovery_after=3`, `recovery_penalty=0.1`, `recovery_good=0.7`, `recovery_bad=0.25`.
After warm-up, a client whose similarity score is at least 0.7 x the group median for 3 rounds in a row gets `trust += 0.1 x (1 - trust)`; a client below 0.25 x the group median for 3 rounds in a row gets `trust x 0.9`.
The thresholds are relative to the group so they keep working when all scores shrink late in training.

Results (3 seeds, means):

| Scenario | Recovery | Relative rule recall | Fixed 0.3 rule precision | Fixed 0.3 rule false positive rate | Attackers flagged in last 10 rounds (of 3) |
|---|---|---|---|---|---|
| attack from round 20, no dropout | off | 91.3% | 47.2% | 44.3% | 3.00 |
| attack from round 20, no dropout | on | 80.2% | 100% | 0.0% | 1.67 |
| attack from round 20, 20% offline | off | 75.2% | 66.9% | 18.5% | 2.40 |
| attack from round 20, 20% offline | on | 78.8% | 96.4% | 1.4% | 2.17 |

- No attack at all (60 rounds): honest clients flagged by the fixed 0.3 rule 6.9% of the time with recovery off, 0.0% with it on; the relative rule flagged nobody in both cases.
- Attackers that stop attacking at round 40 and behave honestly: with recovery off their trust ends at 0.25 (honest clients 0.26), with it on 0.50 (honest 0.51). They stop being flagged by the relative rule after 2-3 rounds without recovery and 3-4 with it, so recovery does not make the un-flagging faster; it lifts everybody's trust level.
- Final accuracy is the same within 0.1 point in every case (about 94.9%); FedAvg ends at 82.2% in the attack scenario.
- **The trade-off (important for the viva):** recovery fixes the fixed rule's false alarms because honest trust no longer drifts down, but it also lets some attackers regain trust late in the run when the honest clients' own similarity scores have become small (only 1.67 of 3 attackers flagged in the last 10 rounds, against 3.00 without recovery). That is why it is OFF by default and the published MNIST results do not use it.
- `recovery_good` sensitivity (no dropout): 0.5 -> relative recall 76.7%, fixed FPR 0.0%; 0.7 -> 80.2%, 0.0%; 0.9 -> 84.0%, 4.5%; 1.0 -> 87.8%, 12.7%. The default 0.7 was chosen after looking at this sweep on the same 3 seeds, so these recovery numbers are tuned, not an independent test.

## 6. Cloud deployment and HTTPS
Files and steps are in `docs/DEPLOY.md` and `deploy/`. Not deployed, not load-tested, no cloud database: the author has not run it on a cloud server.
