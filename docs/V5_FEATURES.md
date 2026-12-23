# Version 5: local data, privacy, attack types, client history, method recommendation

Every number below comes from `python scripts/privacy_attack_experiments.py` (raw: `data/privacy_results.json`, `data/attack_type_results.json`). Nothing is typed by hand.
Setup: 10 clients, 3 attackers, 40 rounds, 3 seeds, softmax regression, accuracy = mean of the last 5 rounds on a held-out test split. Tests: `python -m pytest`.

## 1. True local data training (client's own CSV)
- Create a phone experiment with **Data = each client's own CSV file** (API: `"data_mode": "local"`). The shard endpoint then returns no rows at all.
- Make the files: `python scripts/make_client_csvs.py --dataset breast-cancer --clients 4 --out client_csvs` (client_i.csv: feature columns, label in the LAST column, no header needed; features already scaled like the model expects).
- Phone/browser: press Connect, then choose the file (it is read in the browser only). Bots: `python scripts/phone_bots.py ... --csv-dir client_csvs`. The server only receives model updates and the number of samples.
- Checks in the client: number of columns, numeric values, labels 0..classes-1, at least 5 rows.
- Honest scope: the CSVs here are made from a public dataset. The server still holds the held-out test split to measure global accuracy. Your own data must use the same columns and the same feature scaling as the model. A browser reads the file locally, but this is still not a native app with a secure on-device store.

## 2. Differential privacy (clip + Gaussian noise on the client)
Each client clips its update to norm C (=1.0 here) and adds Gaussian noise with standard deviation sigma x C before sending (phone page, bots, live demo, benchmark).
**Epsilon estimate** (`trustfed/privacy.py`): one client, one round, treating the clipped update as having sensitivity 2C, with the exact Gaussian-mechanism formula (Balle and Wang 2018), delta = 1e-5. Over many rounds only basic composition (rounds x epsilon) is quoted, which is a loose upper bound.
This is an estimate, not a formal privacy audit, and it is local DP per client (the server sees each noisy update). Central DP on the aggregate would need secure aggregation, which is not implemented.

### Result (label-flip attack, 3 of 10 clients)
| Dataset | Privacy | eps per round | FedAvg | TrustFed | attackers flagged (of 3) | honest flagged (of 7) |
|---|---|---|---|---|---|---|
| digits | no DP | n/a | 81.4% +- 2.2 | 94.0% +- 0.7 | [3, 3, 3] | [0, 0, 0] |
| digits | clip only | n/a | 86.1% +- 1.5 | 94.0% +- 0.7 | [3, 3, 3] | [0, 0, 0] |
| digits | sigma=0.03 | >1000 | 86.0% +- 1.5 | 93.3% +- 0.9 | [0, 0, 0] | [0, 0, 0] |
| digits | sigma=0.1 | 284.4 | 84.3% +- 1.8 | 87.1% +- 1.2 | [0, 0, 0] | [0, 0, 0] |
| digits | sigma=0.3 | 49.9 | 75.7% +- 2.7 | 75.8% +- 2.1 | [0, 0, 0] | [0, 0, 0] |
| digits | sigma=1 | 10.0 | 44.7% +- 4.9 | 44.4% +- 4.7 | [0, 0, 0] | [0, 0, 0] |
| breast-cancer | no DP | n/a | 92.4% +- 0.1 | 97.9% +- 1.0 | [3, 3, 2] | [0, 0, 0] |
| breast-cancer | clip only | n/a | 95.3% +- 2.3 | 97.9% +- 1.0 | [3, 3, 2] | [1, 0, 0] |
| breast-cancer | sigma=0.03 | >1000 | 95.1% +- 2.0 | 97.4% +- 1.2 | [3, 3, 3] | [0, 0, 0] |
| breast-cancer | sigma=0.1 | 284.4 | 94.6% +- 1.3 | 95.5% +- 1.6 | [0, 1, 0] | [0, 0, 0] |
| breast-cancer | sigma=0.3 | 49.9 | 91.3% +- 2.2 | 91.1% +- 2.4 | [0, 1, 0] | [0, 0, 0] |
| breast-cancer | sigma=1 | 10.0 | 85.2% +- 2.8 | 83.9% +- 4.1 | [0, 0, 0] | [0, 0, 0] |

How to read it:
1. **Clipping alone** helps FedAvg (81.4% to 86.1% on digits) because it limits the attackers' update size, and it does not hurt TrustFed. It gives no privacy guarantee by itself (no noise).
2. **Any noise that matters for privacy costs accuracy.** At sigma = 1 the estimate is still epsilon about 10 per round (weak privacy) and digits accuracy falls to about 44%. At sigma = 0.03 epsilon is above 1000, so there is no meaningful guarantee.
3. **Noise removes TrustFed's detection advantage.** Already at sigma = 0.03 on digits TrustFed flags 0 of 3 attackers at the end; from sigma = 0.3 TrustFed and FedAvg are equal (75.8% vs 75.7%). On Breast Cancer, sigma = 0.1 still leaves TrustFed slightly ahead (95.5% vs 94.6%) with 0 to 1 of 3 attackers flagged. So privacy noise and similarity-based trust work against each other with this small setup.
4. Not tested: larger models, more clients (noise averages out better), secure aggregation, privacy accounting with subsampling (RDP).

## 3. Attack type selection
Attacks (`trustfed/attacks.py`): label flipping, sign flipping (-3 x), random noise (3 x norm), boosted update (10 x), free rider (empty update). Selectable in the live demo (Attack type), in the phone page (dropdown next to the malicious box), in bots (`--attack-type`) and in the benchmark. The chosen attack is stored per round (`attacks`) and shown in the client history.

### Result (3 of 10 clients attack, IID)
| Dataset | Attack | fedavg | median | trimmed_mean | krum | trustfed |
|---|---|---|---|---|---|---|
| digits | none | **94.3%** +- 0.4 | 93.8% +- 0.5 | 93.9% +- 0.4 | 91.8% +- 0.6 | 94.3% +- 0.4 |
| digits | boost | **94.9%** +- 0.5 | 94.3% +- 0.3 | 94.1% +- 0.5 | 91.1% +- 0.6 | 94.4% +- 0.5 |
| digits | free_rider | 93.6% +- 0.8 | 93.3% +- 0.4 | 93.2% +- 0.4 | 89.1% +- 2.1 | **94.0%** +- 1.0 |
| digits | label_flip | 81.4% +- 2.2 | **94.5%** +- 1.4 | 94.3% +- 1.1 | 91.1% +- 0.6 | 94.0% +- 0.7 |
| digits | noise | 93.4% +- 0.7 | 93.7% +- 0.7 | 93.7% +- 0.8 | 91.1% +- 0.6 | **93.9%** +- 0.9 |
| digits | sign_flip | 8.8% +- 0.4 | 92.5% +- 0.9 | 92.5% +- 1.2 | 91.1% +- 0.6 | **93.6%** +- 1.0 |
| breast-cancer | none | 97.7% +- 0.9 | 97.7% +- 0.9 | **97.9%** +- 1.1 | 96.5% +- 2.1 | **97.9%** +- 1.1 |
| breast-cancer | boost | 97.7% +- 0.9 | 97.7% +- 0.9 | 97.9% +- 1.1 | 96.3% +- 1.4 | **98.1%** +- 0.9 |
| breast-cancer | free_rider | 97.9% +- 1.5 | 96.7% +- 0.9 | 97.0% +- 1.2 | 92.5% +- 2.4 | **98.2%** +- 1.0 |
| breast-cancer | label_flip | 92.4% +- 0.1 | 96.4% +- 1.3 | 95.9% +- 1.0 | 96.3% +- 1.4 | **97.9%** +- 1.0 |
| breast-cancer | noise | 97.4% +- 1.7 | 97.2% +- 1.4 | **97.5%** +- 1.5 | 96.3% +- 1.4 | **97.5%** +- 1.3 |
| breast-cancer | sign_flip | 7.9% +- 1.4 | 95.9% +- 0.5 | 96.1% +- 0.3 | **96.3%** +- 1.4 | 96.0% +- 1.2 |

How to read it:
1. Only **label flipping** and **sign flipping** damage FedAvg here (81.4% and 8.8% on digits). Boost, noise and free rider barely hurt FedAvg (93.4% to 94.9%) with 3 of 10 attackers, because on this small model a boosted honest-direction update just speeds learning up and random noise averages out.
2. Against the damaging attacks TrustFed, median and trimmed mean are about the same (digits label flip 94.0 / 94.5 / 94.3, sign flip 93.6 / 92.5 / 92.5; the differences are within about one standard deviation). TrustFed is not clearly better than them on accuracy.
3. Krum is the lowest in most rows, even with no attack.
4. Not tested: backdoor, adaptive or colluding attackers, attackers above 30%.

## 4. Client performance history
Console, experiment page, card **Client performance history**: choose a client to see trust, aggregation weight, similarity to the group, update size, flags, the global model's accuracy on the client's OWN data (reported by the client before training; live runs compute it in the server), and the attack history (rounds attacking, attack type, rounds from the first attack to the first flag).
API: `GET /api/v1/experiments/<id>/clients/<client>/history`. Attack history exists only in simulations or when the client declares it (`declared_malicious`, `attack`); the engine never uses it.

## 5. Automatic experiment recommendation
Console card **Method recommendation** (API: `POST /api/v1/recommend`). It runs FedAvg, median, trimmed mean, Krum and TrustFed on a simulated scenario you describe (dataset, attack type, number of attackers, IID or non-IID, privacy noise; 40 rounds, 3 seeds, a few seconds) and ranks them by held-out accuracy.
The recommendation is the method with the highest mean accuracy. The result is marked **clear** only if the gap to the second method is larger than 2 points and twice the larger standard deviation; otherwise **close**, and the methods within one point (or one standard deviation) of the best are listed as a tie.
Honest scope: it recommends from simulation, not from your private data; TrustFed's extra outputs (trust scores, flags, explanations) are not part of the ranking; Krum is given the true attacker count and trimmed mean trims 30%.
