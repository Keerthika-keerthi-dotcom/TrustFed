# Baselines, healthcare dataset and multiple devices (version 4)

All numbers come from `python scripts/baseline_comparison.py --seeds 3` (raw: `data/baseline_results.json`, table: `data/baseline_results.md`).
Nothing is typed by hand. Tests: `python -m pytest`.

## What was added
- **Baseline aggregation methods** in the engine (`mode` in the experiment config): `median` (coordinate-wise median), `trimmed_mean` (config `trim`, default 0.2),
  `krum` (config `krum_f`, default the largest value the method allows). They work through the API, with partial participation, and show up in the Compare card.
  FedProx is a local-training change (proximal term, `datasets.train(..., mu=...)`) with FedAvg aggregation; it is used in the comparison script.
- **Breast Cancer (healthcare) dataset**: 569 patients, 30 biopsy measurements, malignant vs benign. It ships with scikit-learn (no download). Available in the
  live demo (Dataset menu), in phone/web clients (Dataset menu when creating a phone experiment) and in the comparison script.
- **Multiple devices**: see `docs/MULTI_DEVICE.md`. The Client status table now shows a Device column (from the browser's User-Agent) and how many real device types and bots are connected.

## Setup of the comparison
10 clients, 3 attackers where listed, 60 rounds, softmax regression (5 local epochs, lr 0.5), 3 seeds, accuracy = mean of the last 5 rounds on a held-out test split.
FedProx mu = 0.1 (not tuned). Trimmed mean trims 30% from each end and Krum is told the true attacker count f = 3: both are given more information than TrustFed gets.
Nothing was tuned per scenario. Digits test set: 400 samples. Breast Cancer test set: 143 samples (one sample = 0.7 points), so differences of 1-2 points there are within noise.

## Results (test accuracy, mean +- std over 3 seeds; best per row in bold)

| Dataset | Scenario | fedavg | fedprox | median | trimmed_mean | krum | trustfed |
|---|---|---|---|---|---|---|---|
| digits | clean_iid | **94.7%** +- 0.5 | 94.7% +- 0.5 | 94.5% +- 0.5 | 94.6% +- 0.6 | 91.3% +- 0.4 | 94.6% +- 0.6 |
| breast-cancer | clean_iid | 97.7% +- 0.9 | 97.7% +- 0.9 | 97.9% +- 0.6 | **97.9%** +- 1.1 | 96.3% +- 2.4 | **97.9%** +- 1.1 |
| digits | labelflip_iid | 80.7% +- 1.5 | 81.0% +- 1.8 | **95.1%** +- 0.7 | 94.8% +- 0.2 | 91.6% +- 0.8 | 94.9% +- 0.3 |
| breast-cancer | labelflip_iid | 92.3% +- 0.6 | 93.2% +- 0.3 | 96.0% +- 1.8 | 95.7% +- 1.1 | 96.2% +- 1.3 | **97.8%** +- 0.7 |
| digits | signflip_iid | 8.8% +- 0.4 | 8.8% +- 0.4 | 92.8% +- 1.0 | 92.9% +- 0.8 | 91.6% +- 0.8 | **93.9%** +- 1.1 |
| breast-cancer | signflip_iid | 8.4% +- 1.5 | 7.9% +- 2.0 | 95.8% +- 0.6 | 96.0% +- 0.9 | **96.2%** +- 1.3 | 95.6% +- 1.2 |
| digits | clean_noniid | **94.3%** +- 1.1 | 94.2% +- 1.0 | 78.8% +- 1.2 | 81.0% +- 1.7 | 36.6% +- 1.4 | **94.3%** +- 1.1 |
| digits | labelflip_noniid | 72.2% +- 0.4 | **72.6%** +- 0.4 | 52.0% +- 6.0 | 49.8% +- 2.1 | 38.0% +- 1.6 | 72.2% +- 0.4 |

Scenarios: `clean_iid` nobody attacks; `labelflip_iid` 3 label-flipping attackers; `signflip_iid` 3 attackers send -3 x their honest update; `clean_noniid` each client holds 3 digit classes;
`labelflip_noniid` the same with 3 label-flipping attackers. Non-IID was run on digits only (Breast Cancer has 2 classes, so a label-skew split is not meaningful).

## What the results say (and do not say)
1. **TrustFed is not the best everywhere.** With IID data and 3 attackers, median (95.1%), trimmed mean (94.8%) and TrustFed (94.9%) on digits are within noise of each other. On Breast Cancer
   TrustFed is highest under label flipping (97.8%) and Krum under sign flipping (96.2% vs 95.6%), but those gaps are 1-2 points on 143 test samples. Against FedAvg (80.7% digits, 92.3% Breast Cancer under label flipping, below 10% under sign flipping) the gain is large and clear.
2. **Where TrustFed is different: no accuracy cost when nobody attacks and the honest data is non-IID.** In `clean_noniid` FedAvg and TrustFed reach 94.3%, while median (78.8%), trimmed mean (81.0%) and Krum (36.6%) lose a lot, because honest clients with different classes look like outliers to those methods.
   TrustFed also reports trust scores, flags and reasons, which the other methods do not.
3. **Non-IID plus attack is still unsolved.** TrustFed (72.2%) equals FedAvg (72.2%) there and flagged between 0 and 2 of the 3 attackers at the end; the other robust methods are far worse (52.0%, 49.8%, 38.0%). This matches the known limit from the MNIST runs.
4. **FedProx behaves like FedAvg** in every scenario (for example 81.0% vs 80.7%, and 8.8% under sign flipping). That is expected: it targets data heterogeneity, not attackers, and mu was not tuned.
5. **False alarms on tiny shards.** In the clean Breast Cancer runs (about 43 samples per client) TrustFed's relative rule flagged honest clients at the end in all 3 seeds (1, 2 and 3 of clients 0 to 2). Accuracy was not affected (97.9%), but it shows the detector is noisier with very little data per client.
6. **Not tested:** other attacks (backdoors, adaptive attackers), more than 3 seeds, larger models, hospital-scale data, Dirichlet partitions, tuning of FedProx or of the baselines.

## Healthcare dataset in the live demo and phone clients
Live demo: choose Dataset = Breast Cancer, press Start. Phone experiment: choose the dataset before Create. The phone page and the bots read the dataset from the server and train a 30-feature, 2-class softmax regression locally (62 parameters).
Honest scope: public benchmark data served by the server, not private hospital data; a real healthcare deployment would need real consent, privacy and security work that this prototype does not have.
