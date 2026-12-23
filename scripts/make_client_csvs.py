"""Create one CSV file per client from a dataset, to test "true local data" training.

Each file is client_<i>.csv with the feature columns first and the integer label in the LAST column (no header).
Features are already scaled like the model expects (digits: pixel/16, Breast Cancer: standardised with the training statistics).
The shards are exactly the ones the server would have given the clients (same split, same held-out test set), so accuracy is comparable.

    python scripts/make_client_csvs.py --dataset breast-cancer --clients 4 --out client_csvs [--classes-per-client 3]

Then create the phone experiment with "Local CSV data" selected, open the client page on each device and choose its own file,
or run the bots with --csv-dir client_csvs. The server never receives these rows, only model updates.
Honest scope: the CSVs come from a public dataset; for your own data keep the same column layout and the same feature scaling.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trustfed import datasets as dsets

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="breast-cancer", choices=sorted(dsets.SPECS))
ap.add_argument("--clients", type=int, default=4)
ap.add_argument("--out", default="client_csvs")
ap.add_argument("--classes-per-client", type=int, default=None, help="non-IID label skew (needs a dataset with more than 2 classes)")
a = ap.parse_args()
if a.classes_per_client and dsets.SPECS[a.dataset]["classes"] < 3:
    sys.exit("label skew needs at least 3 classes")
Xtr, ytr, _, _, shards = dsets.load(a.dataset, 0, a.clients, a.classes_per_client)
os.makedirs(a.out, exist_ok=True)
for i, ids in enumerate(shards):
    rows = np.column_stack([Xtr[ids], ytr[ids]])
    np.savetxt(os.path.join(a.out, "client_%d.csv" % i), rows, delimiter=",", fmt=["%.6g"] * Xtr.shape[1] + ["%d"])
    print("client_%d.csv: %d rows, %d features + label" % (i, len(ids), Xtr.shape[1]))
