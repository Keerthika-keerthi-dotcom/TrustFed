"""Live simulation: FedAvg and TrustFed run side by side, one round every `interval` seconds, on the SAME
data and SAME start model. An admin can switch the attack (label flipping) on and off while it runs.

Honest scope: the clients are simulated inside the server process (scikit-learn digits dataset, a small
softmax-regression model). It shows the trust logic reacting live; it is not real devices and not the MNIST CNN.
Every round is also written to the database, so a finished live run can be reopened later like any experiment.
"""
from __future__ import annotations
import json, threading, time
import numpy as np
from . import db
from . import datasets as dsets, attacks as atk, privacy
from .engine import TrustEngine, aggregate, validate_config

D = dsets.dim("digits")
MODES = ("fedavg", "trustfed")
HISTORY_CAP = 400


class LiveError(Exception):
    def __init__(self, code, msg):
        self.code, self.msg = code, msg


def _load_data(seed: int, clients: int, dataset: str = "digits"):
    if not dsets.available():
        raise LiveError(503, "live mode needs scikit-learn (pip install scikit-learn)")
    return dsets.load(dataset, seed, clients)


def _probs(v, X, dataset="digits"):
    return dsets.probs(v, X, dataset)


def _train(v, X, y, epochs=5, lr=0.5, dataset="digits"):
    return dsets.train(v, X, y, dataset, epochs, lr)


class LiveSim:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.thread: threading.Thread | None = None
        self.s = self._empty()

    @staticmethod
    def _empty():
        return dict(state="idle", round=0, max_rounds=0, interval=1.0, clients=0, bad=0, attack=False, events=[], alerts=[],
                    dropout=0.0, recovery=False, active=[], dataset="digits", attack_type="label_flip", dp={}, privacy=None,
                    methods={m: dict(accuracy=[], trust=None, weights=None, flagged=[], bad_share=[], exp_id=None,
                                     trust_hist=[], flag_hist=[], norm_bad=[], norm_honest=[], round_ms=[], norms=None) for m in MODES},
                    started_at=None, error=None)

    # ------------------------------------------------------------------ control
    def start(self, clients=10, bad=3, interval=1.0, max_rounds=60, seed=0, attack=False, actor="admin", dropout=0.0, recovery=False, dataset="digits", attack_type="label_flip", dp=None):
        if not (3 <= clients <= 20):
            raise LiveError(400, "clients must be 3..20")
        if not (0 <= bad and bad * 2 < clients):
            raise LiveError(400, "bad must be 0 and fewer than half of the clients")
        if not (0.05 <= interval <= 10):
            raise LiveError(400, "interval must be 0.05..10 seconds")
        if not (1 <= max_rounds <= 300):
            raise LiveError(400, "max_rounds must be 1..300")
        if dataset not in dsets.SPECS:
            raise LiveError(400, "dataset must be one of %s" % sorted(dsets.SPECS))
        try:
            atk.check(attack_type)
            dp = privacy.validate(dp)
        except (ValueError, TypeError) as ex:
            raise LiveError(400, str(ex))
        if not (0.0 <= dropout <= 0.6):
            raise LiveError(400, "dropout must be between 0 and 0.6")
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise LiveError(409, "a live run is already running")
            data = _load_data(seed, clients, dataset)          # raises 503 if scikit-learn is missing
            self.stop_ev = threading.Event()
            self.s = self._empty()
            s = self.s
            s.update(state="running", max_rounds=max_rounds, interval=interval, clients=clients, bad=bad,
                     attack=bool(attack), started_at=time.time(), dropout=float(dropout), recovery=bool(recovery), dataset=dataset, attack_type=attack_type, dp=dp,
                     privacy=privacy.summary(dp, max_rounds) if dp else None)
            con = db.connect(self.db_path)
            try:
                for m in MODES:
                    cfg = validate_config(dict(mode=m, warmup=2, recovery=bool(recovery) and m == "trustfed",
                                               **(dict(min_clients=3) if dropout > 0 else {})))
                    cur = con.execute(
                        "INSERT INTO experiments(name, source, n_clients, param_dim, config, status, global_model, engine_state, created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                        ("LIVE %s, %d of %d clients can attack, %s" % (dataset, bad, clients, m), "live-sim", clients, dsets.dim(dataset), json.dumps(cfg),
                         "live", np.zeros(dsets.dim(dataset), "<f4").tobytes(), json.dumps([1.0] * clients), time.time()))
                    s["methods"][m]["exp_id"] = cur.lastrowid
                db.audit(con, actor, "live.start", dict(clients=clients, bad=bad, interval=interval, max_rounds=max_rounds, dropout=dropout, recovery=bool(recovery), dataset=dataset, attack_type=attack_type, dp=dp,
                                                         experiments=[s["methods"][m]["exp_id"] for m in MODES]))
            finally:
                con.close()
            if attack:
                s["events"].append(dict(round=0, text="attack ON from the start (%s)" % attack_type))
            self.thread = threading.Thread(target=self._run, args=(data, seed), daemon=True, name="trustfed-live")
            self.thread.start()

    def set_attack(self, on: bool, actor="admin", attack_type=None):
        if attack_type is not None:
            try:
                atk.check(attack_type)
            except ValueError as ex:
                raise LiveError(400, str(ex))
        with self.lock:
            if self.s["state"] != "running":
                raise LiveError(409, "no live run is running")
            if self.s["bad"] == 0:
                raise LiveError(409, "this run has no attacker clients (bad=0)")
            if attack_type is not None:
                self.s["attack_type"] = attack_type
            if self.s["attack"] != on:
                self.s["attack"] = on
                self.s["events"].append(dict(round=self.s["round"], text="attack %s after round %d%s" % ("ON" if on else "OFF", self.s["round"], " (%s)" % self.s["attack_type"] if on else "")))
        con = db.connect(self.db_path)
        try:
            db.audit(con, actor, "live.attack", dict(on=on, attack_type=attack_type))
        finally:
            con.close()

    def stop(self, actor="admin"):
        with self.lock:
            running = self.thread is not None and self.thread.is_alive()
            if not running:
                raise LiveError(409, "no live run is running")
            self.stop_ev.set()
        self.thread.join(timeout=10)
        con = db.connect(self.db_path)
        try:
            db.audit(con, actor, "live.stop")
        finally:
            con.close()

    def status(self):
        with self.lock:
            s = json.loads(json.dumps(self.s))
        for m in MODES:
            for k in ("accuracy", "bad_share", "trust_hist", "flag_hist", "norm_bad", "norm_honest", "round_ms"):
                s["methods"][m][k] = s["methods"][m][k][-HISTORY_CAP:]
        return s

    # ------------------------------------------------------------------ worker
    def _run(self, data, seed):
        Xtr, ytr, Xte, yte, shards = data
        with self.lock:
            n, bad, max_rounds, interval = self.s["clients"], self.s["bad"], self.s["max_rounds"], self.s["interval"]
            dropout, recovery, dataset = self.s["dropout"], self.s["recovery"], self.s["dataset"]
            dpc = dict(self.s["dp"])
        DIM, CLS = dsets.dim(dataset), dsets.SPECS[dataset]["classes"]
        engines = {m: TrustEngine(n, dict(mode=m, warmup=2, recovery=bool(recovery) and m == "trustfed",
                                          **(dict(min_clients=3) if dropout > 0 else {}))) for m in MODES}
        arng = np.random.default_rng(seed + 12345)
        xrng = np.random.default_rng(seed + 54321)             # attacks and privacy noise
        glob = {m: np.zeros(DIM) for m in MODES}
        con = db.connect(self.db_path)
        final = "finished"
        prev_flag: list = []
        try:
            for rnd in range(max_rounds):
                if self.stop_ev.is_set():
                    final = "stopped"
                    break
                with self.lock:
                    attacking, atype = self.s["attack"], self.s["attack_type"]
                active = np.ones(n, bool)                                # which clients are online this round (same for both methods)
                if dropout > 0:
                    active = arng.random(n) >= dropout
                    while active.sum() < 3:
                        active[arng.integers(n)] = True
                with self.lock:
                    self.s["active"] = [int(i) for i in np.flatnonzero(active)]
                for m in MODES:
                    t_start = time.time()
                    U = np.zeros((n, DIM))
                    lacc = {}
                    for ci in np.flatnonzero(active):
                        ys = ytr[shards[ci]]
                        lacc[int(ci)] = round(dsets.accuracy(glob[m], Xtr[shards[ci]], ys, dataset), 4)   # global model on the client's own data, before training
                        evil = attacking and ci < bad
                        if evil and atk.flips_labels(atype):
                            ys = (ys + 1) % CLS                      # label-flipping attacker
                        d = dsets.train(glob[m], Xtr[shards[ci]], ys, dataset) - glob[m]
                        if evil:
                            d = atk.transform(atype, d, xrng)
                        if dpc:
                            d = privacy.clip_and_noise(d, dpc["clip"], dpc["noise"], xrng)
                        U[ci] = d
                    sizes = [len(shards[ci]) for ci in range(n)]
                    res = engines[m].step(U, sizes, rnd, active=active)
                    glob[m] = aggregate(glob[m], res)
                    acc = dsets.accuracy(glob[m], Xte, yte, dataset)
                    w = [float(x) for x in res["weights"]]
                    flagged = [int(i) for i in np.flatnonzero(res["flagged_rel"])]
                    data_row = dict(round=rnd + 1, accuracy=acc, trust=[float(x) for x in res["trust"]], weights=w,
                                    flagged=[int(i) for i in np.flatnonzero(res["flagged"])], flagged_rel=flagged,
                                    norms=[float(x) for x in res["raw_norms"]], gamma=float(res["gamma"]),
                                    attack_on=bool(attacking), attack_type=atype if attacking else None, malicious=list(range(bad)) if attacking else [],
                                    attacks={str(i): atype for i in range(bad)} if attacking else {}, local_acc={str(k): v for k, v in lacc.items()},
                                    participants=[int(i) for i in res["active"]], skipped=[int(i) for i in np.flatnonzero(~active)],
                                    cos=[round(float(x), 6) for x in res["cos"]], norm_ratio=[round(float(x), 4) for x in res["norm_ratio"]],
                                    clipped=[int(i) for i in np.flatnonzero(res["clipped"])],
                                    boosted=[int(i) for i in np.flatnonzero(res["boosted"])], penalised=[int(i) for i in np.flatnonzero(res["penalised"])])
                    norms = data_row["norms"]
                    with self.lock:
                        mm = self.s["methods"][m]
                        mm["accuracy"].append(acc)
                        mm["trust"], mm["weights"], mm["flagged"] = data_row["trust"], w, flagged
                        mm["bad_share"].append(float(sum(w[:bad])))
                        mm["norms"] = norms
                        nb = [norms[ci] for ci in range(bad) if active[ci]]
                        nh = [norms[ci] for ci in range(bad, n) if active[ci]]
                        mm["norm_bad"].append(float(np.mean(nb)) if nb else None)
                        mm["norm_honest"].append(float(np.mean(nh)) if nh else None)
                        mm["round_ms"].append(round((time.time() - t_start) * 1000, 1))
                        if m == "trustfed":
                            mm["trust_hist"].append(data_row["trust"])
                            mm["flag_hist"].append([1 if i in flagged else 0 for i in range(n)])
                            med = float(np.sort(res["trust"])[(n - 1) // 2])
                            prev = set(prev_flag)
                            for i in flagged:
                                if i not in prev:
                                    self.s["alerts"].append(dict(round=rnd + 1, client=i, kind="flagged",
                                                                 text="Round %d: client %d flagged as suspicious (trust %.2f vs median %.2f)" % (rnd + 1, i, res["trust"][i], med)))
                            for i in prev:
                                if i not in flagged:
                                    self.s["alerts"].append(dict(round=rnd + 1, client=i, kind="cleared", text="Round %d: client %d no longer flagged" % (rnd + 1, i)))
                            self.s["alerts"] = self.s["alerts"][-100:]
                            db.flag_transitions(con, mm["exp_id"], rnd + 1, flagged, prev_flag, data_row["trust"])
                            prev_flag = list(flagged)
                        eid = mm["exp_id"]
                    con.execute("INSERT INTO rounds(experiment_id, round_no, data, created_at) VALUES(?,?,?,?)", (eid, rnd, json.dumps(data_row), time.time()))
                    con.execute("UPDATE experiments SET current_round=?, global_model=?, engine_state=? WHERE id=?",
                                (rnd + 1, glob[m].astype("<f4").tobytes(), json.dumps(engines[m].state()), eid))
                with self.lock:
                    self.s["round"] = rnd + 1
                if self.stop_ev.wait(interval):
                    final = "stopped"
                    break
        except Exception as ex:                                      # never leave the run "running" after a crash
            final = "error"
            with self.lock:
                self.s["error"] = "%s: %s" % (type(ex).__name__, ex)
        finally:
            try:
                with self.lock:
                    ids = [self.s["methods"][m]["exp_id"] for m in MODES]
                    self.s["state"] = final
                for eid in ids:
                    con.execute("UPDATE experiments SET status='closed' WHERE id=?", (eid,))
            finally:
                con.close()
