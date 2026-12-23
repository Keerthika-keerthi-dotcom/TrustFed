"""Automated PDF report for one experiment (reportlab, charts drawn natively, no other dependency).

Everything in the report is computed from the rounds stored in the database. The conclusion text is generated from those numbers;
the limitations section is the project's fixed list of known limits.
"""
from __future__ import annotations
import io, time

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether
    AVAILABLE = True
except ImportError:                                    # pragma: no cover
    AVAILABLE = False

BLUE, RED, GREY, GREEN = "#2a7ae2", "#d6453d", "#8a94a6", "#2b9a66"
LIMITS = [
    "TrustFed detects attackers only while they are a minority. With about half or more of the clients attacking, the median reference is itself corrupted and the method fails (3 of 6 attackers broke it in our test).",
    "The fixed trust limit of 0.3 over-flags in long runs because honest clients' trust also drifts down; the relative rule (below 0.5 x median trust) is the one to read.",
    "After the model converges, the difference between attacker and honest weights shrinks, so late-round detection is weaker.",
    "With strongly non-IID data (2 classes per client) honest clients look different from each other and TrustFed gives no benefit over FedAvg (63.4% vs 62.5% in our MNIST test).",
    "Precision, recall, F1 and false positive rate need ground truth about who attacked. That exists only in the simulation or when demo clients declare it; a real deployment has no such label.",
    "This is an industrial-style prototype with near-real-time rounds. It is not a production system and cloud/HTTPS deployment and load testing were not part of these results.",
]


def pct(x, d=1):
    return "-" if x is None else ("%.*f%%" % (d, 100 * x))


def _chart_accuracy(rounds):
    pts = [(r.get("round", i + 1), 100 * r["accuracy"]) for i, r in enumerate(rounds) if r.get("accuracy") is not None]
    if len(pts) < 2:
        return None
    W, H = 460, 170
    d = Drawing(W, H + 20)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 40, 22, W - 55, H - 20
    lp.data = [pts]
    lp.lines[0].strokeColor = colors.HexColor(BLUE)
    lp.lines[0].strokeWidth = 1.6
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax = min(xs), max(xs)
    lo = max(0, int(min(ys) // 10 * 10))
    lp.yValueAxis.valueMin, lp.yValueAxis.valueMax = lo, 100
    lp.yValueAxis.valueStep = 10 if 100 - lo > 30 else 5
    lp.xValueAxis.labelTextFormat = "%d"
    lp.yValueAxis.labelTextFormat = "%d%%"
    for ax in (lp.xValueAxis, lp.yValueAxis):
        ax.labels.fontSize = 7
        ax.strokeColor = colors.HexColor("#c9ced8")
    lp.yValueAxis.gridStrokeColor = colors.HexColor("#e6e9ef")
    lp.yValueAxis.visibleGrid = True
    # shade the rounds in which the attack was on (known only in the simulation / declared by clients)
    on = [r.get("round", i + 1) for i, r in enumerate(rounds) if r.get("malicious")]
    if on and max(xs) > min(xs):
        x0 = lp.x + (min(on) - min(xs)) / (max(xs) - min(xs)) * lp.width
        x1 = lp.x + (max(on) - min(xs)) / (max(xs) - min(xs)) * lp.width
        d.add(Rect(x0, lp.y, max(x1 - x0, 1), lp.height, fillColor=colors.HexColor("#fdeceb"), strokeColor=None))
        d.add(String(x0 + 3, lp.y + lp.height - 9, "attack on", fontSize=7, fillColor=colors.HexColor(RED)))
    d.add(lp)
    d.add(String(lp.x + lp.width / 2 - 20, 4, "round", fontSize=7, fillColor=colors.HexColor("#555")))
    return d


def _flag_colour(rounds):
    last = next((r for r in reversed(rounds) if isinstance(r.get("trust"), list)), None)
    return last


def _chart_trust_bars(last, truth):
    tr = last["trust"]
    n = len(tr)
    d = Drawing(460, 150)
    bc = VerticalBarChart()
    bc.x, bc.y, bc.width, bc.height = 40, 24, 405, 110
    bc.data = [tr]
    bc.valueAxis.valueMin, bc.valueAxis.valueMax, bc.valueAxis.valueStep = 0, 1, 0.25
    bc.valueAxis.labels.fontSize = 7
    bc.categoryAxis.categoryNames = [str(i) for i in range(n)]
    bc.categoryAxis.labels.fontSize = 7
    bc.barWidth = 8
    fl = set(last.get("flagged_rel", []))
    for i in range(n):
        bad = i in fl or (truth and i in truth)
        bc.bars[(0, i)].fillColor = colors.HexColor(RED if bad else BLUE)
    bc.bars.strokeColor = None
    d.add(bc)
    d.add(String(40, 140, "Trust per client in the last round (red = flagged or attacker)", fontSize=7, fillColor=colors.HexColor("#555")))
    return d


def _chart_trust_lines(rounds, truth):
    R = [r for r in rounds if isinstance(r.get("trust"), list)]
    if len(R) < 2:
        return None
    n = len(R[0]["trust"])
    W, H = 460, 170
    d = Drawing(W, H + 14)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 40, 22, W - 55, H - 20
    flagged_ever = {i for r in R for i in r.get("flagged_rel", [])}
    data, cols = [], []
    for i in range(n):
        data.append([(r.get("round", k + 1), r["trust"][i]) for k, r in enumerate(R) if len(r["trust"]) > i])
        cols.append(RED if (i in truth or i in flagged_ever) else GREY)
    lp.data = data
    for i, c in enumerate(cols):
        lp.lines[i].strokeColor = colors.HexColor(c)
        lp.lines[i].strokeWidth = 1.2 if c == RED else 0.7
    xs = [p[0] for p in data[0]]
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax = min(xs), max(xs)
    lp.yValueAxis.valueMin, lp.yValueAxis.valueMax, lp.yValueAxis.valueStep = 0, 1, 0.25
    lp.xValueAxis.labelTextFormat = "%d"
    for ax in (lp.xValueAxis, lp.yValueAxis):
        ax.labels.fontSize = 7
        ax.strokeColor = colors.HexColor("#c9ced8")
    lp.yValueAxis.visibleGrid = True
    lp.yValueAxis.gridStrokeColor = colors.HexColor("#e6e9ef")
    d.add(lp)
    d.add(String(40, H + 4, "Trust over time (red = flagged at some point or known attacker, grey = never flagged)", fontSize=7, fillColor=colors.HexColor("#555")))
    return d


def _table(rows, widths=None, head=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d5d9e2")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1f6")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st))
    return t


def conclusion(exp, summ, paired):
    out = []
    if summ["final_accuracy"] is not None:
        out.append("After %d rounds the global model reached %s accuracy (best %s)." % (summ["rounds"], pct(summ["final_accuracy"]), pct(summ["best_accuracy"])))
    det = summ["detection"]
    if summ["has_detector"] and det.get("available"):
        r, f = det["relative_rule"], det["fixed_rule"]
        out.append("Scored against the known attackers, the relative rule had precision %s, recall %s, F1 %s and false positive rate %s; the fixed 0.3 rule had precision %s and false positive rate %s."
                   % (pct(r["precision"]), pct(r["recall"]), pct(r["f1"]), pct(r["false_positive_rate"]), pct(f["precision"]), pct(f["false_positive_rate"])))
        if f["false_positive_rate"] is not None and f["false_positive_rate"] > 0.1:
            out.append("The fixed rule flagged many honest clients, which is why the relative rule is used for the alerts.")
    elif summ["has_detector"]:
        out.append("No ground truth was recorded for this experiment, so detection quality cannot be scored; the flags shown are what the detector decided.")
    if summ["attacker_weight_share"] is not None and summ["attack_rounds"]:
        out.append("During the %d rounds with an attack, the attackers' average share of the aggregate was %s." % (summ["attack_rounds"], pct(summ["attacker_weight_share"])))
    if paired:
        out.append("On the same clients the paired %s run (experiment %d) ended at %s, so the difference in final accuracy is %+.1f percentage points."
                   % ("FedAvg" if not paired["has_detector"] else "TrustFed", paired["id"], pct(paired["final_accuracy"]),
                      100 * (summ["final_accuracy"] - paired["final_accuracy"]) if summ["final_accuracy"] is not None and paired["final_accuracy"] is not None else float("nan")))
    if summ.get("mean_participants") is not None and summ["n_clients"] and summ["mean_participants"] < summ["n_clients"] - 1e-9:
        out.append("Partial participation: on average %.1f of %d clients took part per round." % (summ["mean_participants"], summ["n_clients"]))
    return out


def build_pdf(exp, rounds, summ, expl, first_flag, paired=None) -> bytes:
    if not AVAILABLE:
        raise RuntimeError("reportlab is not installed (pip install reportlab)")
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, spaceAfter=4, alignment=0)
    H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=12, spaceAfter=4, textColor=colors.HexColor("#1b2330"))
    B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    SM = ParagraphStyle("sm", parent=B, fontSize=8, textColor=colors.HexColor("#666"))
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="TrustFed report - experiment %d" % exp["id"], author="TrustFed")
    cfg = exp.get("config") or {}
    S = []
    S.append(Paragraph("TrustFed experiment report", H1))
    S.append(Paragraph("%s &nbsp;|&nbsp; experiment %d &nbsp;|&nbsp; generated %s" % (_esc(exp["name"]), exp["id"], time.strftime("%Y-%m-%d %H:%M")), SM))
    S.append(Paragraph("1. Experiment details", H2))
    rows = [["Name", exp["name"]], ["Source", exp["source"]], ["Status", exp["status"]], ["Clients", str(exp["n_clients"])],
            ["Rounds stored", str(summ["rounds"])], ["Method", "TrustFed (trust-weighted)" if summ["has_detector"] else "FedAvg (no trust weighting)"]]
    keys = [k for k in ("alpha", "warmup", "thr", "flag_rel", "k", "clip", "p", "floor", "min_clients", "round_timeout_s", "recovery") if k in cfg and cfg[k] is not None]
    if keys and summ["has_detector"]:
        rows.append(["Settings", ", ".join("%s=%s" % (k, cfg[k]) for k in keys)])
    cell = ParagraphStyle("cell", parent=B, fontSize=8.5, leading=11)
    S.append(_table([[Paragraph(_esc(a), cell), Paragraph(_esc(b), cell)] for a, b in rows], [38 * mm, 130 * mm], head=False))
    S.append(Paragraph("2. Accuracy", H2))
    ch = _chart_accuracy(rounds)
    if ch is not None:
        S.append(ch)
        S.append(Paragraph("Global model accuracy per round. Shaded area: rounds in which the attack was on (where known).", SM))
    else:
        S.append(Paragraph("No per-round accuracy was stored for this experiment.", B))
    last = _flag_colour(rounds)
    truth = set(next((r["malicious"] for r in reversed(rounds) if r.get("malicious")), []))
    if summ["has_detector"] and last is not None:
        S.append(Paragraph("3. Client trust scores", H2))
        S.append(KeepTogether([_chart_trust_bars(last, truth)]))
        tl = _chart_trust_lines(rounds, truth)
        if tl is not None:
            S.append(tl)
        trows = [["Client", "Trust", "Weight", "Flagged now", "First flagged (round)", "Known attacker"]]
        for i, t in enumerate(last["trust"]):
            trows.append([str(i), "%.3f" % t, pct((last.get("weights") or [None] * len(last["trust"]))[i]), "yes" if i in last.get("flagged_rel", []) else "no",
                          str(first_flag.get(i, "-")), ("yes" if i in truth else "no") if truth or any("malicious" in r for r in rounds) else "unknown"])
        S.append(_table(trows))
        S.append(Paragraph("4. Malicious detection results", H2))
        flagged = [c for c in expl["clients"] if c["status"] == "flagged"]
        if flagged:
            for c in flagged:
                S.append(Paragraph("<b>Client %d</b> (trust %.2f): %s" % (c["client"], c["trust"], " ".join(_esc(r["text"]) for r in c["reasons"])), B))
        else:
            S.append(Paragraph("No client is flagged in the last round (relative rule).", B))
        if not expl["has_diagnostics"]:
            S.append(Paragraph("This run was stored before per-round diagnostics existed, so the cosine and update-size reasons are not available.", SM))
        S.append(Paragraph("5. Evaluation metrics", H2))
        det = summ["detection"]
        if det.get("available"):
            mrows = [["Rule", "Precision", "Recall", "F1", "False positive rate", "TP / FP / FN / TN"]]
            for label, k in (("Relative (trust < 0.5 x median)", "relative_rule"), ("Fixed (trust < 0.3)", "fixed_rule")):
                m = det[k]
                mrows.append([label, pct(m["precision"]), pct(m["recall"]), pct(m["f1"]), pct(m["false_positive_rate"]),
                              "%d / %d / %d / %d" % (m["tp"], m["fp"], m["fn"], m["tn"])])
            S.append(_table(mrows))
            S.append(Paragraph(_esc(det["note"]) + " Rounds with ground truth: %d." % det["rounds_with_truth"], SM))
        else:
            S.append(Paragraph(_esc(det.get("note", "Not available.")), B))
    else:
        S.append(Paragraph("3. Client trust scores", H2))
        S.append(Paragraph("FedAvg gives every client weight in proportion to its data size, so it has no trust scores or detector.", B))
    S.append(Paragraph("6. Conclusion", H2))
    for line in conclusion(exp, summ, paired):
        S.append(Paragraph("&bull; " + _esc(line), B))
    S.append(Paragraph("7. Limitations", H2))
    for line in LIMITS:
        S.append(Paragraph("&bull; " + _esc(line), B))
    S.append(Spacer(1, 8))
    S.append(Paragraph("Generated automatically from the stored rounds of this experiment. No numbers are typed in by hand.", SM))
    doc.build(S)
    return buf.getvalue()


def _esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
