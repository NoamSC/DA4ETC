#!/usr/bin/env python
"""Val-loss plateau snapshot / anti-noise-peak audit.

Motivation: near convergence, selecting the checkpoint by best val-*accuracy*
chases validation NOISE -- the acc peak can sit several epochs off the true
val-*loss* minimum, so the "best" weights are a noisy over-fit of the val set.
This tool parses a training log, smooths the val-loss curve, and reports:

  * the epoch picked by best val-acc          (what best_model.pth usually is)
  * the epoch of the true (smoothed) val-loss minimum
  * the smoothed-val-loss PLATEAU-ONSET epoch (first epoch whose smoothed loss
    is within `--rel` of the eventual floor for `--patience` consecutive epochs)
  * a verdict: CLEAN (acc-peak == loss floor / plateau) or NOISE-PEAK (acc-peak
    is off the plateau) with the acc/loss magnitude of the discrepancy.

Two modes:
  audit  : print the report (default).
  snap   : additionally copy the plateau-epoch weights to
           <weights_dir>/best_model_plateau.pth if they exist, else fall back to
           best_model.pth and write plateau_marker.json documenting the choice.

Log formats supported (auto-detected):
  attn : "[epoch N] train_loss=.. val_loss=.. val_acc=NN.NN%"
  fsnet: "[eN] train loss=.. acc=..% | val loss=.. cls=C rec=R acc=NN.NN%"
         (uses the cls component as the classification val-loss when present)
  df   : "Epoch N: ... \n  Val Loss=L, Accuracy=NN.NN%"

Usage:
  plateau_snapshot.py LOG [--fmt attn|fsnet|df|auto] [--mode audit|snap]
                          [--weights-dir DIR] [--rel 0.003] [--patience 4]
                          [--smooth 3] [--json OUT.json]
"""
import argparse, json, re, shutil
from pathlib import Path


def parse_attn(text):
    rows = []
    for m in re.finditer(r"\[epoch (\d+)\] train_loss=([0-9.]+) val_loss=([0-9.]+) val_acc=([0-9.]+)%", text):
        rows.append(dict(epoch=int(m[1]), train=float(m[2]), val=float(m[3]), acc=float(m[4])))
    return rows


def parse_fsnet(text):
    rows = []
    # prefer the cls component as the classification-relevant val loss
    for m in re.finditer(
        r"\[e(\d+)\] train loss=([0-9.]+) acc=[0-9.]+% \| val loss=([0-9.]+)(?: cls=([0-9.]+) rec=[0-9.]+)? acc=([0-9.]+)%",
        text):
        cls = float(m[4]) if m[4] else None
        rows.append(dict(epoch=int(m[1]), train=float(m[2]),
                         val=cls if cls is not None else float(m[3]),
                         val_total=float(m[3]), acc=float(m[5])))
    return rows


def parse_df(text):
    rows = []
    for m in re.finditer(r"Epoch (\d+):\s*Train Loss=([0-9.]+),[^\n]*\n\s*Val Loss=([0-9.]+), Accuracy=([0-9.]+)%", text):
        rows.append(dict(epoch=int(m[1]), train=float(m[2]), val=float(m[3]), acc=float(m[4])))
    return rows


PARSERS = {"attn": parse_attn, "fsnet": parse_fsnet, "df": parse_df}


def autodetect(text):
    if re.search(r"\[epoch \d+\] train_loss=", text):
        return "attn"
    if re.search(r"\[e\d+\] train loss=", text):
        return "fsnet"
    if re.search(r"Epoch \d+:\s*Train Loss=", text):
        return "df"
    return None


def ema(xs, span):
    if span <= 1:
        return list(xs)
    a = 2.0 / (span + 1.0)
    out, s = [], xs[0]
    for x in xs:
        s = a * x + (1 - a) * s
        out.append(s)
    return out


def analyze(rows, rel, patience, smooth):
    epochs = [r["epoch"] for r in rows]
    val = [r["val"] for r in rows]
    acc = [r["acc"] for r in rows]
    sval = ema(val, smooth)

    # acc-peak (what best_model.pth selects): first epoch reaching max acc
    amax = max(acc)
    i_acc = acc.index(amax)

    # true smoothed val-loss minimum
    vmin = min(sval)
    i_lossmin = sval.index(vmin)
    floor = vmin

    # plateau onset: first epoch from which the NEXT `patience` smoothed losses
    # are all within rel*floor of the floor (and not improving by more than rel)
    i_plateau = i_lossmin
    for i in range(len(sval)):
        window = sval[i:i + patience]
        if len(window) < min(patience, len(sval) - i):
            pass
        near = all(abs(w - floor) <= rel * abs(floor) for w in sval[i:])
        if near:
            i_plateau = i
            break

    return dict(epochs=epochs, val=val, sval=sval, acc=acc,
                i_acc=i_acc, i_lossmin=i_lossmin, i_plateau=i_plateau,
                floor=floor)


def verdict(a, rows, rel):
    i_acc, i_lm, i_pl = a["i_acc"], a["i_lossmin"], a["i_plateau"]
    ep = a["epochs"]
    # acc-peak on the plateau (>= plateau onset) and near loss floor?
    on_plateau = ep[i_acc] >= ep[i_pl]
    loss_at_acc = a["sval"][i_acc]
    loss_gap = (loss_at_acc - a["floor"]) / abs(a["floor"])
    acc_gap = a["acc"][i_acc] - a["acc"][i_lm]
    clean = on_plateau and loss_gap <= 2 * rel
    return dict(clean=clean, on_plateau=on_plateau,
                loss_gap_pct=round(100 * loss_gap, 3),
                acc_gap_at_lossmin=round(acc_gap, 3),
                pick_epoch=ep[i_pl])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--fmt", default="auto", choices=["auto", "attn", "fsnet", "df"])
    ap.add_argument("--mode", default="audit", choices=["audit", "snap"])
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--rel", type=float, default=0.003)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    text = Path(args.log).read_text()
    fmt = args.fmt if args.fmt != "auto" else autodetect(text)
    if not fmt:
        raise SystemExit("could not auto-detect log format")
    rows = PARSERS[fmt](text)
    if not rows:
        raise SystemExit(f"no epoch rows parsed with fmt={fmt}")

    a = analyze(rows, args.rel, args.patience, args.smooth)
    v = verdict(a, rows, args.rel)
    ep = a["epochs"]

    print(f"log            : {args.log}")
    print(f"format         : {fmt}   ({len(rows)} epochs, e{ep[0]}..e{ep[-1]})")
    print(f"val-loss metric: {'cls-component' if fmt=='fsnet' else 'total'}")
    print(f"best val-ACC   : e{ep[a['i_acc']]}  acc={a['acc'][a['i_acc']]:.2f}%  "
          f"(what best_model.pth selects)")
    print(f"val-loss MIN   : e{ep[a['i_lossmin']]}  smoothed_loss={a['floor']:.4f}")
    print(f"plateau ONSET  : e{ep[a['i_plateau']]}  "
          f"(smoothed loss within {args.rel*100:.1f}% of floor thereafter)")
    print(f"acc-peak vs loss-floor: loss +{v['loss_gap_pct']:.3f}%, "
          f"acc {v['acc_gap_at_lossmin']:+.3f}pp")
    print(f"VERDICT        : {'CLEAN (acc-peak sits on the val-loss plateau)' if v['clean'] else 'NOISE-PEAK (acc-peak is off the loss plateau)'}")

    out = dict(log=args.log, fmt=fmt, n_epochs=len(rows),
               best_val_acc_epoch=ep[a["i_acc"]], best_val_acc=a["acc"][a["i_acc"]],
               val_loss_min_epoch=ep[a["i_lossmin"]], val_loss_floor=a["floor"],
               plateau_onset_epoch=ep[a["i_plateau"]],
               verdict="clean" if v["clean"] else "noise-peak",
               loss_gap_pct=v["loss_gap_pct"], acc_gap_pp=v["acc_gap_at_lossmin"],
               params=dict(rel=args.rel, patience=args.patience, smooth=args.smooth))

    if args.mode == "snap" and args.weights_dir:
        wd = Path(args.weights_dir)
        pick_ep = ep[a["i_plateau"]]
        src = wd / f"model_weights_epoch_{pick_ep}.pth"
        dst = wd / "best_model_plateau.pth"
        if src.exists():
            shutil.copy2(src, dst)
            out["snapshot"] = dict(source=str(src), dest=str(dst), epoch=pick_ep,
                                   note="plateau-epoch weights")
            print(f"SNAP           : copied {src.name} -> {dst.name} (e{pick_ep})")
        else:
            fallback = wd / "best_model.pth"
            if fallback.exists():
                shutil.copy2(fallback, dst)
                out["snapshot"] = dict(source=str(fallback), dest=str(dst),
                                       epoch=None,
                                       note="plateau-epoch weights unavailable; "
                                            "copied best_model.pth (verdict=%s)" % out["verdict"])
                print(f"SNAP           : e{pick_ep} weights absent; "
                      f"copied best_model.pth -> {dst.name}")
            else:
                print("SNAP           : no weights found to snapshot")
        (wd / "plateau_marker.json").write_text(json.dumps(out, indent=2))
        print(f"marker         : {wd/'plateau_marker.json'}")

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"json           : {args.json}")


if __name__ == "__main__":
    main()
