"""Development-only V6 calibration screen. Run from the V5 Extended project root.
This script never reads the independent test data or changes V4/V5 files.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def logit(x):
    p = np.clip(np.asarray(x, dtype=float), 1e-6, 1-1e-6)
    return np.log(p/(1-p)).reshape(-1, 1)

def fit_calibrator(kind, p, y, w):
    if kind == "platt":
        return LogisticRegression(C=1.0, max_iter=300).fit(logit(p), y, sample_weight=w)
    return IsotonicRegression(out_of_bounds="clip").fit(p, y, sample_weight=w)

def predict_calibrator(kind, model, p):
    if kind == "platt":
        return model.predict_proba(logit(p))[:, 1]
    return model.predict(p)

def weights(tbl):
    counts = tbl.groupby(["domain", "parent_episode_id"])["target"].transform("size")
    nparents = tbl.groupby("domain")["parent_episode_id"].transform("nunique")
    w = 1.0/(counts.to_numpy()*nparents.to_numpy())
    return w * (len(w)/w.sum())

def ece(y, p):
    bins = np.minimum((p*10).astype(int), 9)
    return sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
               for b in range(10) if np.any(bins == b))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.cwd())
    a = ap.parse_args()
    root = a.root.resolve()
    src = root / "Results/v5/mixed_motion_evaluation/matched_validation_predictions.csv.gz"
    out = root / "Results/v6/step123_calibration"
    if out.exists():
        raise SystemExit(f"Output already exists: {out}. Preserve it; use a separate root for a rerun.")
    assert src.is_file(), f"Missing: {src}. Run from the extracted project folder."
    digest = sha(src)
    cols = ["episode_id","parent_episode_id","dataset","domain","scenario","frame",
            "sensor_index","target","recovery_eligible","fold","v5_combined","v5_combined_oof",
            "v4_deployment_calibrated"]
    d = pd.read_csv(src, usecols=cols)
    assert len(d) == 359569 and d.parent_episode_id.nunique() == 16
    assert set(d.domain) == {"historical", "mixed_motion"}
    assert set(d.fold) == {0, 1, 2, 3}
    assert set(d.sensor_index) == {0, 1, 2} and set(d.target) == {0, 1}
    assert not d.duplicated(["episode_id", "frame", "sensor_index"]).any()
    assert d.loc[d.domain=="historical","parent_episode_id"].astype(str).str.startswith("validation_").all()
    assert set(d.loc[d.domain=="mixed_motion","parent_episode_id"].astype(str).unique()) == {
        "v5dev_Town01_616", "v5dev_Town02_617", "v5dev_Town03_613", "v5dev_Town03_618",
        "v5dev_Town04_614", "v5dev_Town04_619", "v5dev_Town05_615", "v5dev_Town05_620"
    }
    assert d.groupby("parent_episode_id").fold.nunique().eq(1).all()
    assert d.recovery_eligible.isin([True, False]).all()
    eligible = d.recovery_eligible.astype(bool).to_numpy()
    y = d.target.to_numpy(dtype=int)
    raw = d.v5_combined.to_numpy(dtype=float)
    pcols = {"raw_v5":raw, "archived_platt_v5":d.v5_combined_oof.to_numpy(dtype=float),
             "frozen_v4_calibrated":d.v4_deployment_calibrated.to_numpy(dtype=float)}
    for p in pcols.values():
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    # Criteria recorded before fits. Exploratory selection, not an independent test.
    protocol = dict(scope="development validation only", selected_after_independent_test_history=True,
        rows=len(d), parents=16, folds=4, fit_population="recovery eligible only",
        grouping="existing parent-disjoint folds; equal domain and parent weights",
        comparisons=["global_platt","sensor_platt","global_isotonic","sensor_isotonic"],
        brier_gate="recovery Brier lower than both raw V5 and archived Platt V5 pooled; no increase over either in either broad domain",
        ap_gate="all-target AP no more than 0.001 below raw V5; exploratory tolerance fixed in this script",
        note="Do not promote or deploy this candidate without fresh parent-disjoint confirmation.",
        input_sha256=digest)
    out.mkdir(parents=True)
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2))
    print("[PASS] 359,569 development targets; 16 parent groups; no independent test file read", flush=True)
    methods = [(scope, kind) for scope in ("global","sensor") for kind in ("platt","isotonic")]
    for scope, kind in methods:
        name=f"{scope}_{kind}"
        pred=np.full(len(d), np.nan)
        for fold in range(4):
            train=(d.fold.to_numpy()!=fold)&eligible
            hold=(d.fold.to_numpy()==fold)
            assert set(d.loc[train,"parent_episode_id"]).isdisjoint(d.loc[hold,"parent_episode_id"])
            for s in ([None] if scope=="global" else [0,1,2]):
                tr=train.copy(); te=hold.copy()
                if s is not None:
                    tr &= d.sensor_index.to_numpy()==s
                    te &= d.sensor_index.to_numpy()==s
                assert len(np.unique(y[tr]))==2 and te.any()
                model=fit_calibrator(kind,raw[tr],y[tr],weights(d.loc[tr]))
                pred[te]=predict_calibrator(kind,model,raw[te])
        assert np.isfinite(pred).all()
        pcols[name]=np.clip(pred,0,1)
        print("OOF completed:",name,flush=True)
    prior=np.full(len(d),np.nan)
    for f in range(4):
        tr=(d.fold.to_numpy()!=f)&eligible; te=d.fold.to_numpy()==f
        prior[te]=np.average(y[tr],weights=weights(d.loc[tr]))
    pcols["fold_fitted_constant"]=prior
    rows=[]
    groups={"all":np.ones(len(d),dtype=bool), "recovery_all":eligible}
    for domain in ("historical","mixed_motion"):
        groups[f"recovery_{domain}"]=eligible&(d.domain.to_numpy()==domain)
    for sid, sensor in enumerate(("camera","lidar","radar")):
        groups[f"recovery_{sensor}"]=eligible&(d.sensor_index.to_numpy()==sid)
    for group, mask in groups.items():
        yy=y[mask]
        for name, p in pcols.items():
            pp=p[mask]
            rows.append(dict(group=group,method=name,targets=len(yy),positive_rate=float(yy.mean()),
                brier=brier_score_loss(yy,pp),log_loss=log_loss(yy,np.clip(pp,1e-6,1-1e-6),labels=[0,1]),
                ap=average_precision_score(yy,pp),auc=roc_auc_score(yy,pp),ece=ece(yy,pp)))
    table=pd.DataFrame(rows)
    table.to_csv(out/"calibration_metrics.csv",index=False)
    summary=table.pivot(index="method",columns="group",values="brier")
    ranks=[]
    for scope,kind in methods:
        n=f"{scope}_{kind}"
        pooled=summary.loc[n,"recovery_all"]
        pooled_ok=pooled < min(summary.loc["raw_v5","recovery_all"],summary.loc["archived_platt_v5","recovery_all"])-1e-9
        domain_ok=all(summary.loc[n,g] <= min(summary.loc["raw_v5",g],summary.loc["archived_platt_v5",g])+1e-9
                      for g in ("recovery_historical","recovery_mixed_motion"))
        ap_vals=table[table.group=="all"].set_index("method").ap
        ap_ok=ap_vals[n] >= ap_vals["raw_v5"]-0.001
        ranks.append(dict(method=n,recovery_brier=float(pooled),pooled_brier_pass=bool(pooled_ok),
                          domain_brier_pass=bool(domain_ok),ap_pass=bool(ap_ok),passes_screen=bool(pooled_ok and domain_ok and ap_ok)))
    gate=pd.DataFrame(ranks).sort_values("recovery_brier")
    gate.to_csv(out/"candidate_screen.csv",index=False)
    # Save paired scores with metadata for later development analyses, not a fitted production model.
    scored=d[["episode_id","parent_episode_id","domain","scenario","frame","sensor_index","target","recovery_eligible","fold"]].copy()
    for name, p in pcols.items(): scored[name]=p
    scored.to_csv(out/"oof_predictions.csv.gz",index=False,compression="gzip")
    assert sha(src)==digest
    feasible=gate[gate.passes_screen]
    report=dict(**protocol,source_unchanged=True,independent_test_loaded=False,
                selected_candidate=None if feasible.empty else str(feasible.iloc[0].method),
                deployment_approved=False,fresh_confirmation_required=True)
    (out/"verification.json").write_text(json.dumps(report,indent=2))
    print("\n===== RECOVERY CALIBRATION (lower Brier is better) =====")
    print(summary[["recovery_all","recovery_historical","recovery_mixed_motion"]].round(6).to_string())
    print("\n===== EXPLORATORY DEVELOPMENT GATE =====")
    print(gate.round(6).to_string(index=False))
    print("\nSelected development candidate:",report["selected_candidate"])
    print("STEP 123 COMPLETE — no test data read; no deployment approval")
    print("Saved:",out)

if __name__=="__main__":
    main()
