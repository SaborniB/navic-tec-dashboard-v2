"""NavIC research pipeline + Streamlit dashboard.
CLI: python navic_all_in_one.py --data-dir "D:/OLD DATA" --weights-dir .
UI:  streamlit run navic_all_in_one.py
Dependencies: pip install streamlit torch numpy pandas scikit-learn matplotlib plotly
"""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

F_L5, F_S = 1176.45e6, 2492.028e6
DISPERSION = 40.3 * (1 / F_L5**2 - 1 / F_S**2)
MODEL_FILES = {"GatedDeltaNet": "gated_deltanet_weights.pth", "Bi-GRU": "bigru_weights.pth", "TCN": "tcn_weights.pth"}

class StableGatedDeltaBlock(nn.Module):
    def __init__(self, d_in=2, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.q_proj = nn.Linear(d_in, d_state)
        self.k_proj = nn.Linear(d_in, d_state)
        self.v_proj = nn.Linear(d_in, d_state)
        self.gate_alpha = nn.Linear(d_in, d_state)
        self.gate_beta  = nn.Linear(d_in, 1)
        self.out_proj = nn.Linear(d_state, d_state)
        self.norm = nn.LayerNorm(d_state)

    def forward(self, x):
        b, seq_len, _ = x.shape
        S = torch.zeros(b, self.d_state, self.d_state, device=x.device)
        outputs = []
        for t in range(seq_len):
            xt = x[:, t, :]
            k = F.normalize(self.k_proj(xt), p=2, dim=-1)
            q = F.normalize(self.q_proj(xt), p=2, dim=-1)
            v = self.v_proj(xt)
            alpha = torch.sigmoid(self.gate_alpha(xt)).unsqueeze(-1)
            beta  = torch.sigmoid(self.gate_beta(xt)).unsqueeze(-1)
            retrieved = torch.bmm(S, k.unsqueeze(-1))
            err = v.unsqueeze(-1) - retrieved
            update = beta * torch.bmm(err, k.unsqueeze(1))
            S = alpha * S + update
            y_t = torch.bmm(S, q.unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)
        hidden_seq = torch.stack(outputs, dim=1)
        return self.norm(self.out_proj(hidden_seq))

class StableGatedDeltaNet(nn.Module):
    def __init__(self, d_in=2, d_state=16):
        super().__init__()
        self.ssm = StableGatedDeltaBlock(d_in, d_state)
        self.head = nn.Sequential(
            nn.Linear(d_state, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        h = self.ssm(x)
        return self.head(torch.mean(h, dim=1))

class BiGRU(nn.Module):
    def __init__(self, d_in=2, hidden_dim=16):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(torch.mean(out, dim=1))

class TCNBlock(nn.Module):
    def __init__(self, channels=16, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.padding = padding
    def forward(self, x):
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return self.relu(out)

class TCN(nn.Module):
    def __init__(self, d_in=2, channels=16):
        super().__init__()
        self.in_conv = nn.Conv1d(d_in, channels, kernel_size=1)
        self.b1 = TCNBlock(channels, dilation=1)
        self.b2 = TCNBlock(channels, dilation=2)
        self.b3 = TCNBlock(channels, dilation=4)
        self.head = nn.Sequential(
            nn.Linear(channels, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.in_conv(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        return self.head(torch.mean(x, dim=2))

def build_model(name):
    return {"GatedDeltaNet": StableGatedDeltaNet, "Bi-GRU": BiGRU, "TCN": TCN}[name]()

def locate_weights(folder, filename):
    folder = Path(folder)
    matches = list(folder.rglob(filename)) if folder.exists() else []
    return matches[0] if matches else None

def load_models(weights_dir):
    models, errors = {}, {}
    for name, filename in MODEL_FILES.items():
        path = locate_weights(weights_dir, filename)
        if path is None:
            errors[name] = f"Missing {filename} under {weights_dir}"
            continue
        try:
            model = build_model(name)
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=True)
            model.eval()
            models[name] = model
        except Exception as exc:
            errors[name] = f"{path}: {exc}"
    return models, errors

def preprocess(l5, s, prn=2, window=60, stride=15):
    pr, lock = f"PR-{prn} (m)", f"Lock Time-{prn} (s)"
    required = ["TOWC", pr, lock]
    for band, df in [("L5", l5), ("S", s)]:
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f"{band} missing columns: {sorted(missing)}")
    a = l5[required].copy(); b = s[required].copy()
    for frame in (a, b):
        for c in required:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
        frame.dropna(subset=["TOWC"], inplace=True)
        frame.drop_duplicates(subset="TOWC", inplace=True)
    df = pd.merge(a, b, on="TOWC", suffixes=("_L5", "_S")).sort_values("TOWC").reset_index(drop=True)
    if len(df) < window:
        raise ValueError(f"Only {len(df)} matching epochs; need at least {window}")
    valid = (df[f"{lock}_L5"] >= 30) & (df[f"{lock}_S"] >= 30)
    delta = (df[f"{pr}_L5"] - df[f"{pr}_S"]).where(valid)
    delta = delta.mask(delta.diff().abs() > 50).interpolate().bfill().ffill()
    if delta.isna().all() or delta.std() == 0:
        raise ValueError("No usable pseudorange difference after filtering")
    df["sTEC_TECU"] = delta / DISPERSION / 1e16
    mean = df["sTEC_TECU"].rolling(900, min_periods=60).mean().bfill().ffill()
    std = df["sTEC_TECU"].rolling(900, min_periods=60).std().bfill().ffill()
    signal = ((df["sTEC_TECU"] - mean) / (std + 1e-4)).replace([np.inf, -np.inf], np.nan).fillna(0)
    derivative = signal.diff().fillna(0)
    df["scaled_delta_sTEC"] = signal
    df["signal_derivative"] = derivative
    starts = list(range(0, len(df) - window + 1, stride))
    X = np.stack([np.column_stack((signal.iloc[i:i+window], derivative.iloc[i:i+window])) for i in starts]).astype("float32")
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite model inputs")
    return df, X, starts

def predict(models, X, batch_size=128):
    results = {}
    for name, model in models.items():
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(X), batch_size):
                logits = model(torch.from_numpy(X[i:i+batch_size]))
                chunks.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
        results[name] = np.concatenate(chunks)
    return results

def save_run(outdir, df, starts, predictions, window=60, labels=None):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "processed_tec.csv", index=False)
    result = pd.DataFrame({"start_row": starts, "end_row": [i+window-1 for i in starts], "start_TOWC": [df.TOWC.iloc[i] for i in starts], "end_TOWC": [df.TOWC.iloc[i+window-1] for i in starts]})
    for name, probabilities in predictions.items():
        result[name + "_probability"] = probabilities
        result[name + "_anomaly"] = (probabilities >= .5).astype(int)
    if labels is not None:
        result["label"] = labels
    result.to_csv(outdir / "predictions.csv", index=False)
    metrics = {}
    if labels is not None:
        y = np.asarray(labels).reshape(-1).astype(int)
        if len(y) != len(result):
            raise ValueError(f"Labels length {len(y)} does not match {len(result)} windows")
        for name, probabilities in predictions.items():
            yp = (probabilities >= .5).astype(int)
            metrics[name] = {"accuracy": float(accuracy_score(y,yp)), "precision": float(precision_score(y,yp,zero_division=0)), "recall": float(recall_score(y,yp,zero_division=0)), "f1": float(f1_score(y,yp,zero_division=0)), "confusion_matrix": confusion_matrix(y,yp,labels=[0,1]).tolist()}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(figsize=(12,4))
    ax.plot(df["TOWC"], df["sTEC_TECU"], linewidth=.8)
    ax.set(xlabel="TOWC", ylabel="Slant TEC (TECU)", title="NavIC Slant TEC")
    fig.tight_layout(); fig.savefig(outdir / "tec_plot.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12,4))
    for name, probs in predictions.items():
        ax.plot(result["end_TOWC"], probs, label=name, alpha=.8)
    ax.axhline(.5, color="black", linestyle="--", linewidth=.8)
    ax.set(xlabel="TOWC", ylabel="Anomaly probability", title="Trained model predictions")
    ax.legend(); fig.tight_layout(); fig.savefig(outdir / "anomaly_plot.png", dpi=160); plt.close(fig)
    return result, metrics

def run_csv(l5_path, s_path, weights_dir, outdir, prn=2):
    models, errors = load_models(weights_dir)
    if not models:
        raise FileNotFoundError("No compatible model weights loaded: " + str(errors))
    df, X, starts = preprocess(pd.read_csv(l5_path), pd.read_csv(s_path), prn=prn)
    predictions = predict(models, X)
    result, metrics = save_run(outdir, df, starts, predictions)
    (Path(outdir) / "run_info.json").write_text(json.dumps({"L5":str(l5_path), "S":str(s_path), "models":list(models), "model_errors":errors, "windows":len(X), "note":"No ground-truth labels supplied; metrics are not computed. Pseudorange-derived TEC can contain instrumental bias."},indent=2))
    return df, result, errors

def run_npz(npz_path, weights_dir, outdir):
    models, errors = load_models(weights_dir)
    if not models:
        raise FileNotFoundError("No compatible weights: " + str(errors))
    data = np.load(npz_path)
    X = data["test_X"].astype("float32")
    y = data["test_y"].reshape(-1).astype(int)
    probabilities = predict(models, X)
    outdir = Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    results = pd.DataFrame({"sample":np.arange(len(y)),"label":y})
    metrics = {}
    for name, p in probabilities.items():
        yp = (p>=.5).astype(int)
        results[name+"_probability"] = p
        results[name+"_anomaly"] = yp
        metrics[name] = {"accuracy":float(accuracy_score(y,yp)),"precision":float(precision_score(y,yp,zero_division=0)),"recall":float(recall_score(y,yp,zero_division=0)),"f1":float(f1_score(y,yp,zero_division=0)),"confusion_matrix":confusion_matrix(y,yp,labels=[0,1]).tolist()}
    results.to_csv(outdir/"test_predictions.csv",index=False)
    (outdir/"test_metrics.json").write_text(json.dumps(metrics,indent=2))
    (outdir/"model_load_errors.json").write_text(json.dumps(errors,indent=2))
    return metrics

def cli():
    parser=argparse.ArgumentParser(description="Run all NavIC analysis and save outputs")
    parser.add_argument("--data-dir",default=".")
    parser.add_argument("--weights-dir",default=".")
    parser.add_argument("--output-dir",default="outputs")
    parser.add_argument("--npz",default=None,help="Optional labeled benchmark .npz")
    parser.add_argument("--prn",type=int,default=2)
    args=parser.parse_args()
    root=Path(args.data_dir)
    out=Path(args.output_dir)/datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(levelname)s %(message)s",handlers=[logging.StreamHandler(),logging.FileHandler(out/"run.log",encoding="utf8")])
    pairs=sorted(root.rglob("SATB_L5.csv"))
    # Also accept user CSV filenames with suffixes, e.g. SATB_L5 (1).csv
    pairs += sorted(p for p in root.rglob("SATB_L5*.csv") if p not in pairs)
    count=0
    for l5 in pairs:
        suffix=l5.name[len("SATB_L5"):]
        s=l5.with_name("SATB_S"+suffix)
        if not s.exists():
            logging.warning("No matching S-band file for %s",l5);continue
        target=out/f"pair_{count+1:03d}"
        try:
            df,preds,errors=run_csv(l5,s,args.weights_dir,target,args.prn)
            logging.info("Saved %s (%d windows)",target,len(preds));count+=1
            if errors:logging.warning("Model issues: %s",errors)
        except Exception:
            logging.exception("Failed processing %s",l5)
    npz=args.npz or next((str(p) for p in [root/"irnss_benchmark_data_full.npz",root/"irnss_benchmark_data.npz"] if p.exists()),None)
    if npz:
        try:
            metrics=run_npz(npz,args.weights_dir,out/"benchmark")
            logging.info("Benchmark metrics: %s",metrics)
        except Exception:logging.exception("Benchmark failed")
    if not count and not npz:
        logging.warning("No CSV pairs or benchmark data found")
    logging.info("Outputs saved in %s",out.resolve())

def dashboard():
    import streamlit as st
    import plotly.express as px
    st.set_page_config(page_title="NavIC TEC Research",page_icon="🛰️",layout="wide")
    st.title("🛰️ NavIC / IRNSS TEC Anomaly Workbench")
    st.caption("Actual PyTorch model inference; outputs are saved locally. Models detect anomalies, not event types.")
    with st.sidebar:
        st.header("Settings")
        weights_dir=st.text_input("Model weights folder",value=".")
        output_dir=st.text_input("Output folder",value="outputs")
        prn=st.number_input("PRN channel",min_value=1,max_value=30,value=2)
    models,errors=load_models(weights_dir)
    st.write("Loaded models:",", ".join(models) if models else "None")
    for name,error in errors.items():st.warning(f"{name}: {error}")
    tab1,tab2=st.tabs(["TEC CSV analysis","Labeled benchmark evaluation"])
    with tab1:
        l5=st.file_uploader("Upload SATB_L5.csv",type="csv",key="l5")
        s=st.file_uploader("Upload SATB_S.csv",type="csv",key="s")
        if st.button("Run analysis and save",disabled=not(l5 and s and models)):
            try:
                with st.spinner("Processing telemetry and running neural networks..."):
                    df,X,starts=preprocess(pd.read_csv(l5),pd.read_csv(s),int(prn))
                    predictions=predict(models,X)
                    out=Path(output_dir)/datetime.now().strftime("%Y%m%d_%H%M%S")
                    result,_=save_run(out,df,starts,predictions)
                st.success(f"Saved outputs in {out.resolve()}")
                st.metric("Aligned epochs",len(df));st.metric("Analyzed windows",len(result))
                st.plotly_chart(px.line(df,x="TOWC",y="sTEC_TECU",title="Slant TEC"),use_container_width=True)
                columns=[c for c in result if c.endswith("_probability")]
                st.plotly_chart(px.line(result,x="end_TOWC",y=columns,title="Neural network anomaly probabilities"),use_container_width=True)
                st.dataframe(result,use_container_width=True)
                st.download_button("Download predictions CSV",result.to_csv(index=False),"predictions.csv","text/csv")
            except Exception as exc:st.error(f"Analysis failed: {exc}")
    with tab2:
        uploaded=st.file_uploader("Upload irnss_benchmark_data_full.npz (contains test_X and test_y)",type="npz")
        if st.button("Evaluate models and save",disabled=not(uploaded and models)):
            try:
                out=Path(output_dir)/("benchmark_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
                out.mkdir(parents=True,exist_ok=True)
                path=out/"uploaded_benchmark.npz";path.write_bytes(uploaded.getvalue())
                metrics=run_npz(path,weights_dir,out)
                st.success(f"Saved benchmark results to {out.resolve()}")
                st.dataframe(pd.DataFrame(metrics).T.drop(columns="confusion_matrix"),use_container_width=True)
                for name,metric in metrics.items():st.write(name,"confusion matrix:",metric["confusion_matrix"])
            except Exception as exc:st.error(f"Benchmark failed: {exc}")

if __name__ == "__main__":
    import sys
    if any("streamlit" in str(arg).lower() for arg in sys.argv[:1]):
        dashboard()
    else:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            is_streamlit=get_script_run_ctx(suppress_warning=True) is not None
        except ImportError:
            is_streamlit=False
        if is_streamlit:dashboard()
        else:cli()
