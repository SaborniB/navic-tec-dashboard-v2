# NavIC Blue Research Dashboard

## What changed
- Modern navy / electric-blue Streamlit design.
- **Removed labeled benchmark evaluation** entirely from the new dashboard.
- Three pretrained models remain intact and are imported from the original `navic_all_in_one.py`.
- Automatic PRN selection, interactive TEC and probability plots, prediction comparison and anomaly indicators.
- Browser downloads for predictions CSV, TEC PNG, anomaly PNG and a complete ZIP (including processed data, model comparison, metadata and a text research report).
- No writing to `src/` or `outputs/` by the new dashboard.
- Input validation and bounded data size / inference batches.

## Install and run
Put `navic_dashboard_blue.py`, `navic_all_in_one.py`, `requirements.txt` and the **three existing** `.pth` weights together in your Streamlit repository root.

```powershell
cd D:\NavIC\NavIC_Streamlit
py -3.12 -m pip install --no-compile -r requirements.txt
py -3.12 -m streamlit run navic_dashboard_blue.py
```

## Deploy
Test the CSV analysis locally, then push the new dashboard and requirements file to GitHub. Set the Streamlit Community Cloud **main file path** to `navic_dashboard_blue.py` (or deploy it as a separate app first).

```powershell
git add navic_dashboard_blue.py requirements.txt navic_all_in_one.py
git commit -m "Add blue research dashboard with device downloads"
git push origin main
```

Keep your existing `.pth` files unchanged. If the model files are in the repository root, set the weights folder to `.`.

## Important distinctions
- **No labeled benchmark screen** means no newly calculated accuracy, precision, recall, F1 or confusion matrix. The comparison is of predictions and anomaly rates on uploaded unlabeled data.
- Downloads save through the visitor's browser, not automatically to a chosen device folder.
- Results are held in the current session and in-memory ZIP buffers, not persisted on the cloud server. Streamlit Community Cloud memory limits still apply.
- This code has been syntax-checked, but it has not been end-to-end tested with your private model weights and sample CSV files.


## Automated anomaly inference report
After running the analysis, the dashboard displays a prominent **FINAL INFERENCE**: **ANOMALY DETECTED** when at least a majority of loaded models flag one or more windows, **POSSIBLE ANOMALY — NO MODEL CONSENSUS** when only a minority flag windows, or **NO ANOMALY DETECTED** otherwise. The report is downloadable as TXT and bundled in the ZIP alongside `anomaly_intervals.csv`. Intervals are time-of-week seconds and represent overlapping model windows, not verified physical events. The decision threshold is user-adjustable and the models' scores should not be interpreted as calibrated confidence.
