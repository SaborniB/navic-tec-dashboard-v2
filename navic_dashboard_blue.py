"""NavIC blue research dashboard. Inference only; no benchmark upload or server-side output files."""
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from navic_all_in_one import MODEL_FILES, load_models, preprocess, predict

st.set_page_config(page_title='NavIC | TEC Anomaly Research', page_icon='🛰️', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
:root{color-scheme:dark}
.stApp{background:radial-gradient(ellipse at 75% 0%,#103d75 0%,#081c39 42%,#061326 100%);color:#e8f2ff}
[data-testid="stSidebar"]{background:#091c37;border-right:1px solid #22466e}
.block-container{max-width:1460px;padding-top:1.5rem;padding-bottom:3rem}
h1,h2,h3{color:#edf6ff!important;letter-spacing:-.025em}
p,label,[data-testid="stCaptionContainer"]{color:#c0d4ef}
[data-testid="stMetric"]{background:linear-gradient(130deg,#12365d,#0c2444);border:1px solid #275a8b;padding:1.1rem;border-radius:15px}
[data-testid="stMetricValue"]{color:#6bc9ff}
[data-testid="stFileUploader"],[data-testid="stDataFrame"]{border-radius:12px}
.stButton>button[kind="primary"],.stDownloadButton>button{background:linear-gradient(110deg,#1675d1,#0b9fe6);color:#fff;border:1px solid #57b8ff;border-radius:10px}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button:hover{background:#0967b9;color:white}
[data-baseweb="tab-list"]{gap:12px}
[data-baseweb="tab"]{color:#b9d5f6;background:#102e51;border-radius:9px}
[data-baseweb="tab"][aria-selected="true"]{color:white;background:#1467ac}
</style>''', unsafe_allow_html=True)

MAX_UPLOAD_MB=80
MAX_ROWS=350_000
MAX_WINDOWS=20_000
COLORS={'GatedDeltaNet':'#38bdf8','Bi-GRU':'#a78bfa','TCN':'#34d399'}

@st.cache_resource(show_spinner='Loading pretrained models…')
def cached_models(folder,stamp):
    return load_models(folder)

def read_csv(upload):
    if upload is None or not upload.name.lower().endswith('.csv'):
        raise ValueError('Upload a valid CSV file for each frequency band.')
    if upload.size>MAX_UPLOAD_MB*1024**2:
        raise ValueError(f'{upload.name} exceeds the {MAX_UPLOAD_MB} MB limit.')
    frame=pd.read_csv(upload,nrows=MAX_ROWS+1,low_memory=False)
    if frame.empty or len(frame)>MAX_ROWS:
        raise ValueError(f'{upload.name} must have between 1 and {MAX_ROWS:,} data rows.')
    if frame.columns.duplicated().any():
        raise ValueError(f'{upload.name} has duplicate column names.')
    if 'TOWC' not in frame.columns:
        raise ValueError(f'{upload.name} has no TOWC column.')
    return frame

def prns(l5,s):
    pat=re.compile(r'^PR-(\d+) \(m\)$')
    def find(df):
        return {int(m.group(1)) for col in df.columns if (m:=pat.match(col)) and f'Lock Time-{m.group(1)} (s)' in df.columns}
    return sorted(find(l5)&find(s))

def sample(df,n=6500):
    return df.iloc[::max(1,(len(df)+n-1)//n)]

def style_fig(fig,height=390):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#0d2747',plot_bgcolor='#0d2747',font_color='#dcecff',height=height,margin=dict(l=22,r=22,t=45,b=35),legend=dict(orientation='h',y=-0.24))
    fig.update_xaxes(gridcolor='#25496c',zerolinecolor='#25496c')
    fig.update_yaxes(gridcolor='#25496c',zerolinecolor='#25496c')
    return fig

def png_plot(x,series,title,ylabel,threshold=None):
    fig,ax=plt.subplots(figsize=(12,4.2),dpi=125)
    for name,values in series.items():
        ax.plot(x,values,label=name,lw=1.3,color=COLORS.get(name,'#208ecb'))
    if threshold is not None: ax.axhline(threshold,color='#d64e53',ls='--',lw=1,label='Threshold')
    ax.set(title=title,xlabel='Time of week (seconds)',ylabel=ylabel)
    ax.grid(alpha=.2)
    if len(series)>1 or threshold is not None: ax.legend(loc='best')
    fig.tight_layout();out=io.BytesIO();fig.savefig(out,format='png');plt.close(fig)
    return out.getvalue()

def zip_bytes(files):
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for filename,content in files.items():z.writestr(filename,content)
    return output.getvalue()

def inference_summary(result, model_names):
    """Decision is majority voting per window; avoid equating any one flag with consensus."""
    n=len(model_names)
    votes=result['models_flagging_anomaly'].to_numpy(dtype=int)
    majority_needed=n//2+1
    majority=votes>=majority_needed
    any_flag=votes>0
    unanimous=votes==n
    if majority.any():
        status='ANOMALY DETECTED'
        detail=(f'An anomaly is present according to majority agreement among the '
                f'{n} loaded model(s) in {int(majority.sum())} analysis window(s).')
    elif any_flag.any():
        status='POSSIBLE ANOMALY — NO MODEL CONSENSUS'
        detail=(f'At least one model flagged {int(any_flag.sum())} window(s), '
                'but none reached the majority-vote threshold. Manual review is recommended.')
    else:
        status='NO ANOMALY DETECTED'
        detail='No loaded model flagged any analyzed window at the selected score threshold.'
    return {'status':status,'detail':detail,'majority_windows':int(majority.sum()),
            'any_model_windows':int(any_flag.sum()),'unanimous_windows':int(unanimous.sum()),
            'majority_needed':majority_needed,'models_loaded':n}

def report_text(meta,comparison,intervals):
    inf=meta['inference']
    lines=['NAVIC / IRNSS TEC ANOMALY DETECTION — INFERENCE REPORT','',
           'FINAL INFERENCE: '+inf['status'],inf['detail'],'',
           f"Generated UTC: {meta['timestamp']}",f"Satellite PRN: {meta['prn']}",
           f"Aligned epochs: {meta['epochs']}",f"Analysis windows: {meta['windows']}",
           f"Decision threshold: {meta['threshold']:.2f}",
           f"Majority requirement: {inf['majority_needed']} of {inf['models_loaded']} models",
           f"Majority-positive windows: {inf['majority_windows']}",
           f"Any-model-positive windows: {inf['any_model_windows']}",
           f"Unanimous-positive windows: {inf['unanimous_windows']}",'',
           'MODEL PREDICTIONS (UNLABELED DATA)']
    for item in comparison.to_dict('records'):
        lines.append(f"{item['Model']}: {item['Anomaly windows']} flagged windows ({item['Flagged %']:.2f}%), mean score {item['Mean probability']:.4f}")
    lines += ['','FLAGGED TIME INTERVALS (TOWC seconds; majority vote)']
    if intervals.empty:
        lines.append('None detected by majority vote.')
    else:
        for row in intervals.head(100).to_dict('records'):
            lines.append(f"{row['start_TOWC']:.3f} to {row['end_TOWC']:.3f}; peak model votes {int(row['max_votes'])}")
        if len(intervals)>100:lines.append(f'... {len(intervals)-100} additional intervals in anomaly_intervals.csv')
    lines += ['', 'SCIENTIFIC INTERPRETATION',
              'This is an automated model inference, not a verified physical event.',
              'A negative inference does not establish that no ionospheric disturbance occurred.',
              'Scores are model outputs for overlapping time windows; they are not calibrated confidence values.',
              'Without ground-truth labels, accuracy, precision, recall, F1 and confusion matrices cannot be computed.',
              'Pseudorange-derived TEC may contain receiver/satellite instrumental bias.',
              'Anomaly detection does not identify a solar flare, geomagnetic storm or other cause.',
              'This report is automatically generated for research exploration.']
    return '\n'.join(lines).encode('utf-8')

def flagged_intervals(result,needed):
    """Merge consecutive majority-positive overlapping windows into time intervals."""
    flagged=result.loc[result['models_flagging_anomaly']>=needed]
    groups=[]
    for row in flagged.itertuples(index=False):
        start=float(row.start_TOWC);end=float(row.end_TOWC)
        votes=int(row.models_flagging_anomaly)
        if groups and start<=groups[-1]['end_TOWC']:
            groups[-1]['end_TOWC']=max(end,groups[-1]['end_TOWC'])
            groups[-1]['max_votes']=max(votes,groups[-1]['max_votes'])
            groups[-1]['windows']+=1
        else:
            groups.append({'start_TOWC':start,'end_TOWC':end,'max_votes':votes,'windows':1})
    return pd.DataFrame(groups,columns=['start_TOWC','end_TOWC','max_votes','windows'])

with st.sidebar:
    st.title('🛰️ NavIC Lab')
    st.caption('Dual-frequency TEC • Research workbench')
    weights_dir=st.text_input('Model weights directory',value='.',help='Use . if checkpoints are beside the app files')
    threshold=st.slider('Anomaly decision threshold',0.05,0.95,0.50,0.05)
    batch_size=st.select_slider('Inference batch size',options=[8,16,32,64],value=16)
    st.divider()
    st.info('Files are processed in the app session. Click Download to save results to your own device; no results are written to the server outputs folder.')
    st.caption('Pretrained models • CPU-compatible • No event-type classification')

folder=Path(weights_dir)
stamps=tuple((name,(folder/name).stat().st_mtime_ns if (folder/name).is_file() else None) for name in MODEL_FILES.values())
models,errors=cached_models(str(folder),stamps)
st.title('🛰️ NavIC / IRNSS TEC Anomaly Dashboard')
st.caption('Blue research workspace  /  GatedDeltaNet · Bi-GRU · TCN  /  Satellite pseudorange analysis')
a,b,c=st.columns(3)
a.metric('Models available',f'{len(models)} / 3')
b.metric('Decision threshold',f'{threshold:.2f}')
c.metric('Inference','Pretrained • CPU')
if errors:
    with st.expander('Checkpoint diagnostics',expanded=not bool(models)):
        for name,error in errors.items():st.warning(f'{name}: {error}')
if not models:st.error('No compatible model checkpoints found. Check the folder and .pth filenames.')

analysis_tab,method_tab=st.tabs(['📡 TEC analysis & model comparison','📘 Research methodology'])
with analysis_tab:
    st.subheader('Upload NavIC measurements')
    left,right=st.columns(2)
    with left:l5_file=st.file_uploader('L5 frequency CSV',type=['csv'],key='l5')
    with right:s_file=st.file_uploader('S frequency CSV',type=['csv'],key='s')
    if l5_file and s_file:
        try:
            l5_df=read_csv(l5_file);s_df=read_csv(s_file)
            available=prns(l5_df,s_df)
            if not available:raise ValueError('No common PRN found with matching PR-N (m) and Lock Time-N (s) columns.')
            prn=st.selectbox('Satellite / PRN channel',available,index=available.index(2) if 2 in available else 0)
            st.caption(f'L5: {len(l5_df):,} rows · S: {len(s_df):,} rows · Available PRNs: {", ".join(map(str,available))}')
            signature=(l5_file.name,l5_file.size,s_file.name,s_file.size,prn,threshold,tuple(sorted(models)))
            if st.session_state.get('run_signature')!=signature:
                st.session_state.pop('run',None)
            if st.button('▶ Analyze satellite telemetry',type='primary',disabled=not bool(models),use_container_width=True):
                with st.spinner('Aligning epochs, computing TEC and running neural networks…'):
                    processed,X,starts=preprocess(l5_df,s_df,prn=prn)
                    if len(X)>MAX_WINDOWS:raise ValueError(f'Too many analysis windows: {len(X):,}; limit is {MAX_WINDOWS:,}. Upload a shorter CSV.')
                    scores=predict(models,X,batch_size=batch_size)
                    starts=np.asarray(starts,dtype=int);ends=starts+X.shape[1]-1
                    result=pd.DataFrame({'start_row':starts,'end_row':ends,'start_TOWC':processed['TOWC'].iloc[starts].to_numpy(),'end_TOWC':processed['TOWC'].iloc[ends].to_numpy()})
                    for name,values in scores.items():
                        result[f'{name}_probability']=values
                        result[f'{name}_anomaly']=(values>=threshold).astype(int)
                    flag_cols=[f'{name}_anomaly' for name in scores]
                    flags=result[flag_cols].to_numpy()
                    result['models_flagging_anomaly']=flags.sum(axis=1)
                    result['majority_anomaly']=(result['models_flagging_anomaly']>=len(scores)//2+1).astype(int)
                    inference=inference_summary(result,list(scores))
                    intervals=flagged_intervals(result,inference['majority_needed'])
                    comparison=pd.DataFrame([{'Model':name,'Anomaly windows':int(result[f'{name}_anomaly'].sum()),'Flagged %':round(100*result[f'{name}_anomaly'].mean(),2),'Mean probability':float(result[f'{name}_probability'].mean())} for name in scores])
                    meta={'timestamp':datetime.now(timezone.utc).isoformat(),'prn':int(prn),'epochs':len(processed),'windows':len(result),'threshold':threshold,'models':list(scores),'unanimous':int((flags.sum(axis=1)==len(scores)).sum()),'any_model':int((flags.sum(axis=1)>0).sum()),'ground_truth_available':False,'inference':inference}
                    tec_png=png_plot(processed['TOWC'].to_numpy(),{'Slant TEC':processed['sTEC_TECU'].to_numpy()},'Pseudorange-derived slant TEC','TECU')
                    prob_png=png_plot(result['end_TOWC'].to_numpy(),{name:result[f'{name}_probability'].to_numpy() for name in scores},'Anomaly scores by model','Anomaly score',threshold)
                    files={'processed_tec.csv':processed.to_csv(index=False).encode('utf-8'),'predictions.csv':result.to_csv(index=False).encode('utf-8'),'model_comparison.csv':comparison.to_csv(index=False).encode('utf-8'),'tec_plot.png':tec_png,'anomaly_plot.png':prob_png,'anomaly_intervals.csv':intervals.to_csv(index=False).encode('utf-8'),'research_report.txt':report_text(meta,comparison,intervals),'run_info.json':json.dumps(meta,indent=2).encode('utf-8')}
                    st.session_state['run']={'processed':processed,'result':result,'comparison':comparison,'meta':meta,'files':files,'intervals':intervals}
                    st.session_state['run_signature']=signature
                st.success('Analysis completed. Download your results below.')
        except (ValueError,KeyError,UnicodeError,pd.errors.ParserError,MemoryError) as exc:st.error(f'Input or processing error: {exc}')
        except Exception as exc:st.error(f'Analysis failed ({type(exc).__name__}): {exc}')
    else:
        st.info('Upload both L5 and S-band CSV files to select a PRN and run the models.')
        st.session_state.pop('run',None)
    if 'run' in st.session_state:
        run=st.session_state['run'];processed=run['processed'];result=run['result'];comparison=run['comparison'];meta=run['meta'];files=run['files'];intervals=run['intervals']
        st.divider();st.subheader('Automated anomaly inference report')
        inference=meta['inference']
        if inference['status']=='ANOMALY DETECTED':
            st.error('🚨 **FINAL INFERENCE: ANOMALY DETECTED**')
        elif inference['status'].startswith('POSSIBLE'):
            st.warning('⚠️ **FINAL INFERENCE: POSSIBLE ANOMALY — NO MODEL CONSENSUS**')
        else:
            st.success('✅ **FINAL INFERENCE: NO ANOMALY DETECTED**')
        st.markdown(inference['detail'])
        st.caption(f"PRN {meta['prn']} · Majority: {inference['majority_needed']}/{inference['models_loaded']} loaded models · Threshold: {meta['threshold']:.2f} · {meta['timestamp']}")
        st.info('This is an automated model inference on analyzed windows, not independent confirmation of a physical ionospheric event.')
        if not intervals.empty:
            st.markdown('**Detected anomaly intervals (time of week, seconds)**')
            st.dataframe(intervals,use_container_width=True,hide_index=True)
        st.subheader('Analysis overview')
        c1,c2,c3,c4=st.columns(4)
        c1.metric('Aligned epochs',f"{meta['epochs']:,}")
        c2.metric('Analyzed windows',f"{meta['windows']:,}")
        c3.metric('Any model flagged',f"{meta['any_model']:,}")
        c4.metric('Majority flagged',f"{inference['majority_windows']:,}")
        fig=go.Figure();sampled=sample(processed)
        fig.add_trace(go.Scattergl(x=sampled['TOWC'],y=sampled['sTEC_TECU'],mode='lines',name='sTEC',line=dict(color='#38bdf8',width=2)))
        fig.update_layout(title='Pseudorange-derived slant TEC',xaxis_title='TOWC (seconds)',yaxis_title='Slant TEC (TECU)')
        if not intervals.empty:
            for row in intervals.itertuples(index=False):
                fig.add_vrect(x0=row.start_TOWC,x1=row.end_TOWC,fillcolor='#fb7185',opacity=.18,line_width=0)
        st.plotly_chart(style_fig(fig),use_container_width=True)
        fig=go.Figure();sampled=sample(result)
        for name in meta['models']:
            fig.add_trace(go.Scattergl(x=sampled['end_TOWC'],y=sampled[f'{name}_probability'],name=name,mode='lines',line=dict(color=COLORS.get(name))))
        fig.add_hline(y=meta['threshold'],line_dash='dash',line_color='#fb7185',annotation_text='Threshold')
        fig.update_layout(title='Model anomaly probabilities',xaxis_title='Window end TOWC (seconds)',yaxis_title='Anomaly score',yaxis_range=[0,1])
        st.plotly_chart(style_fig(fig),use_container_width=True)
        st.subheader('Live model comparison')
        st.caption('Comparisons below are predictions on unlabeled CSV data—not accuracy, recall, precision or F1.')
        st.dataframe(comparison,use_container_width=True,hide_index=True)
        fig=go.Figure()
        fig.add_trace(go.Bar(x=comparison['Model'],y=comparison['Flagged %'],marker_color=[COLORS.get(n,'#38bdf8') for n in comparison['Model']],name='Flagged %'))
        fig.update_layout(title='Percentage of windows flagged by each model',yaxis_title='Flagged windows (%)')
        st.plotly_chart(style_fig(fig,320),use_container_width=True)
        with st.expander('Inspect individual prediction windows'):
            st.dataframe(result,use_container_width=True)
        st.subheader('Download to your device')
        st.caption('The browser handles saving. The app does not write output files to its source or outputs directory.')
        d1,d2,d3=st.columns(3)
        with d1:st.download_button('⬇ Predictions CSV',files['predictions.csv'],file_name='navic_predictions.csv',mime='text/csv',use_container_width=True)
        with d2:st.download_button('⬇ TEC graph PNG',files['tec_plot.png'],file_name='navic_tec_plot.png',mime='image/png',use_container_width=True)
        with d3:st.download_button('⬇ Anomaly graph PNG',files['anomaly_plot.png'],file_name='navic_anomaly_plot.png',mime='image/png',use_container_width=True)
        st.download_button('⬇ Download inference report (TXT)',data=files['research_report.txt'],file_name='navic_anomaly_inference_report.txt',mime='text/plain',use_container_width=True)
        st.download_button('📦 Download complete inference report + results (ZIP)',data=zip_bytes(files),file_name='navic_tec_research_results.zip',mime='application/zip',use_container_width=True,type='primary')

with method_tab:
    st.subheader('Methodology and interpretation')
    st.markdown('''**Purpose.** Detect unusual behavior in dual-frequency NavIC/IRNSS pseudorange measurements using three pretrained neural networks.

**Preprocessing.** For the selected PRN, the original inference pipeline aligns L5 and S-band records by TOWC, filters by lock time, screens large pseudorange jumps, interpolates, estimates a slant TEC proxy, and constructs standardized signal and first-difference features. Windows are 60 samples with a 15-sample stride.

**GatedDeltaNet.** A gated state-update architecture that models temporal signal patterns.

**Bi-GRU.** A bidirectional gated recurrent neural network that summarizes sequence information.

**TCN.** A temporal convolutional network using dilated convolutions to capture time-dependent structure.

**Inference report.** A window is majority-positive when more than half of the loaded models flag it. The report explicitly states ANOMALY DETECTED, POSSIBLE ANOMALY — NO MODEL CONSENSUS, or NO ANOMALY DETECTED. These are model-based conclusions, not independently verified ionospheric events.\n\n**What the anomaly score means.** Each model produces a window-level score between 0 and 1. Scores exceeding the selected threshold are flagged. Adjacent windows overlap, so flagged-window counts are not counts of independent physical events.

**Model comparison.** With only unlabeled satellite CSVs, we can compare score curves, anomaly rates and agreement between models. **Accuracy, precision, recall, F1 and confusion matrices require verified ground-truth labels** and are deliberately not shown as if measured.

**Scientific limitations.** Pseudorange-derived TEC may contain satellite and receiver biases; values are not guaranteed to be calibrated absolute TEC. A flagged anomaly does not prove a solar flare, geomagnetic storm or other cause. No event-type classification is performed.

**Privacy and storage.** Uploaded data is processed in the active Streamlit session; generated files are offered as browser downloads. A public hosted app still processes uploaded data on the cloud server, so do not upload restricted data.''')
