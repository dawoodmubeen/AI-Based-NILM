"""Run from repository root: streamlit run app/streamlit_app.py"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import plotly.express as px
import streamlit as st
from src.workflow.inference import load_bundle,predict_frame,energy_summaries

st.set_page_config(page_title='AI-Based NILM',layout='wide')
st.title('AI-Based NILM')
st.caption('Intelligent Household Energy Disaggregation')


@st.cache_resource
def installed_bundle(path,modified):
    return load_bundle(path)


def main():
    directory=Path(__file__).resolve().parents[1]/'models/deployment'
    if not (directory/'bundle.joblib').exists():
        st.info('Run notebooks 00–09 in Colab, then install bundle.joblib and manifest.json from deployment_bundle.zip in models/deployment/. No trained model is bundled with this source release.')
        st.stop()
    try:
        bundle=installed_bundle(str(directory),(directory/'bundle.joblib').stat().st_mtime_ns)
    except Exception as exc:
        st.error(f'Cannot load deployment artifact: {exc}');st.stop()
    metadata=bundle['metadata']
    st.caption('Input power unit: kW. Timestamps are local household clock times.')
    st.selectbox('Model sampling interval',[metadata['frequency']],disabled=True,
                 help='The trained model fixes the interval; choose another model bundle to change it.')
    uploaded=st.file_uploader('Upload aggregate household CSV (Date_Time, Usage_kW)',type=['csv'])
    if uploaded is not None:
        if uploaded.size>50*1024*1024:
            st.error('Upload exceeds 50 MB. Split it into continuous time ranges with warmup overlap.');st.stop()
        try:
            frame=pd.read_csv(uploaded)
            st.dataframe(frame.head(30),hide_index=True)
            if st.button('Estimate consumption',type='primary'):
                with st.spinner('Estimating supported channels…'):
                    result=predict_frame(frame,bundle)
                daily,summary=energy_summaries(result,metadata['frequency'])
                st.caption(f'{len(result):,} predicted bins; {result.attrs["warmup_or_missing_bins"]:,} warmup or missing bins omitted. Energy covers predicted intervals only.')
                aggregate=summary.loc['Usage_kW','kWh']
                residual=summary.loc['unassigned_kw','kWh']
                columns=st.columns(3)
                columns[0].metric('Aggregate energy',f'{aggregate:.2f} kWh')
                columns[1].metric('Estimated monitored energy',f'{aggregate-residual:.2f} kWh')
                columns[2].metric('Unassigned energy',f'{residual:.2f} kWh')
                display=result.reset_index()
                st.plotly_chart(px.line(display,x='Date_Time',y=['Usage_kW']+metadata['targets'],labels={'value':'kW'}),use_container_width=True)
                st.plotly_chart(px.area(display,x='Date_Time',y=metadata['targets']+['unassigned_kw'],labels={'value':'kW'}),use_container_width=True)
                st.plotly_chart(px.bar(daily.reset_index(),x='Date_Time',y=metadata['targets']+['unassigned_kw'],labels={'value':'kWh'}),use_container_width=True)
                contribution=summary.drop(index='Usage_kW').reset_index(names='target')
                if aggregate>0:
                    st.plotly_chart(px.pie(contribution,names='target',values='kWh'),use_container_width=True)
                st.dataframe(summary)
                for label,table,filename in [('Predictions',result,'predictions.csv'),('Daily summary',daily,'daily_summary.csv'),('Energy summary',summary,'energy_summary.csv')]:
                    st.download_button(label,table.to_csv().encode('utf-8'),filename,'text/csv')
        except Exception as exc:
            st.error(f'Input or prediction error: {exc}')
    with st.expander('Model information and limitations'):
        st.json(metadata)


main()
