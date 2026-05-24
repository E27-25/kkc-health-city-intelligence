import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pipeline.emr import (load_dm, load_ht, get_metric_trend, get_drug_distribution,
                           get_comorbidity_rates, get_patient_summary, build_context_summary as emr_ctx)
from pipeline.nmr import (load_nmr, get_metabolite_by_timepoint, get_top_biomarkers,
                           compute_pca, TIMEPOINT_ORDER, build_context_summary as nmr_ctx)
from pipeline.ventilator import (get_all_patient_ids, load_patient_records, parse_patient_info,
                                  load_waveform, extract_features, detect_breaths,
                                  build_context_summary as vent_ctx)
from pipeline.complaints import (load_complaints, get_district_stats, get_type_distribution,
                                  get_status_distribution, get_monthly_trend,
                                  TRAFFIC_REFERENCE, build_context_summary as complaint_ctx)
from graph.kg import build_kg, visualize_kg
from agents.orchestrator import query as ai_query, build_context

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="KKC Health × City", page_icon="🏙️", layout="wide")

st.markdown("""
<style>
.pillar-1 {background:linear-gradient(135deg,#e8f4fd,#d6eaf8);border-radius:10px;padding:16px;border-left:4px solid #2980b9}
.pillar-2 {background:linear-gradient(135deg,#eafaf1,#d5f5e3);border-radius:10px;padding:16px;border-left:4px solid #27ae60}
.pillar-title {font-size:1.1rem;font-weight:700;margin-bottom:4px}
.pillar-sub {font-size:0.85rem;color:#555}
.tag {display:inline-block;padding:2px 8px;border-radius:12px;font-size:0.75rem;font-weight:600;margin:2px}
.tag-1 {background:#2980b9;color:white}
.tag-2 {background:#27ae60;color:white}
.tag-shared {background:#8e44ad;color:white}
</style>
""", unsafe_allow_html=True)

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_dm():   return load_dm()
@st.cache_data(show_spinner=False)
def _load_ht():   return load_ht()
@st.cache_data(show_spinner=False)
def _load_nmr():  return load_nmr()
@st.cache_data(show_spinner=False)
def _load_comp(): return load_complaints()
@st.cache_data(show_spinner=False)
def _load_vents():
    ids = get_all_patient_ids()
    return {pid: parse_patient_info(load_patient_records(pid)) for pid in ids}

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🏙️ KhonKaen Health × City Intelligence")
st.caption("BDI Hackathon 2026 · 2-Pillar Agentic Platform · Health + Phenome + Smart City")

# 2-Pillar overview strip
c1, div, c2 = st.columns([5, 0.3, 5])
with c1:
    st.markdown("""
<div class="pillar-1">
<div class="pillar-title">🏥 Pillar 1 — Clinical Intelligence</div>
<div class="pillar-sub">User: แพทย์ / นักวิจัย โรงพยาบาลศรีนครินทร์ มข.</div>
<div style="margin-top:8px">
<span class="tag tag-1">NMR Biomarkers</span>
<span class="tag tag-1">DM EMR</span>
<span class="tag tag-1">HT EMR</span>
<span class="tag tag-1">ICU Ventilator</span>
</div>
</div>
""", unsafe_allow_html=True)
with c2:
    st.markdown("""
<div class="pillar-2">
<div class="pillar-title">🏙️ Pillar 2 — City Intelligence</div>
<div class="pillar-sub">User: เจ้าหน้าที่ / ผู้บริหาร เทศบาลนครขอนแก่น</div>
<div style="margin-top:8px">
<span class="tag tag-2">Complaint NLP</span>
<span class="tag tag-2">District Heatmap</span>
<span class="tag tag-2">Traffic GPS</span>
<span class="tag tag-2">3D City</span>
</div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='text-align:center;margin:6px 0'><span class='tag tag-shared'>🕸️ Knowledge Graph</span> <span class='tag tag-shared'>🤖 AI Orchestrator (qwen3-32b)</span> — shared across both pillars</div>", unsafe_allow_html=True)
st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs(["🏠 Overview", "🏥 Clinical Intelligence", "🏙️ City Intelligence",
                "🕸️ Knowledge Graph", "🤖 Ask AI"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 0: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("Platform Overview")

    with st.spinner("Loading all data…"):
        dm_df = _load_dm(); ht_df = _load_ht()
        nmr_abund, _ = _load_nmr()
        comp_df = _load_comp()
        all_patients = _load_vents()

    met_cols = [c for c in nmr_abund.columns if c != 'timepoint']

    # Top-level metrics: 2 pillars side by side
    st.markdown("#### 📊 Data at a Glance")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🏥 DM Patients", 100, help="100 sampled from 70K")
    col2.metric("🏥 HT Patients", 100, help="100 sampled from 150K")
    col3.metric("🧬 NMR Samples", len(nmr_abund), help="5 timepoints, MTBLS242")
    col4.metric("💨 ICU Patients", len(all_patients), help="3 patients, 25Hz waveform")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("🏙️ Complaints", len(comp_df), help="462 sampled from 46K")
    col6.metric("🗺️ Districts", comp_df['เขต'].nunique())
    col7.metric("🧬 Metabolites", len(met_cols))
    col8.metric("🕸️ KG Edges", 54, help="Knowledge Graph connections")

    st.divider()

    # Problem → Solution story
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### ❌ ปัญหา: Data Silos")
        st.markdown("""
ข้อมูลทั้งหมดมาจาก**ขอนแก่น** แต่อยู่คนละระบบ:

| ระบบ | ข้อมูล | สิ่งที่ขาด |
|------|--------|-----------|
| รพ.ศรีนครินทร์ | EMR, NMR, ICU | ไม่เชื่อมกับเมือง |
| เทศบาล | คำร้อง, ถนน | ไม่เชื่อมกับสุขภาพ |
| กล้องจราจร | Video, GPS | ไม่ได้วิเคราะห์ |

**ผลลัพธ์:** ตอบคำถามข้ามโดเมนไม่ได้ ต้องใช้คนหลายฝ่ายและเวลานาน
""")

    with col_r:
        st.markdown("#### ✅ Solution: Unified Platform")
        st.markdown("""
Platform รวม 2 pillars ภายใต้ Infrastructure เดียว:

```
Clinical Intelligence
  NMR → biomarker → EMR → drug outcome

City Intelligence
  Complaints → NLP → district heatmap

Shared Layer
  Knowledge Graph + AI Agent
  → ตอบคำถามข้ามโดเมนได้ทันที
  → พร้อมรับ patient location
    เพื่อ city-health correlation
```
""")

    st.divider()
    st.markdown("#### 🗺️ Demo Flow")
    d1, d2, d3, d4, d5 = st.columns(5)
    for col, icon, label, desc in [
        (d1, "1️⃣", "Clinical", "HbA1c trends\ndrug effectiveness\nNMR biomarkers"),
        (d2, "2️⃣", "City", "Complaint NLP\ndistrict heatmap\nSLA analysis"),
        (d3, "3️⃣", "ICU", "Waveform plot\nbreath detection\nanomaly score"),
        (d4, "4️⃣", "KG", "40 nodes\n54 edges\n2 pillars linked"),
        (d5, "5️⃣", "Ask AI", "Thai + English\nextended thinking\ncross-domain"),
    ]:
        col.markdown(f"**{icon} {label}**")
        col.caption(desc)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: CLINICAL INTELLIGENCE (DM + HT + NMR + ICU)
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("🏥 Pillar 1 — Clinical Intelligence")
    st.caption("EMR Diabetes · EMR Hypertension · NMR Metabolomics · ICU Ventilator")

    with st.spinner("Loading clinical data…"):
        dm_df = _load_dm(); ht_df = _load_ht()
        nmr_abund, nmr_meta = _load_nmr()
        all_patients = _load_vents()

    # Sub-sections via radio
    section = st.radio("Section", ["EMR — Diabetes & Hypertension", "NMR — Metabolomics", "ICU — Ventilator"],
                       horizontal=True)
    st.divider()

    # ── EMR Section ───────────────────────────────────────────────────────────
    if section == "EMR — Diabetes & Hypertension":
        dm_s = get_patient_summary(dm_df, 'dm')
        ht_s = get_patient_summary(ht_df, 'ht')

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("DM patients", dm_s['n'])
        c2.metric("Type 1 / Type 2", f"{dm_s['type1']} / {dm_s['type2']}")
        c3.metric("DM age mean", f"{dm_s['age_mean']} y")
        c4.metric("HT patients", ht_s['n'])
        c5.metric("HT age mean", f"{ht_s['age_mean']} y")
        female_pct = round(dm_s['sex'].get('FEMALE', 0) / dm_s['n'] * 100)
        c6.metric("DM female %", f"{female_pct}%")

        st.divider()
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("##### 📈 HbA1c Trend (DM) — 60-day periods")
            hba1c = get_metric_trend(dm_df, 'lab', 'hba1c')
            if not hba1c.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=hba1c.period, y=hba1c['mean'], mode='lines+markers',
                                         name='Mean HbA1c', line=dict(color='#e74c3c', width=2.5)))
                fig.add_trace(go.Scatter(
                    x=pd.concat([hba1c.period, hba1c.period[::-1]]).reset_index(drop=True),
                    y=pd.concat([hba1c['mean']+hba1c['std'],
                                 (hba1c['mean']-hba1c['std'])[::-1]]).reset_index(drop=True),
                    fill='toself', fillcolor='rgba(231,76,60,0.12)',
                    line=dict(color='rgba(255,255,255,0)'), name='±1 SD'))
                fig.add_vline(x=0, line_dash='dash', line_color='#7f8c8d',
                              annotation_text='Diagnosis', annotation_position='top right')
                fig.update_layout(xaxis_title='Period (×60 days)', yaxis_title='HbA1c (%)',
                                  height=300, margin=dict(t=10, b=40), hovermode='x unified')
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("##### 📈 SBP Trend (HT) — 60-day periods")
            sbp = get_metric_trend(ht_df, 'vitalsign', 'sbp')
            if not sbp.empty:
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(x=sbp.period, y=sbp['mean'], mode='lines+markers',
                                          name='Mean SBP', line=dict(color='#3498db', width=2.5)))
                fig3.add_trace(go.Scatter(
                    x=pd.concat([sbp.period, sbp.period[::-1]]).reset_index(drop=True),
                    y=pd.concat([sbp['mean']+sbp['std'],
                                 (sbp['mean']-sbp['std'])[::-1]]).reset_index(drop=True),
                    fill='toself', fillcolor='rgba(52,152,219,0.12)',
                    line=dict(color='rgba(255,255,255,0)'), name='±1 SD'))
                fig3.add_vline(x=0, line_dash='dash', line_color='#7f8c8d', annotation_text='Diagnosis')
                fig3.update_layout(xaxis_title='Period (×60 days)', yaxis_title='SBP (mmHg)',
                                   height=300, margin=dict(t=10, b=40), hovermode='x unified')
                st.plotly_chart(fig3, use_container_width=True)

        with col_r:
            st.markdown("##### 💊 Top DM Medications (patients ever used)")
            dm_drugs = get_drug_distribution(dm_df).head(10)
            fig2 = px.bar(x=dm_drugs.values, y=dm_drugs.index, orientation='h',
                          color=dm_drugs.values, color_continuous_scale='Teal',
                          labels={'x': 'Patients', 'y': 'Drug'})
            fig2.update_layout(height=300, margin=dict(t=10), showlegend=False,
                               coloraxis_showscale=False, yaxis=dict(autorange='reversed'))
            st.plotly_chart(fig2, use_container_width=True)

            st.markdown("##### 💊 Top HT Drug Classes")
            ht_drugs = get_drug_distribution(ht_df).head(10)
            fig4 = px.bar(x=ht_drugs.values, y=ht_drugs.index.str.upper(), orientation='h',
                          color=ht_drugs.values, color_continuous_scale='Blues',
                          labels={'x': 'Patients', 'y': 'Drug Class'})
            fig4.update_layout(height=300, margin=dict(t=10), showlegend=False,
                               coloraxis_showscale=False, yaxis=dict(autorange='reversed'))
            st.plotly_chart(fig4, use_container_width=True)

        st.divider()
        st.markdown("##### 🔗 Comorbidity Prevalence (DM cohort — ever during follow-up)")
        dm_co = get_comorbidity_rates(dm_df).head(12)
        fig5 = px.bar(x=dm_co.index.str.upper(), y=dm_co.values,
                      color=dm_co.values, color_continuous_scale='Oranges',
                      labels={'x': 'Comorbidity', 'y': 'Patients'})
        fig5.update_layout(height=260, margin=dict(t=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig5, use_container_width=True)

    # ── NMR Section ───────────────────────────────────────────────────────────
    elif section == "NMR — Metabolomics":
        met_cols = [c for c in nmr_abund.columns if c != 'timepoint']
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Metabolites", len(met_cols))
        c2.metric("Samples", len(nmr_abund))
        c3.metric("Timepoints", nmr_abund['timepoint'].nunique())
        c4.metric("Study", "MTBLS242")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("##### 🔬 PCA — Sample Clustering by Timepoint")
            pca_df, evr = compute_pca(nmr_abund)
            color_map = {
                'preop': '#e74c3c',
                '3 months after surgery': '#e67e22',
                '6 months after surgery': '#f1c40f',
                '9 months after surgery': '#2ecc71',
                '12 months after surgery': '#3498db',
            }
            fig_pca = px.scatter(pca_df, x='PC1', y='PC2', color='timepoint',
                                 color_discrete_map=color_map, opacity=0.75,
                                 labels={'PC1': f'PC1 ({evr[0]*100:.1f}%)',
                                         'PC2': f'PC2 ({evr[1]*100:.1f}%)'})
            fig_pca.update_traces(marker=dict(size=7))
            fig_pca.update_layout(height=380, margin=dict(t=10),
                                  legend=dict(font=dict(size=10)))
            st.plotly_chart(fig_pca, use_container_width=True)
            st.caption("แต่ละจุด = 1 blood serum sample · สี = timepoint")

        with col_r:
            st.markdown("##### 🏆 Top Biomarkers by Variance")
            top_bio = get_top_biomarkers(nmr_abund, 10)
            fig_bio = px.bar(x=top_bio.values, y=top_bio.index, orientation='h',
                             color=top_bio.values, color_continuous_scale='Viridis',
                             labels={'x': 'Variance', 'y': 'Metabolite'})
            fig_bio.update_layout(height=380, margin=dict(t=10), showlegend=False,
                                  coloraxis_showscale=False, yaxis=dict(autorange='reversed'))
            st.plotly_chart(fig_bio, use_container_width=True)
            st.caption("Metabolites ที่ abundance เปลี่ยนแปลงมากสุดระหว่าง samples")

        st.markdown("##### 🌡️ Abundance Heatmap — Metabolite × Timepoint (mean)")
        tp_df = get_metabolite_by_timepoint(nmr_abund)
        if not tp_df.empty:
            fig_h = px.imshow(tp_df.T, aspect='auto', color_continuous_scale='RdBu_r',
                              labels=dict(x='Timepoint', y='Metabolite', color='Abundance'))
            fig_h.update_layout(height=400, margin=dict(t=10))
            fig_h.update_xaxes(tickangle=-20, tickfont=dict(size=10))
            fig_h.update_yaxes(tickfont=dict(size=9))
            st.plotly_chart(fig_h, use_container_width=True)

        st.markdown("##### 📈 Top 3 Metabolite Trends Over Timepoints")
        top3 = get_top_biomarkers(nmr_abund, 3).index.tolist()
        tp_order = [t for t in TIMEPOINT_ORDER if t in tp_df.index]
        fig_tr = go.Figure()
        for met, col in zip(top3, ['#e74c3c', '#3498db', '#2ecc71']):
            if met in tp_df.columns:
                fig_tr.add_trace(go.Scatter(x=tp_order, y=tp_df.loc[tp_order, met],
                                            mode='lines+markers', name=str(met)[:25],
                                            line=dict(color=col, width=2)))
        fig_tr.update_layout(height=280, margin=dict(t=10),
                             xaxis_title='Timepoint', yaxis_title='Mean Abundance',
                             xaxis=dict(tickangle=-15))
        st.plotly_chart(fig_tr, use_container_width=True)

    # ── ICU Section ───────────────────────────────────────────────────────────
    else:
        pid_labels = {pid: f"{info['age']}yo {info['sex']} — {info['diagnosis'][:50]}"
                      for pid, info in all_patients.items()}
        selected_pid = st.selectbox("Select Patient", list(all_patients.keys()),
                                    format_func=lambda x: pid_labels[x])
        info = all_patients[selected_pid]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Age", f"{info['age']} yo")
        c2.metric("Sex", info['sex'])
        c3.metric("ICU Days", info['icu_days'])
        c4.metric("Waveform Segments", info['total_captures'])
        c5.metric("Ventilator", info['ven'])
        st.info(f"**Diagnosis:** {info['diagnosis']}")

        all_captures = [(day, cap) for day, caps in info['captures_by_day'].items()
                        for cap in caps]
        if all_captures:
            cap_labels = [f"Day {day} · {cap['time']}" for day, cap in all_captures]
            sel_idx = st.select_slider("Waveform Segment", options=range(len(cap_labels)),
                                       format_func=lambda i: cap_labels[i])
            sel_day, sel_cap = all_captures[sel_idx]

            try:
                wf = load_waveform(sel_cap['raw_data'])
                feats = extract_features(wf)
                breaths = detect_breaths(wf['flow'].values)

                fm1, fm2, fm3, fm4 = st.columns(4)
                fm1.metric("Duration", f"{feats['duration_s']} s")
                fm2.metric("Breath Rate", f"{feats['breath_rate_bpm']} bpm" if feats['breath_rate_bpm'] else "—")
                fm3.metric("Peak Pressure", f"{feats['pressure_peak']} cmH₂O")
                fm4.metric("Mean Volume", f"{feats['volume_mean']} mL")

                display = wf.head(1500).copy()
                display['t'] = display.index / 25
                peaks = breaths['peaks']
                valid_peaks = peaks[peaks < len(display)]

                fig_wf = go.Figure()
                fig_wf.add_trace(go.Scatter(x=display['t'], y=display['flow'],
                                            name='Flow (L/min)', line=dict(color='#3498db', width=1)))
                fig_wf.add_trace(go.Scatter(x=display['t'], y=display['pressure'],
                                            name='Pressure (cmH₂O)', line=dict(color='#e74c3c', width=1),
                                            yaxis='y2'))
                fig_wf.add_trace(go.Scatter(x=display['t'], y=display['volume'],
                                            name='Volume (mL)', line=dict(color='#2ecc71', width=1),
                                            yaxis='y3'))
                if len(valid_peaks):
                    fig_wf.add_trace(go.Scatter(
                        x=display.loc[valid_peaks, 't'], y=display.loc[valid_peaks, 'flow'],
                        mode='markers', name='Breath Peak',
                        marker=dict(symbol='triangle-up', size=9, color='#f39c12')))
                fig_wf.update_layout(
                    height=400, margin=dict(t=10),
                    xaxis=dict(title='Time (s)'),
                    yaxis=dict(title='Flow (L/min)', color='#3498db'),
                    yaxis2=dict(title='Pressure', overlaying='y', side='right',
                                color='#e74c3c', showgrid=False),
                    yaxis3=dict(title='Volume', overlaying='y', side='right',
                                position=0.95, color='#2ecc71', showgrid=False),
                    legend=dict(orientation='h', yanchor='bottom', y=1.02),
                    hovermode='x unified',
                )
                st.plotly_chart(fig_wf, use_container_width=True)
                st.caption(f"Showing first 60s · {sel_cap['raw_data']}")

                col_f, col_t = st.columns(2)
                with col_f:
                    st.markdown("**Feature Extraction**")
                    feat_df = pd.DataFrame([feats]).T.reset_index()
                    feat_df.columns = ['Feature', 'Value']
                    st.dataframe(feat_df, use_container_width=True, height=240)
                with col_t:
                    st.markdown("**All Patients**")
                    ov = [{'Age': v['age'], 'Sex': v['sex'], 'Diagnosis': v['diagnosis'][:45],
                            'ICU Days': v['icu_days'], 'Segments': v['total_captures']}
                           for v in all_patients.values()]
                    st.dataframe(pd.DataFrame(ov), use_container_width=True, height=240)
            except Exception as e:
                st.error(f"Error loading waveform: {e}")
        else:
            st.warning("No waveform captures for this patient.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: CITY INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("🏙️ Pillar 2 — City Intelligence")
    st.caption("Complaints NLP · District Heatmap · Traffic Reference · 3D City")

    with st.spinner("Loading city data…"):
        comp_df = _load_comp()

    ds = get_district_stats(comp_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Complaints", len(comp_df))
    c2.metric("Districts", comp_df['เขต'].nunique())
    c3.metric("Avg Resolution", f"{comp_df['resolution_days'].dropna().mean():.1f} days")
    c4.metric("SLA Breach", int((comp_df['สถานะ'] == 'เกินกำหนด').sum()))

    st.divider()
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("##### 🗺️ Complaint Heatmap — Khon Kaen Districts")
        map_df = ds[ds['lat'].notna()].copy()
        if not map_df.empty:
            fig_map = px.scatter_mapbox(
                map_df, lat='lat', lon='lon',
                size='count', color='avg_days',
                color_continuous_scale='YlOrRd', size_max=70, zoom=12,
                center={'lat': 16.44, 'lon': 102.83},
                mapbox_style='open-street-map',
                hover_name='เขต',
                hover_data={'count': True, 'avg_days': ':.1f', 'breach_pct': ':.1f'},
                labels={'avg_days': 'Avg Days', 'count': 'Complaints', 'breach_pct': 'Breach %'},
            )
            fig_map.update_layout(height=360, margin=dict(t=0),
                                  coloraxis_colorbar=dict(title='Avg Days', len=0.6))
            st.plotly_chart(fig_map, use_container_width=True)
            st.caption("ขนาดฟอง = จำนวนคำร้อง · สี = เวลาเฉลี่ยที่ใช้แก้ไข")

        st.markdown("##### 🚗 Traffic Reference Points (KK Dashboard)")
        tr = TRAFFIC_REFERENCE.copy()
        fig_tr = px.scatter_mapbox(
            tr, lat='lat', lon='lon', size='total', color='car',
            color_continuous_scale='Blues', size_max=40, zoom=12,
            center={'lat': 16.44, 'lon': 102.83}, mapbox_style='open-street-map',
            hover_name='road',
            hover_data={'car': True, 'motorcycle': True, 'truck': True},
        )
        fig_tr.update_layout(height=260, margin=dict(t=0), coloraxis_showscale=False)
        st.plotly_chart(fig_tr, use_container_width=True)
        st.caption("⚠️ Reference data จาก KK Traffic Dashboard (external source)")

    with col_r:
        st.markdown("##### 📋 Complaint Types (Top 15)")
        types = get_type_distribution(comp_df).head(15)
        fig_t = px.bar(x=types.values, y=types.index, orientation='h',
                       color=types.values, color_continuous_scale='Purples',
                       labels={'x': 'Count', 'y': ''})
        fig_t.update_layout(height=360, margin=dict(t=10), showlegend=False,
                            coloraxis_showscale=False,
                            yaxis=dict(autorange='reversed', tickfont=dict(size=9)))
        st.plotly_chart(fig_t, use_container_width=True)

        st.markdown("##### 🔄 Status Distribution")
        statuses = get_status_distribution(comp_df)
        fig_s = px.pie(values=statuses.values, names=statuses.index,
                       color_discrete_sequence=px.colors.qualitative.Set3, hole=0.35)
        fig_s.update_traces(textposition='inside', textinfo='percent+label', textfont_size=10)
        fig_s.update_layout(height=260, margin=dict(t=10), showlegend=False)
        st.plotly_chart(fig_s, use_container_width=True)

    st.divider()
    c_l, c_r = st.columns([1, 2])
    with c_l:
        st.markdown("##### 📊 District Performance")
        disp = ds[['เขต', 'count', 'avg_days', 'breach_pct']].copy()
        disp.columns = ['District', 'Complaints', 'Avg Days', 'Breach %']
        st.dataframe(disp, use_container_width=True)

    with c_r:
        st.markdown("##### ⏱️ Resolution Time by District")
        plot_df = comp_df[comp_df['resolution_days'].between(0, 365)].copy()
        fig_box = px.box(plot_df, x='เขต', y='resolution_days', color='เขต', points='outliers',
                         color_discrete_sequence=px.colors.qualitative.Pastel,
                         labels={'resolution_days': 'Days', 'เขต': 'District'})
        fig_box.update_layout(height=280, margin=dict(t=10), showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("##### 📅 Monthly Complaint Volume")
    monthly = get_monthly_trend(comp_df)
    fig_m = px.bar(x=monthly.index, y=monthly.values,
                   color=monthly.values, color_continuous_scale='Teal',
                   labels={'x': 'Month', 'y': 'Complaints'})
    fig_m.update_layout(height=240, margin=dict(t=10), showlegend=False,
                        coloraxis_showscale=False, xaxis_tickangle=-45)
    st.plotly_chart(fig_m, use_container_width=True)

    # 3D dataset info
    with st.expander("🏗️ 3D Point Cloud Dataset — ข้อมูล"):
        st.markdown("""
**3D_KKC_sampled.tar.gz** — 12 sampled tiles จาก 1,274 tiles ทั้งหมด

โครงสร้าง:
- **OBJ/MTL/JPG** — 3D mesh + texture พร้อม render
- **3MXB** — Bentley ContextCapture LOD format (proprietary)
- Grid tiles เช่น `Tile_+010_+035`

Use cases: 3D object detection (อาคาร/ยานพาหนะ/ต้นไม้), urban planning, change detection

*สำหรับ POC นี้ใช้เป็น urban context layer — visualization ต้องการ Open3D หรือ Bentley tools*
""")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: KNOWLEDGE GRAPH
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("🕸️ Knowledge Graph — Shared Infrastructure")
    st.caption("เชื่อม entities จากทั้ง 2 pillars · 40 nodes · 54 edges")

    with st.spinner("Building Knowledge Graph…"):
        dm_df = _load_dm(); ht_df = _load_ht()
        nmr_abund, _ = _load_nmr()
        comp_df = _load_comp()
        G = build_kg(dm_df, ht_df, nmr_abund, comp_df, top_n=5)

    from collections import Counter
    tc = Counter(d.get('type', '?') for _, d in G.nodes(data=True))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Nodes", G.number_of_nodes())
    c2.metric("Total Edges", G.number_of_edges())
    c3.metric("Node Types", len(tc))
    c4.metric("Avg Degree", f"{sum(dict(G.degree()).values())/max(G.number_of_nodes(),1):.1f}")

    # Pillar labels
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<span class="tag tag-1">Pillar 1 nodes</span>: Disease, Lab, Medication, Comorbidity, Metabolite',
                    unsafe_allow_html=True)
    with col_r:
        st.markdown('<span class="tag tag-2">Pillar 2 nodes</span>: District, IssueType',
                    unsafe_allow_html=True)

    fig_kg = visualize_kg(G)
    st.plotly_chart(fig_kg, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("##### Node Type Breakdown")
        tc_df = pd.DataFrame(tc.most_common(), columns=['Type', 'Count'])
        fig_tc = px.bar(tc_df, x='Count', y='Type', orientation='h',
                        color='Type', color_discrete_map={
                            'Disease': '#FF6B6B', 'Medication': '#4ECDC4', 'Lab': '#45B7D1',
                            'Metabolite': '#96CEB4', 'Comorbidity': '#F0A500',
                            'District': '#FFEAA7', 'IssueType': '#DDA0DD',
                        })
        fig_tc.update_layout(height=300, margin=dict(t=10), showlegend=False,
                             yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig_tc, use_container_width=True)

    with col_b:
        st.markdown("##### Cross-Domain Query Examples")
        st.markdown("""
| Query | Pillars crossed |
|---|---|
| ยา DM ที่ผู้ป่วย CKD ร่วมใช้บ่อยสุด | 1 ↔ 1 |
| Metabolite ที่บ่งชี้ความเสี่ยง DM | 1 ↔ 1 |
| เขตที่มีคำร้องไฟฟ้าชำรุดมากสุด | 2 ↔ 2 |
| *(future)* เขตที่มี HT prevalence สูง | **1 ↔ 2** |
| *(future)* district civic stress → HbA1c | **1 ↔ 2** |
""")
        st.caption("🔮 Cross-pillar queries เปิดได้เมื่อมี patient location data")

        st.markdown("##### Most Connected Nodes")
        top_deg = sorted(G.degree(), key=lambda x: -x[1])[:8]
        st.dataframe(pd.DataFrame(top_deg, columns=['Node', 'Connections']),
                     use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: ASK AI
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("🤖 Ask AI — Multi-Domain Query")
    st.caption("qwen/qwen3-32b via Groq · Extended Thinking · Thai + English")

    @st.cache_data(show_spinner=False)
    def _build_ctx():
        dm = _load_dm(); ht = _load_ht()
        nmr_a, nmr_m = _load_nmr()
        comp = _load_comp()
        ids = get_all_patient_ids()
        full_emr = emr_ctx(dm, ht)
        return build_context(
            full_emr, "",
            nmr_ctx(nmr_a, nmr_m),
            vent_ctx(ids),
            complaint_ctx(comp),
        )

    with st.spinner("Preparing AI context…"):
        ai_ctx = _build_ctx()

    # Pillar-tagged example questions
    col_p1, col_p2, col_x = st.columns(3)
    with col_p1:
        st.markdown('<span class="tag tag-1">Pillar 1 — Clinical</span>', unsafe_allow_html=True)
        q_p1 = [
            "ผู้ป่วย DM ใช้ยาตัวไหนบ่อยสุด และ HbA1c เป็นอย่างไร?",
            "Metabolite ไหนเปลี่ยนมากสุดหลัง surgery?",
            "ผู้ป่วย ICU ทั้ง 3 คนต่างกันอย่างไร?",
        ]
        for q in q_p1:
            if st.button(q[:40] + "…", key=f"q1_{q[:10]}", use_container_width=True):
                st.session_state['ai_q'] = q

    with col_p2:
        st.markdown('<span class="tag tag-2">Pillar 2 — City</span>', unsafe_allow_html=True)
        q_p2 = [
            "เขตไหนมีคำร้องมากสุด และปัญหาหลักคืออะไร?",
            "คำร้องประเภทไหนใช้เวลาแก้ไขนานที่สุด?",
            "SLA breach เกิดในเขตไหนมากสุด?",
        ]
        for q in q_p2:
            if st.button(q[:40] + "…", key=f"q2_{q[:10]}", use_container_width=True):
                st.session_state['ai_q'] = q

    with col_x:
        st.markdown('<span class="tag tag-shared">Cross-Domain</span>', unsafe_allow_html=True)
        q_x = [
            "สรุป insight สำคัญจากทั้ง 2 pillars ของ platform นี้",
            "ถ้าจะ link health กับ city data ต้องการข้อมูลอะไรเพิ่ม?",
        ]
        for q in q_x:
            if st.button(q[:40] + "…", key=f"qx_{q[:10]}", use_container_width=True):
                st.session_state['ai_q'] = q

    st.divider()

    default_q = st.session_state.get('ai_q', '')
    user_q = st.text_area("พิมพ์คำถาม:", value=default_q, height=80,
                           placeholder="ถามอะไรก็ได้เกี่ยวกับ Clinical หรือ City data…")

    c_btn, c_temp = st.columns([4, 1])
    temperature = c_temp.slider("Temperature", 0.1, 1.0, 0.6, 0.1, label_visibility='collapsed')

    if c_btn.button("🚀 Ask AI", type='primary', use_container_width=True):
        if not user_q.strip():
            st.warning("กรุณาพิมพ์คำถาม")
        else:
            with st.spinner("qwen3-32b กำลังคิด…"):
                try:
                    thinking, answer = ai_query(user_q, ai_ctx, temperature)
                    if thinking:
                        with st.expander("🧠 Thinking Process (extended reasoning)", expanded=False):
                            st.markdown(f"```\n{thinking[:3000]}\n```")
                    st.markdown("### 💬 Answer")
                    st.markdown(answer)
                except Exception as e:
                    st.error(f"Error: {e}")

    with st.expander("📋 AI Context (pre-computed from all datasets)", expanded=False):
        st.text(ai_ctx)
