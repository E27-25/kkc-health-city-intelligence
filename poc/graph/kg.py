import re
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

NODE_COLOR = {
    'Disease':     '#FF6B6B',
    'Medication':  '#4ECDC4',
    'Lab':         '#45B7D1',
    'Metabolite':  '#96CEB4',
    'Comorbidity': '#F0A500',
    'District':    '#FFEAA7',
    'IssueType':   '#DDA0DD',
}


def _top_keys(series: pd.Series, n: int) -> list:
    return series.sort_values(ascending=False).head(n).index.tolist()


def build_kg(dm_df, ht_df, nmr_abund_df, complaints_df, top_n: int = 5) -> nx.Graph:
    G = nx.Graph()

    # Disease nodes
    for d in ['Diabetes T1', 'Diabetes T2', 'Hypertension']:
        G.add_node(d, type='Disease')

    # Lab test nodes → diseases
    for lab, disease in [('HbA1c', 'Diabetes T2'), ('FPG', 'Diabetes T2'),
                          ('SBP', 'Hypertension'), ('DBP', 'Hypertension'),
                          ('Creatinine', 'Hypertension'), ('C-Peptide', 'Diabetes T1')]:
        G.add_node(lab, type='Lab')
        G.add_edge(disease, lab, rel='monitors')

    # DM medications
    dm_drug_max: dict = {}
    for col in dm_df.columns:
        m = re.match(r'^med_(.+?)_(-?\d+)$', str(col))
        if m:
            drug = m.group(1)
            n_use = int((pd.to_numeric(dm_df[col], errors='coerce').fillna(0) > 0).sum())
            dm_drug_max[drug] = max(dm_drug_max.get(drug, 0), n_use)
    for drug in _top_keys(pd.Series(dm_drug_max), top_n):
        label = drug.replace('_', ' ').title()
        G.add_node(label, type='Medication')
        G.add_edge('Diabetes T2', label, rel='treated_by')

    # HT medications
    ht_drug_max: dict = {}
    for col in ht_df.columns:
        m = re.match(r'^med_(.+?)_(-?\d+)$', str(col))
        if m:
            drug = m.group(1).upper()
            n_use = int((pd.to_numeric(ht_df[col], errors='coerce').fillna(0) > 0).sum())
            ht_drug_max[drug] = max(ht_drug_max.get(drug, 0), n_use)
    for drug in _top_keys(pd.Series(ht_drug_max), top_n):
        G.add_node(drug, type='Medication')
        G.add_edge('Hypertension', drug, rel='treated_by')

    # Comorbidities
    co_max: dict = {}
    for col in dm_df.columns:
        m = re.match(r'^co_(.+?)_(-?\d+)$', str(col))
        if m:
            co = m.group(1).upper()
            n_co = int((pd.to_numeric(dm_df[col], errors='coerce').fillna(0) > 0).sum())
            co_max[co] = max(co_max.get(co, 0), n_co)
    for co in _top_keys(pd.Series(co_max), top_n):
        G.add_node(co, type='Comorbidity')
        G.add_edge('Diabetes T2', co, rel='comorbid')
        G.add_edge('Hypertension', co, rel='comorbid')

    # NMR metabolites
    met_cols = [c for c in nmr_abund_df.columns if c != 'timepoint']
    var = nmr_abund_df[met_cols].apply(pd.to_numeric, errors='coerce').var()
    for met in _top_keys(var, top_n):
        short = str(met)[:20]
        G.add_node(short, type='Metabolite')
        G.add_edge('Diabetes T2', short, rel='biomarker')

    # Districts from complaints
    for dist in complaints_df['เขต'].dropna().unique():
        G.add_node(str(dist), type='District')

    # Top issue types → districts
    top_types = complaints_df['ประเภทคำร้อง'].value_counts().head(top_n).index
    for itype in top_types:
        label = str(itype)[:18]
        G.add_node(label, type='IssueType')
        for dist in complaints_df[complaints_df['ประเภทคำร้อง'] == itype]['เขต'].dropna().unique():
            if str(dist) in G.nodes:
                G.add_edge(str(dist), label, rel='reports')

    return G


def visualize_kg(G: nx.Graph) -> go.Figure:
    pos = nx.spring_layout(G, seed=42, k=2.5)

    # Edges
    ex, ey = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        ex += [x0, x1, None]; ey += [y0, y1, None]

    traces = [go.Scatter(x=ex, y=ey, mode='lines',
                         line=dict(width=0.8, color='#cccccc'), hoverinfo='none')]

    # Nodes grouped by type
    for ntype, color in NODE_COLOR.items():
        nodes = [n for n, d in G.nodes(data=True) if d.get('type') == ntype]
        if not nodes:
            continue
        x = [pos[n][0] for n in nodes]
        y = [pos[n][1] for n in nodes]
        sizes = [12 + G.degree(n) * 4 for n in nodes]
        traces.append(go.Scatter(
            x=x, y=y, mode='markers+text',
            name=ntype,
            marker=dict(size=sizes, color=color, line=dict(width=1, color='white')),
            text=nodes, textposition='top center', textfont=dict(size=9),
            hovertemplate='<b>%{text}</b><br>' + ntype + '<extra></extra>',
        ))

    return go.Figure(
        data=traces,
        layout=go.Layout(
            showlegend=True, hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=600, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            legend=dict(orientation='h', yanchor='bottom', y=1.02),
        )
    )
