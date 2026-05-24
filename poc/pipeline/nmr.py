import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NMR_RESULTS, NMR_SAMPLES

TIMEPOINT_ORDER = ['preop', '3 months after surgery', '6 months after surgery',
                   '9 months after surgery', '12 months after surgery']

_META_COLS = {
    'database_identifier', 'chemical_formula', 'smiles', 'inchi',
    'metabolite_identification', 'chemical_shift', 'multiplicity',
    'taxid', 'species', 'database', 'database_version', 'reliability',
    'uri', 'search_engine', 'search_engine_score',
    'smallmolecule_abundance_sub', 'smallmolecule_abundance_stdev_sub',
}


def load_nmr():
    """Returns (abundance_df: samples×metabolites+timepoint, meta_df: metabolite metadata)"""
    results = pd.read_csv(NMR_RESULTS, sep='\t', low_memory=False)
    samples = pd.read_csv(NMR_SAMPLES, sep='\t', low_memory=False)

    meta_df = results[[c for c in results.columns if c in _META_COLS]].copy()
    sample_cols = [c for c in results.columns if c not in _META_COLS]

    met_names = results['metabolite_identification'].fillna('Unknown').tolist()

    abund = results[sample_cols].apply(pd.to_numeric, errors='coerce')
    abund_T = abund.T.copy()
    abund_T.columns = met_names
    abund_T.index.name = 'sample_id'

    tp_map = samples.set_index('Sample Name')['Factor Value[time point]'].to_dict()
    abund_T['timepoint'] = abund_T.index.map(tp_map)

    return abund_T, meta_df


def get_metabolite_by_timepoint(abund_df: pd.DataFrame) -> pd.DataFrame:
    met_cols = [c for c in abund_df.columns if c != 'timepoint']
    tp = abund_df.groupby('timepoint')[met_cols].mean().apply(pd.to_numeric, errors='coerce')
    # Reorder rows by timepoint order
    tp = tp.reindex([t for t in TIMEPOINT_ORDER if t in tp.index])
    return tp


def get_top_biomarkers(abund_df: pd.DataFrame, n: int = 10) -> pd.Series:
    met_cols = [c for c in abund_df.columns if c != 'timepoint']
    var = abund_df[met_cols].apply(pd.to_numeric, errors='coerce').var()
    return var.sort_values(ascending=False).head(n)


def compute_pca(abund_df: pd.DataFrame):
    """Returns (pca_df: PC1/PC2/timepoint, explained_variance_ratio)"""
    met_cols = [c for c in abund_df.columns if c != 'timepoint']
    X = abund_df[met_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
    X_s = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    comps = pca.fit_transform(X_s)
    df = pd.DataFrame(comps, columns=['PC1', 'PC2'])
    df['timepoint'] = abund_df['timepoint'].values
    return df, pca.explained_variance_ratio_


def build_context_summary(abund_df: pd.DataFrame, meta_df: pd.DataFrame) -> str:
    met_cols = [c for c in abund_df.columns if c != 'timepoint']
    top = get_top_biomarkers(abund_df, 5)
    tp_counts = abund_df['timepoint'].value_counts().to_dict()
    return (f"NMR: {len(met_cols)} metabolites, {len(abund_df)} samples\n"
            f"Timepoints: {tp_counts}\n"
            f"Top variable metabolites: {list(top.index)}")
