import re
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DM_FILE, HT_FILE


def load_dm() -> pd.DataFrame:
    return pd.read_excel(DM_FILE, sheet_name="data")


def load_ht() -> pd.DataFrame:
    return pd.read_excel(HT_FILE, sheet_name="data")


def _parse_col(col: str):
    """'lab_hba1c_-5' → ('lab', 'hba1c', -5) or None"""
    m = re.match(r'^(lab|vitalsign|med|co)_(.+?)_(-?\d+)$', str(col))
    return (m.group(1), m.group(2), int(m.group(3))) if m else None


def get_metric_trend(df: pd.DataFrame, category: str, metric: str) -> pd.DataFrame:
    """Aggregate mean ± std across patients per period for one metric."""
    rows = []
    for col in df.columns:
        p = _parse_col(col)
        if p and p[0] == category and p[1] == metric:
            vals = pd.to_numeric(df[col], errors='coerce').dropna()
            if len(vals) > 0:
                rows.append(dict(period=p[2], mean=vals.mean(), std=vals.std(),
                                 n=len(vals), q25=vals.quantile(0.25), q75=vals.quantile(0.75)))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values('period').reset_index(drop=True)


def get_drug_distribution(df: pd.DataFrame) -> pd.Series:
    """Max patients using each drug across any period."""
    drug_max: dict = {}
    for col in df.columns:
        p = _parse_col(col)
        if p and p[0] == 'med':
            drug = p[1]
            n = int((pd.to_numeric(df[col], errors='coerce').fillna(0) > 0).sum())
            drug_max[drug] = max(drug_max.get(drug, 0), n)
    return pd.Series(drug_max).sort_values(ascending=False)


def get_comorbidity_rates(df: pd.DataFrame) -> pd.Series:
    """Max patients with each comorbidity across any period."""
    co_max: dict = {}
    for col in df.columns:
        p = _parse_col(col)
        if p and p[0] == 'co':
            co = p[1]
            n = int((pd.to_numeric(df[col], errors='coerce').fillna(0) > 0).sum())
            co_max[co] = max(co_max.get(co, 0), n)
    return pd.Series(co_max).sort_values(ascending=False)


def get_patient_summary(df: pd.DataFrame, disease: str = 'dm') -> dict:
    n = len(df)
    age = pd.to_numeric(df['age'], errors='coerce')
    sex = df['sex'].value_counts().to_dict() if 'sex' in df.columns else {}
    out = dict(n=n, age_mean=round(float(age.mean()), 1) if not age.isna().all() else None,
               age_std=round(float(age.std()), 1) if not age.isna().all() else None, sex=sex)
    if disease == 'dm':
        out['type1'] = int(pd.to_numeric(df.get('type1', 0), errors='coerce').fillna(0).sum())
        out['type2'] = int(pd.to_numeric(df.get('type2', 0), errors='coerce').fillna(0).sum())
    return out


def build_context_summary(dm_df: pd.DataFrame, ht_df: pd.DataFrame) -> str:
    dm_s = get_patient_summary(dm_df, 'dm')
    ht_s = get_patient_summary(ht_df, 'ht')
    dm_drugs = get_drug_distribution(dm_df).head(5).to_dict()
    ht_drugs = get_drug_distribution(ht_df).head(5).to_dict()
    dm_co = get_comorbidity_rates(dm_df).head(5).to_dict()
    hba1c = get_metric_trend(dm_df, 'lab', 'hba1c')
    hba1c_str = f"HbA1c mean at period 0: {hba1c[hba1c.period==0]['mean'].values[0]:.1f}" if len(hba1c) and 0 in hba1c.period.values else "HbA1c: ดูแนวโน้มในกราฟ"
    return (f"DM cohort: {dm_s['n']} patients, age {dm_s['age_mean']}±{dm_s['age_std']} ปี, "
            f"Type1={dm_s['type1']}, Type2={dm_s['type2']}\n"
            f"Top DM drugs: {dm_drugs}\nTop DM comorbidities: {dm_co}\n{hba1c_str}\n"
            f"HT cohort: {ht_s['n']} patients, age {ht_s['age_mean']}±{ht_s['age_std']} ปี\n"
            f"Top HT drugs: {ht_drugs}")
