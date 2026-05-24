import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import COMPLAINTS

# Approximate centroids for Khon Kaen municipality zones
DISTRICT_COORDS = {
    'เขต 1':      (16.440, 102.836),
    'เขต 2':      (16.422, 102.845),
    'เขต 3':      (16.437, 102.813),
    'เขต 4':      (16.462, 102.838),
    'อาคารเขต 7': (16.435, 102.828),
    'ไม่ระบุ':    (16.440, 102.833),
}

# Reference traffic data (from KK Traffic Dashboard — external source)
TRAFFIC_REFERENCE = pd.DataFrame([
    dict(road='ถ.กสิกรทุ่งสร้าง', location='หน้าตลาดจอมพล',  lat=16.445, lon=102.840, car=52310, motorcycle=23450, truck=8920),
    dict(road='ถ.มิตรภาพ',        location='แยกหน้าศาลากลาง', lat=16.431, lon=102.842, car=66220, motorcycle=47205, truck=19043),
    dict(road='ถ.หน้าเมือง',      location='สี่แยกตลาดใหม่',   lat=16.438, lon=102.836, car=38900, motorcycle=18700, truck=5200),
    dict(road='ถ.ศรีจันทร์',      location='แยกน้ำพุ',         lat=16.442, lon=102.834, car=29500, motorcycle=12300, truck=3800),
    dict(road='ถ.พระลับ',         location='หน้า มข.',         lat=16.464, lon=102.817, car=18913, motorcycle=1667,  truck=2681),
])
TRAFFIC_REFERENCE['total'] = (TRAFFIC_REFERENCE['car']
                               + TRAFFIC_REFERENCE['motorcycle']
                               + TRAFFIC_REFERENCE['truck'])


def _parse_date(s):
    if not s or pd.isna(s):
        return pd.NaT
    try:
        d, m, y = str(s).strip().split('/')
        return pd.Timestamp(int(y) - 543, int(m), int(d))
    except Exception:
        return pd.NaT


def load_complaints() -> pd.DataFrame:
    df = pd.read_excel(COMPLAINTS)
    df['received_date'] = df['วันที่รับเรื่อง'].apply(_parse_date)
    df['resolved_date'] = df['วันที่เสร็จ'].apply(_parse_date)
    df['resolution_days'] = (df['resolved_date'] - df['received_date']).dt.days
    df['month'] = df['received_date'].dt.to_period('M').astype(str)
    df['lat'] = df['เขต'].map(lambda x: DISTRICT_COORDS.get(str(x), (None, None))[0])
    df['lon'] = df['เขต'].map(lambda x: DISTRICT_COORDS.get(str(x), (None, None))[1])
    return df


def get_district_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby('เขต').agg(
        count=('เลขคำร้อง', 'count'),
        avg_days=('resolution_days', 'mean'),
        breach=('สถานะ', lambda x: (x == 'เกินกำหนด').sum()),
    ).reset_index()
    stats['breach_pct'] = (stats['breach'] / stats['count'] * 100).round(1)
    stats['avg_days'] = stats['avg_days'].round(1)
    stats['lat'] = stats['เขต'].map(lambda x: DISTRICT_COORDS.get(x, (None, None))[0])
    stats['lon'] = stats['เขต'].map(lambda x: DISTRICT_COORDS.get(x, (None, None))[1])
    return stats


def get_type_distribution(df: pd.DataFrame) -> pd.Series:
    return df['ประเภทคำร้อง'].value_counts()


def get_status_distribution(df: pd.DataFrame) -> pd.Series:
    return df['สถานะ'].value_counts()


def get_monthly_trend(df: pd.DataFrame) -> pd.Series:
    return df.groupby('month')['เลขคำร้อง'].count().sort_index()


def build_context_summary(df: pd.DataFrame) -> str:
    ds = get_district_stats(df)
    types = get_type_distribution(df).head(5).to_dict()
    statuses = get_status_distribution(df).to_dict()
    avg_res = df['resolution_days'].dropna().mean()
    breach_total = (df['สถานะ'] == 'เกินกำหนด').sum()
    return (f"Complaints: {len(df)} records, {df['เขต'].nunique()} districts\n"
            f"Avg resolution: {avg_res:.1f} วัน, SLA breach: {breach_total} cases\n"
            f"Top types: {types}\nStatuses: {statuses}\n"
            f"District stats:\n{ds[['เขต','count','avg_days','breach_pct']].to_string(index=False)}")
