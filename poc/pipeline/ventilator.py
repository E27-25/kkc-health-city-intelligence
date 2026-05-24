import json, os, re
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VENTILATOR_DIR


def get_all_patient_ids() -> list:
    return sorted([f[:-5] for f in os.listdir(VENTILATOR_DIR) if f.endswith('.json')])


def load_patient_records(patient_id: str) -> list:
    with open(os.path.join(VENTILATOR_DIR, f"{patient_id}.json"), encoding='utf-8') as f:
        return json.load(f)


def parse_patient_info(records: list) -> dict:
    r0 = records[0]
    # Find first record with a real diagnosis
    dx = next((r['diagnosis'] for r in records
                if r.get('diagnosis') and 'ไม่ระบุ' not in r.get('diagnosis', '')), r0.get('diagnosis', ''))

    pat_str = r0.get('patient', '')
    sex = 'Male' if 'ช' in pat_str else 'Female'
    age_m = re.search(r'(\d+)\s*ปี', pat_str)

    demo = r0.get('demographic', '')
    bw = re.search(r'(\d+)\s*kg', demo)
    ht = re.search(r'/\s*(\d+)\s*cm', demo)
    bmi = re.search(r'BMI\s+([\d.]+)', demo)

    all_caps = [c for r in records for c in r.get('captures', [])]
    return {
        'patient_id': r0.get('bed', '').split(',')[0].strip(),
        'age': int(age_m.group(1)) if age_m else None,
        'sex': sex,
        'weight': float(bw.group(1)) if bw else None,
        'height': float(ht.group(1)) if ht else None,
        'bmi': float(bmi.group(1)) if bmi else None,
        'diagnosis': dx,
        'ven': r0.get('ven', ''),
        'icu_days': len(records),
        'total_captures': len(all_caps),
        'captures_by_day': {r['bed'].split(',')[-1].strip(): r.get('captures', []) for r in records},
    }


def load_waveform(filename: str) -> pd.DataFrame:
    path = os.path.join(VENTILATOR_DIR, filename)
    df = pd.read_csv(path, encoding='utf-8-sig', skip_blank_lines=True)
    df.columns = ['flow', 'pressure', 'volume']
    return df.apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)


def detect_breaths(flow: np.ndarray, fs: int = 25) -> dict:
    peaks, _ = find_peaks(flow, height=5, distance=int(fs * 1.2))
    n = len(peaks)
    if n < 2:
        return {'n_breaths': n, 'breath_rate_bpm': None, 'peaks': peaks}
    duration_s = len(flow) / fs
    return {'n_breaths': n, 'breath_rate_bpm': round((n / duration_s) * 60, 1), 'peaks': peaks}


def extract_features(df: pd.DataFrame) -> dict:
    flow = df['flow'].values
    pressure = df['pressure'].values
    volume = df['volume'].values
    fs = 25
    breaths = detect_breaths(flow, fs)
    return {
        'duration_s': round(len(df) / fs, 1),
        'flow_mean': round(float(np.nanmean(flow)), 2),
        'flow_peak': round(float(np.nanmax(flow)), 2),
        'pressure_mean': round(float(np.nanmean(pressure)), 2),
        'pressure_peak': round(float(np.nanmax(pressure)), 2),
        'volume_mean': round(float(np.nanmean(volume)), 2),
        'n_breaths': breaths['n_breaths'],
        'breath_rate_bpm': breaths['breath_rate_bpm'],
    }


def build_context_summary(all_ids: list) -> str:
    lines = []
    for pid in all_ids:
        try:
            recs = load_patient_records(pid)
            info = parse_patient_info(recs)
            lines.append(f"  Patient {info['age']}yo {info['sex']}: {info['diagnosis'][:60]}, "
                         f"{info['icu_days']} ICU days, {info['total_captures']} waveform segments")
        except Exception as e:
            lines.append(f"  {pid}: error {e}")
    return "\n".join(lines)
