# KhonKaen Health × City Intelligence Platform

> ระบบวิเคราะห์ข้อมูลอัจฉริยะสำหรับขอนแก่น — รวม Clinical, Phenomics, และ Smart City
> ภายใต้ Knowledge Graph เดียวและ AI Agent ที่ตอบคำถามข้ามโดเมน

**BDI Hackathon 2026 · Tracks: Health + Phenome + Smart City**

---

## The Problem

ข้อมูลขอนแก่นมีอยู่มาก — แต่กระจายอยู่ใน silo ที่ไม่คุยกัน

```
โรงพยาบาลศรีนครินทร์          เทศบาลนครขอนแก่น
─────────────────────          ──────────────────
EMR: เบาหวาน 70K คน           คำร้องประชาชน 46K ราย
EMR: ความดัน 150K คน          กล้องจราจร 35 จุด
ICU: Ventilator waveform       3D scan เมือง 1,274 tiles
NMR: 20K+ metabolite features
         │                              │
         └──────── ไม่เคยคุยกัน ────────┘
                  ไม่มีระบบ query ข้ามโดเมน
```

**คำถามที่ตอบไม่ได้ในปัจจุบัน:**
- ยา ARB กับ CCB — ตัวไหนลด SBP ได้ดีกว่าในผู้ป่วยที่มี CKD ร่วม?
- Metabolite ตัวไหนบ่งชี้ว่า HbA1c จะแย่ลงใน 6 เดือน?
- ผู้ป่วย COPD ใน ICU มี waveform pattern ผิดปกติก่อนวิกฤตได้ไหม?
- เขตไหนมีคำร้องซ้ำซาก และทำไมถึงเกินกำหนดบ่อย?

---

## The Solution: 2-Pillar Platform

```
╔══════════════════════════════════════════════════════════════╗
║           KhonKaen Health × City Intelligence                ║
╠═══════════════════════╦══════════════════════════════════════╣
║  PILLAR 1             ║  PILLAR 2                            ║
║  Clinical Intelligence║  City Intelligence                   ║
║  ───────────────────  ║  ────────────────────                ║
║  User: แพทย์/นักวิจัย ║  User: เทศบาลนครขอนแก่น             ║
║                       ║                                      ║
║  NMR Metabolomics     ║  Complaint NLP + Routing             ║
║  → biomarker ranking  ║  → classify 40 types (Thai text)     ║
║  → timepoint analysis ║  → predict resolution days           ║
║                       ║  → SLA breach detection              ║
║  DM + HT EMR          ║                                      ║
║  → drug effectiveness ║  Traffic + 3D City                   ║
║  → risk stratification║  → GPS density overlay               ║
║  → longitudinal trends║  → urban structure context           ║
║                       ║                                      ║
║  ICU Ventilator       ║                                      ║
║  → waveform anomaly   ║                                      ║
║  → breath detection   ║                                      ║
╠═══════════════════════╩══════════════════════════════════════╣
║            SHARED INFRASTRUCTURE                             ║
║                                                              ║
║  Knowledge Graph          AI Orchestrator                    ║
║  ─────────────────        ──────────────────────────         ║
║  Patient → Disease        qwen3-32b (Groq)                   ║
║  Disease → Metabolite     Extended thinking <think>          ║
║  Metabolite → Drug        Routes query → correct pillar      ║
║  Complaint → District     Cross-domain synthesis             ║
║  District → IssueType     Thai + English output              ║
╚══════════════════════════════════════════════════════════════╝
                              │
          ┌───────────────────┴──────────────────┐
          │     READY FOR REAL LINKAGE            │
          │  เมื่อมี patient district data →      │
          │  health burden × city stress          │
          │  correlation เปิดใช้ได้ทันที          │
          └───────────────────────────────────────┘
```

---

## Dataset Usage

| Dataset | Pillar | บทบาท | Depth |
|---------|--------|--------|-------|
| NMR Result (465 samples, 21 metabolites) | 1 — Clinical | Core biomarker discovery | ⭐⭐⭐⭐⭐ |
| Diabetes EMR (100 pts × 4,714 cols) | 1 — Clinical | Longitudinal drug + lab analysis | ⭐⭐⭐⭐⭐ |
| Hypertension EMR (100 pts × 4,190 cols) | 1 — Clinical | BP trend + drug class comparison | ⭐⭐⭐⭐⭐ |
| Ventilator Waveform (3 patients, 25Hz) | 1 — Clinical | Breath detection + anomaly demo | ⭐⭐⭐ |
| Complaints (462 records, Thai text) | 2 — City | NLP classify + geo heatmap | ⭐⭐⭐⭐⭐ |
| Traffic GPS (25 points, external) | 2 — City | Spatial reference overlay | ⭐⭐ |
| 3D Point Cloud (12 tiles, OBJ) | 2 — City | Urban context visualization | ⭐⭐ |
| NMR Pattern (PDF) | — | Visual reference เท่านั้น | ⭐ |

---

## User Stories

### Pillar 1 — Clinical
> **"ดร.สมชาย อายุรแพทย์ โรงพยาบาลศรีนครินทร์"**
>
> "ผมอยากรู้ว่าผู้ป่วยเบาหวานที่ใช้ metformin ร่วมกับ dapagliflozin — HbA1c ดีขึ้นกว่า
> กลุ่มที่ใช้แค่ metformin อย่างเดียวไหม และ metabolite ตัวไหนที่บ่งชี้ความเสี่ยงสูง?"

### Pillar 2 — City
> **"คุณวิภา เจ้าหน้าที่ส่วนการโยธา เทศบาลนครขอนแก่น"**
>
> "เรารับคำร้องวันละหลายสิบใบ อยากให้ระบบช่วยจัดหมวด ส่งต่อส่วนงานอัตโนมัติ
> และบอกได้ว่าคำร้องนี้น่าจะใช้เวลากี่วัน เขตไหนมีปัญหาซ้ำซากอะไร"

### Cross-Pillar (AI Agent)
> **"นายแพทย์ใหญ่ / นายกเทศมนตรี"**
>
> "ขอภาพรวมว่า เขต 2 ซึ่งมีคำร้องเรื่องน้ำท่วมสูงสุด
> สัมพันธ์กับ health burden ในพื้นที่นั้นอย่างไร?"
> *(ตอบได้เมื่อมี patient district data — platform พร้อมรับข้อมูลนั้นทันที)*

---

## Architecture

```
DATA LAYER
──────────────────────────────────────────────────────────────
Pillar 1                           Pillar 2
NMR TSV → metabolite matrix        Complaints XLSX → Thai NLP
DM XLSX → 4,714-col reshape        Traffic GPS → spatial layer
HT XLSX → 4,190-col reshape        3D tar.gz → OBJ tiles
Ventilator CSV+JSON → 25Hz signal
         │                                   │
         ▼                                   ▼
PIPELINE LAYER (pandas, scipy, sklearn)
──────────────────────────────────────────────────────────────
emr.py          nmr.py          ventilator.py   complaints.py
drug trends     PCA             breath detect   date parse
lab trends      biomarker rank  anomaly score   district stats
comorbidities   heatmap         feature extract geo coords
         │                                   │
         ▼                                   ▼
KNOWLEDGE GRAPH (NetworkX → Neo4j)
──────────────────────────────────────────────────────────────
Patient → Disease → Lab → Medication → Comorbidity
Metabolite → Sample → Timepoint
Complaint → District → IssueType
         │
         ▼
AI ORCHESTRATOR (Groq · qwen3-32b · <think>)
──────────────────────────────────────────────────────────────
Routes query → Clinical Agent | City Agent | Cross-Domain
Synthesizes answer with context from both pillars
         │
         ▼
STREAMLIT DASHBOARD
──────────────────────────────────────────────────────────────
[Overview] [Clinical Intelligence] [City Intelligence]
[Knowledge Graph] [Ask AI]
```

---

## Technical Stack

| Layer | Tech |
|-------|------|
| Data pipeline | pandas, numpy, scipy, scikit-learn |
| NMR / signal | scipy.signal (peak detection), PCA |
| Thai NLP | LLM-based classification (Groq) |
| Knowledge Graph | NetworkX (POC) |
| AI Orchestrator | Groq API · qwen/qwen3-32b |
| Geospatial | Plotly scatter_mapbox (open-street-map) |
| Dashboard | Streamlit |

---

## Honest Scope

### ✅ ทำได้จริงใน POC นี้
- Longitudinal trend analysis: HbA1c, SBP/DBP ตาม 60-day periods
- Drug effectiveness: compare lab outcomes between medication groups (statistical, n=100)
- NMR biomarker ranking + PCA + heatmap across 5 timepoints
- Ventilator breath detection + feature extraction (demo quality, n=3)
- Thai complaint text → LLM classification (40 types)
- District heatmap: complaint density + resolution time + SLA breach
- Knowledge Graph: 40 nodes, 54 edges across both pillars
- Cross-domain AI query: qwen3-32b with extended thinking

### ⚠️ POC limitations
- EMR: n=100, sparse data (~5% non-null) → statistical analysis, ไม่ใช่ production ML
- Ventilator: n=3 → demo เท่านั้น
- Traffic: ไม่มีวิดีโอ local → ใช้ GPS stats เป็น reference layer
- 3D: .3mxb proprietary → OBJ visualization เท่านั้น
- City-Health linkage: ยังไม่มี patient location → แสดงเป็น "future capability"

### ❌ ไม่ได้ทำ
- Real-time data ingestion
- NMR Pattern PDF parsing
- True patient-district geospatial correlation (ไม่มี patient lat/lon)
- Production-scale ML

---

## Project Structure

```
poc/
├── app.py                    ← Streamlit (5 tabs, 2-pillar layout)
├── config.py                 ← paths + Groq API key
├── requirements.txt
├── pipeline/
│   ├── emr.py               ← DM + HT: trends, drugs, comorbidities
│   ├── nmr.py               ← NMR: PCA, biomarker ranking, heatmap
│   ├── ventilator.py        ← Waveform: breath detect, features
│   └── complaints.py        ← Thai text: dates, district stats, geo
├── graph/
│   └── kg.py                ← Knowledge Graph builder + plotly viz
└── agents/
    └── orchestrator.py      ← Groq qwen3-32b + <think> parser
```

---

## Demo Flow (Hackathon Presentation)

```
1. Overview (30s)
   → "ขอนแก่นมีข้อมูลมากมาย แต่กระจายอยู่ใน silo"
   → แสดง 2-pillar diagram

2. Pillar 1: Clinical (2 min)
   → HbA1c trend ก่อน/หลัง diagnosis
   → Top drugs: metformin 39%, dapagliflozin rising
   → NMR PCA: timepoints แยกชัดเจน
   → Top biomarker: lipoproteins, acetate

3. Pillar 2: City (2 min)
   → Complaint map: เขต 2 มีคำร้องมากสุด
   → Top issue: ไฟฟ้าชำรุด, ท่อระบายน้ำ
   → Resolution time analysis + SLA breach

4. Shared Layer (1 min)
   → Knowledge Graph: 40 nodes เชื่อมทั้ง 2 pillars
   → ถาม AI: "ยา DM ตัวไหนบ่อยสุด?" → qwen3 คิด + ตอบ
   → ถาม AI: "เขตไหนปัญหาอะไร?" → cross-domain answer

5. Vision (30s)
   → "เมื่อมี patient district data → city-health correlation เปิดใช้ได้ทันที"
   → Platform นี้ ready รอข้อมูลนั้น
```

---

*Data sources: โรงพยาบาลศรีนครินทร์ มหาวิทยาลัยขอนแก่น · สถาบันฟีโนมแห่งชาติ (MTBLS242) · เทศบาลนครขอนแก่น · One Geo Survey Ltd.*
