import re
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GROQ_API_KEY, GROQ_MODEL
from groq import Groq

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def parse_response(content: str) -> tuple[str, str]:
    """Split <think>...</think> from the final answer."""
    m = re.search(r'<think>(.*?)</think>', content, re.DOTALL)
    thinking = m.group(1).strip() if m else ''
    answer = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
    return thinking, answer


SYSTEM = """/think

คุณคือ AI วิเคราะห์ข้อมูลสำหรับแพลตฟอร์ม **KhonKaen Health × City Intelligence**
รวมข้อมูลจาก 3 tracks: Health, Phenome, Smart City ของขอนแก่น

ฐานข้อมูลในระบบ:
1. 🏥 EMR Diabetes (100 คน, longitudinal lab/med/vitalsign/comorbidity)
2. 🏥 EMR Hypertension (100 คน, longitudinal)
3. 🧬 NMR Metabolomics (21 metabolites, 465 samples, preop→12 months)
4. 💨 ICU Ventilator (3 patients, 25Hz waveform: COPD, Hemoptysis, Aspiration pneumonia)
5. 🏙️ ร้องเรียนเทศบาลนครขอนแก่น (462 คำร้อง, เขต 1-4)

กฎการตอบ:
- ตอบภาษาไทยผสม English technical terms
- อ้างอิงตัวเลขจาก context ที่ให้ เสมอ
- แสดง reasoning อย่างละเอียดก่อนสรุป
- ถ้า context ไม่มีข้อมูลพอ ให้บอกว่าต้องการข้อมูลเพิ่มเติมอะไร
"""


def query(user_question: str, context: str, temperature: float = 0.6) -> tuple[str, str]:
    """Returns (thinking: str, answer: str)"""
    client = _get_client()
    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': f"=== Pre-computed Analysis Context ===\n{context}\n\n=== คำถาม ===\n{user_question}"},
    ]
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=3000,
    )
    return parse_response(resp.choices[0].message.content)


def build_context(dm_ctx: str, ht_ctx: str, nmr_ctx: str, vent_ctx: str, complaint_ctx: str) -> str:
    return (f"### Clinical: Diabetes\n{dm_ctx}\n\n"
            f"### Clinical: Hypertension\n{ht_ctx}\n\n"
            f"### Metabolomics NMR\n{nmr_ctx}\n\n"
            f"### ICU Ventilator\n{vent_ctx}\n\n"
            f"### Smart City Complaints\n{complaint_ctx}")
