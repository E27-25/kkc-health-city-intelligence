import os

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "qwen/qwen3-32b"

# Absolute path — works regardless of cwd
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "bdi-hackathon-2026-sampled-dataset")

DM_FILE       = os.path.join(DATA_DIR, "diabetes",    "data_dictionary_diabetes_example.xlsx")
HT_FILE       = os.path.join(DATA_DIR, "hypertension", "data_dictionary_hypertension_example.xlsx")
NMR_RESULTS   = os.path.join(DATA_DIR, "nmr-result",  "Domain_2_NMR_results_MTBLS242.tsv")
NMR_SAMPLES   = os.path.join(DATA_DIR, "nmr-result",  "Domain_2_sample_table_MTBLS242.tsv")
COMPLAINTS    = os.path.join(DATA_DIR, "complaints",  "ข้อมูลคำร้อง_sampled.xlsx")
VENTILATOR_DIR = os.path.join(DATA_DIR, "ventilator", "smart_icu_data")
