from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "news_summary_more.csv"
MODEL_DIR = BASE_DIR / "models" / "t5-small-headlines"
RESULTS_DIR = BASE_DIR / "results"


BASE_MODEL = "t5-small"
TASK_PREFIX = "summarize: "

MAX_SOURCE_TOKENS = 512
MAX_TARGET_TOKENS = 32
NUM_BEAMS = 4

LEARNING_RATE = 3e-4
BATCH_SIZE = 16
EPOCHS = 3
RANDOM_STATE = 42
