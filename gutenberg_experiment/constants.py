from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
CATALOG_PATH = DATA_DIR / "book_catalog.json"
MANIFEST_PATH = DATA_DIR / "corpus_manifest.json"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
FIXTURES_DIR = DATA_DIR / "fixtures"
CATALOG_HEADERS_PATH = FIXTURES_DIR / "catalog_gutenberg_headers.json"

# Gutenberg robot policy: approved plain-text cache URLs (no API key).
GUTENBERG_CACHE_URL = "https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
GUTENBERG_FILES_URL = "https://www.gutenberg.org/files/{gid}/{gid}-0.txt"
USER_AGENT = "gutenberg-model/0.1 (+https://github.com/rlancaster243/gutenberg-ngram-vs-transformer; experiment bot; polite)"

TRANSFORMER_MAX_WALL_SECONDS = 60 * 60
TRANSFORMER_MAX_TRAIN_TOKENS = 5_000_000
# Owner-approved amendment (docs/AMENDMENTS.md): wall-clock cap alone is not Inconclusive at or above this count.
TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME = 3_700_000

VOCAB_SIZE = 8192
MAX_SEQ_LEN = 256
TARGET_PARAM_COUNT = 5_000_000