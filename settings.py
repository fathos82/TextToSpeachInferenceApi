# settings.py
import os
from dotenv import load_dotenv
load_dotenv()
# ── server ────────────────────────────────────────────────────────────────────
DEBUG     = True #os.getenv("DEBUG", "false").lower() == "true"
LOG_LEVEL = "INFO" # os.getenv("LOG_LEVEL", "INFO").upper()

# ── model pool ────────────────────────────────────────────────────────────────
ABORT_ON_OVERSIZED_MODEL       = False # os.getenv("ABORT_ON_OVERSIZED_MODEL", "false").lower() == "true"

EVICT_BLOCK_UNTIL_VRAM_FREE    = True # os.getenv("EVICT_BLOCK_UNTIL_VRAM_FREE", "false").lower() == "true"
EVICT_MAX_WAIT_ATTEMPTS        = 120 # int(os.getenv("EVICT_MAX_WAIT_ATTEMPTS", "35"))

EVICT_OFFLOAD_TO_CPU           = True # os.getenv("EVICT_OFFLOAD_TO_CPU", "true").lower() == "true"
EVICT_OFFLOAD_MAX_RAM_PERCENT  = 80 # float(os.getenv("EVICT_OFFLOAD_MAX_RAM_PERCENT", "80"))