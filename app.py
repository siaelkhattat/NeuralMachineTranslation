import os
from tempfile import gettempdir

# Bound CPU concurrency and keep the model cache on the writable volume.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", os.path.join(gettempdir(), "darija-hub-home"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from report_bot.app import create_app

app = create_app(browser_drafts=True)
