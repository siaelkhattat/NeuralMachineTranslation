# Darija Reports

A local chat app for workplace updates. Marian translates Latin-script Darija into English. LangGraph pauses at the editable draft, then opens the confirmed report in your mail app.

## Run the app

From the repository root, use Python 3.10 or later.

```sh
python3 -m venv report_bot/.venv
source report_bot/.venv/bin/activate
python -m pip install -r report_bot/requirements.txt
REPORT_DEMO=1 python -m uvicorn report_bot.app:app --host 127.0.0.1 --port 8000
```

Open [Darija Reports](http://127.0.0.1:8000). Choose **Use example**, enter a recipient, and optionally add your email to the signature. Translate the update, review and confirm the English draft, then choose **Open mail**. Your mail client fills in the recipient, subject, and body for you to send. Demo mode provides one fixed sample translation. Draft state is stored in `report_bot/.state/`.

## Use the provisional B1 checkpoint

Once the CPU evaluation cell is finished, run this export in a Colab runtime with the project Drive mounted. It combines the seed‑42 B1 weights with the corresponding A1 tokenizer and model configuration. It copies no training data or reports.

```python
from pathlib import Path
import shutil
import tempfile
import torch
from google.colab import files
from transformers import AutoTokenizer, MarianMTModel

base = Path("/content/drive/MyDrive/NeuralMachineTranslation")
a1 = base / "runs/phase2/A1_opus-mt-ar-en_e30_lr5e-05_seed42/best"
b1 = base / "runs/phase6/full/B1_right_seed42_w0.3_496cd445f6c8/model.pt"

with tempfile.TemporaryDirectory(dir="/content") as temporary:
    folder = Path(temporary)
    model = MarianMTModel.from_pretrained(a1, local_files_only=True)
    model.load_state_dict(torch.load(b1, map_location="cpu", weights_only=True))
    model.save_pretrained(folder, safe_serialization=True)
    AutoTokenizer.from_pretrained(a1, local_files_only=True).save_pretrained(folder)
    archive = shutil.make_archive("/content/report_bot_checkpoint", "zip", root_dir=folder)
files.download(archive)
```

Extract the archive into `checkpoints/report_bot/` so it contains `config.json`, `model.safetensors`, and the tokenizer files. Run the server again in model mode.

```sh
REPORT_DEMO=0 python -m uvicorn report_bot.app:app --host 127.0.0.1 --port 8000
```

Set `REPORT_MODEL_DIR` to use a different exported Marian directory. For a separate Phase 6 `model.pt`, set `REPORT_MODEL_DIR` to its matching A1 directory and `REPORT_MODEL_WEIGHTS` to the file.
