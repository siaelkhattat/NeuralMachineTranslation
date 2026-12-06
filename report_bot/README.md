# Darija Reports

A local chat app for workplace updates. Marian translates Latin-script Darija into English. LangGraph pauses at the editable draft, then uses the configured email delivery mode after confirmation.

## Run the preview

From the repository root, use Python 3.10 or later.

```sh
python3 -m venv report_bot/.venv
source report_bot/.venv/bin/activate
python -m pip install -r report_bot/requirements.txt
REPORT_DEMO=1 python -m uvicorn report_bot.app:app --host 127.0.0.1 --port 8000
```

Open [Darija Reports](http://127.0.0.1:8000). Choose **Use example**, translate it, edit the English draft, and confirm. Demo mode provides one fixed sample translation. Preview mode saves the approved email as a downloadable `.eml` file. Draft state and preview emails are stored in `report_bot/.state/`.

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

Set `REPORT_MODEL_DIR` to use a different exported Marian directory. For a separate Phase 6 `model.pt`, set `REPORT_MODEL_DIR` to its matching A1 directory and `REPORT_MODEL_WEIGHTS` to the file. Use `REPORT_MODEL_LABEL` to name that checkpoint in the UI.

## Enable email delivery

Preview is the default. To enable email delivery, set the following environment variables in your local shell and start the server in the same shell. Start with a test inbox.

| Variable | Value |
| --- | --- |
| `REPORT_TRANSPORT` | `smtp` |
| `REPORT_RECIPIENT` | The inbox that receives the approved update |
| `REPORT_SENDER` | The sender address accepted by the SMTP server |
| `SMTP_HOST` | The mail provider's SMTP server |
| `SMTP_SECURITY` | `starttls` or `ssl` |
| `SMTP_PORT` | Defaults to 587 for STARTTLS and 465 for SSL |
| `SMTP_USERNAME`, `SMTP_PASSWORD` | Credentials if the server requires authentication |
| `REPORT_RECIPIENT_NAME` | Name or title for the greeting, such as `Mr. Benali`. Defaults to `Team` |
| `REPORT_SIGNATURE_NAME` | Name below the sign-off. Defaults to `Assia El Khattat` |
| `REPORT_TIMEZONE` | Time zone used for the report date. Defaults to `Africa/Casablanca` |

The email draft includes a dated subject, greeting, translated update, and professional sign-off. **Confirm & send** submits the exact reviewed body to that recipient. A successful receipt means the SMTP server accepted the message. The local app runs as a single process on the loopback interface.
