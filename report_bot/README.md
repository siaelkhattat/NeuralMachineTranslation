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

Open [Darija Reports](http://127.0.0.1:8000). Choose **Use example**, enter your email and the recipient's email, then translate, review, and confirm. Demo mode provides one fixed sample translation. Preview mode saves the approved email as a downloadable `.eml` file. Draft state and preview emails are stored in `report_bot/.state/`.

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

## Enable email delivery

Preview is the default. To enable email delivery, set the following environment variables in the host's settings or in your local shell before starting the server.

| Variable | Value |
| --- | --- |
| `REPORT_TRANSPORT` | `smtp` |
| `REPORT_SENDER` | The verified sender address accepted by the SMTP server |
| `SMTP_HOST` | The mail provider's SMTP server |
| `SMTP_SECURITY` | `starttls` or `ssl` |
| `SMTP_PORT` | Defaults to 587 for STARTTLS and 465 for SSL |
| `SMTP_USERNAME`, `SMTP_PASSWORD` | Credentials if the server requires authentication |
| `REPORT_RECIPIENT_NAME` | Name or title for the greeting, such as `Mr. Benali`. Defaults to `Team` |
| `REPORT_SIGNATURE_NAME` | Optional name below the sign-off. Defaults to the address entered under **Your email address** |
| `REPORT_TIMEZONE` | Time zone used for the report date. Defaults to `Africa/Casablanca` |

The addresses shown during review are saved with the draft. **Confirm & send** sends the reviewed body to the selected recipient. The email's **From** is the verified `REPORT_SENDER`, and **Reply-To** is the address entered under **Your email address**. A successful receipt means the SMTP server accepted the message. Verify inbox delivery separately.

## Deploy a private pilot on Render

1. Push the deployment changes to the GitHub branch you want Render to deploy. In Render, choose **New → Blueprint**, connect the repo, and select that branch. Set the prompted `REPORT_TRANSPORT` to `preview`. Review the paid web service and 1 GB disk before applying the Blueprint. It configures one CPU worker, a 2 GB instance, and the `/health` endpoint. [Render Blueprints](https://render.com/docs/infrastructure-as-code)
2. Open the service's HTTPS URL. Sign in with username `reports` and the generated `REPORT_ACCESS_PASSWORD` from the service's **Environment** page. This is a shared login for a small group of pilot testers. `/health` is a public process check. The secured UI shows when the checkpoint files are available. Share the HTTPS URL and password only with invited testers.
3. Upload the exported model to the persistent disk. Add your SSH public key to Render and copy the service's SSH address from **Connect**. On your computer, from the repo root, run the following for the initial upload. Substitute the SSH address Render shows for `SERVICE_SSH`. The folder must contain the complete Marian export, including its tokenizer files. [Render SSH setup](https://render.com/docs/ssh)

   ```sh
   SERVICE_SSH='YOUR_SERVICE@ssh.YOUR_REGION.render.com'
   ssh "$SERVICE_SSH" 'mkdir -p /var/data/model-upload'
   scp -s ./report_bot_checkpoint/* "$SERVICE_SSH:/var/data/model-upload/"
   ssh "$SERVICE_SSH" 'test ! -e /var/data/model && mv /var/data/model-upload /var/data/model'
   ```

   Translation starts when the complete export is in `/var/data/model`. Reload the page and test a translation. SQLite and downloaded email previews are backed by `/var/data/state`; leave those files in place across redeploys. [Render persistent disks](https://render.com/docs/disks)
4. Approve a preview and download the `.eml`. Check the recipient, reply address, subject, and body. When ready for live mail, add the SMTP values above in Render's **Environment** page, switch `REPORT_TRANSPORT` to `smtp`, and deploy. Start a fresh draft to a test inbox, then confirm it and verify that it arrives once. Open the email and check that replies target the address entered in the form. Render allows outbound SMTP on ports 465 and 587 on paid services. [Render SMTP rules](https://render.com/articles/can-i-send-email-over-smtp-from-render)

The model is loaded on the first translation, so that request can take longer. Monitor memory and first-request latency in Render before sharing the app. Keep checkpoints, SMTP credentials, and workplace drafts out of GitHub.
