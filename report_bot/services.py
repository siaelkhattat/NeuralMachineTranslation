from dataclasses import dataclass
from datetime import datetime
import logging
import os
from pathlib import Path
import re
from tempfile import gettempdir
from threading import Lock
from zoneinfo import ZoneInfo

from email_validator import EmailNotValidError, validate_email

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = "saliit l-inventaire dyal stock lyoum. livraison ghadi t2kher sa3a."
EXAMPLE_ENGLISH = "I finished the stock inventory today. The delivery will be delayed by an hour."
MARIAN_FILES = ("config.json", "vocab.json", "source.spm", "target.spm")
HUB_EXPORT_FILES = (*MARIAN_FILES, "model.safetensors", "generation_config.json",
                    "tokenizer_config.json", "special_tokens_map.json")
log = logging.getLogger(__name__)


def mailbox(value: str) -> str:
    try:
        address = validate_email(value.strip(), check_deliverability=False, allow_smtputf8=False, test_environment=True)
    except EmailNotValidError as error:
        raise ValueError("Enter a single valid email address.") from error
    return address.ascii_email


@dataclass(frozen=True)
class Settings:
    state_dir: Path
    model_dir: Path
    weights: Path | None
    demo: bool
    recipient_name: str = "Team"
    signature_name: str = ""
    report_timezone: str = "Africa/Casablanca"
    access_password: str = ""
    model_repo: str = ""
    hf_token: str = ""

    @classmethod
    def from_env(cls):
        access_password = os.getenv("REPORT_ACCESS_PASSWORD", "")
        if os.getenv("RENDER") == "true" and not access_password.strip():
            raise ValueError("Set REPORT_ACCESS_PASSWORD for private access on Render.")
        weights = os.getenv("REPORT_MODEL_WEIGHTS")
        return cls(
            state_dir=Path(os.getenv("REPORT_STATE_DIR", ROOT / "report_bot/.state")).expanduser(),
            model_dir=Path(os.getenv("REPORT_MODEL_DIR", ROOT / "checkpoints/report_bot")).expanduser(),
            weights=Path(weights).expanduser() if weights else None,
            demo=os.getenv("REPORT_DEMO") == "1",
            recipient_name=os.getenv("REPORT_RECIPIENT_NAME", "").strip() or "Team",
            signature_name=os.getenv("REPORT_SIGNATURE_NAME", "").strip(),
            report_timezone=os.getenv("REPORT_TIMEZONE", "Africa/Casablanca"),
            access_password=access_password,
            model_repo=os.getenv("REPORT_MODEL_REPO", "").strip(),
            hf_token=os.getenv("HF_TOKEN", "").strip(),
        )


def daily_email(english: str, settings: Settings, *, signature_email: str = "", now: datetime | None = None) -> tuple[str, str]:
    zone = ZoneInfo(settings.report_timezone)
    report_date = (now.astimezone(zone) if now is not None else datetime.now(zone)).date()
    display_date = f"{report_date.day} {report_date:%B %Y}"
    subject = f"Daily work update — {display_date}"
    signature = "\n".join(filter(None, (settings.signature_name, signature_email))) or "Darija Reports"
    body = (
        f"Dear {settings.recipient_name},\n\n"
        f"Please find below my work update for {display_date}.\n\n"
        f"{english.strip()}\n\n"
        f"Kind regards,\n{signature}"
    )
    return subject, body


class TranslationError(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    pass


class Translator:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = Lock()
        self._model = None
        self._tokenizer = None

    @property
    def ready(self) -> bool:
        settings = self.settings
        if settings.demo:
            return True
        if settings.model_repo:
            return bool(settings.hf_token)
        model_weights = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
        return (
            all((settings.model_dir / name).is_file() for name in MARIAN_FILES)
            and any((settings.model_dir / name).is_file() for name in model_weights)
            and (settings.weights is None or settings.weights.is_file())
        )

    @property
    def setup_message(self) -> str:
        if self.settings.model_repo:
            return "Set HF_TOKEN to read the private Hugging Face model."
        return "Configure REPORT_MODEL_DIR or set REPORT_MODEL_REPO and HF_TOKEN for the private model."

    def checkpoint_dir(self) -> Path:
        settings = self.settings
        if not settings.model_repo:
            return settings.model_dir

        from huggingface_hub import snapshot_download
        from requests import RequestException

        try:
            path = Path(snapshot_download(
                settings.model_repo,
                token=settings.hf_token,
                cache_dir=Path(gettempdir()) / "darija-hub",
                allow_patterns=HUB_EXPORT_FILES,
                max_workers=2,
            ))
        except (OSError, ValueError, RequestException) as error:
            log.warning("Private model download failed (%s).", type(error).__name__)
            raise ModelUnavailable("Check the private model repository and its read token, then retry.") from error

        if not all((path / name).is_file() for name in (*MARIAN_FILES, "model.safetensors")):
            raise ModelUnavailable("Upload the complete Marian export to the root of the private model repository.")
        return path

    def translate(self, text: str) -> str:
        if self.settings.demo:
            if text.strip() != EXAMPLE:
                raise TranslationError("Use the supplied example in demo mode.")
            return EXAMPLE_ENGLISH

        if not self.ready:
            raise ModelUnavailable(self.setup_message)
        import torch
        from transformers import AutoTokenizer, MarianMTModel

        # Keep the cased Arabizi text and decode each sentence using the Phase 7 settings.
        paragraphs = [re.split(r"(?<=[.!?])\s+", line.strip())
                      for line in text.splitlines() if line.strip()]
        sentences = [sentence for paragraph in paragraphs for sentence in paragraph]
        with self._lock, torch.inference_mode():
            if self._model is None:
                model_dir = self.checkpoint_dir()
                tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                model = MarianMTModel.from_pretrained(model_dir, local_files_only=True)
                if self.settings.weights is not None and not self.settings.model_repo:
                    weights = torch.load(self.settings.weights, map_location="cpu", weights_only=True)
                    model.load_state_dict(weights)
                self._tokenizer, self._model = tokenizer, model.float().eval()
            inputs = self._tokenizer(sentences)
            if any(len(ids) > 64 for ids in inputs.input_ids):
                raise TranslationError("Split long sentences into shorter updates and try again.")
            translated = []
            for start in range(0, len(sentences), 8):
                batch = {name: values[start:start + 8] for name, values in inputs.items()}
                encoded = self._tokenizer.pad(batch, padding=True, return_tensors="pt")
                outputs = self._model.generate(**encoded, num_beams=4, max_new_tokens=64)
                translated.extend(value.strip() for value in self._tokenizer.batch_decode(outputs, skip_special_tokens=True))
        if any(not sentence for sentence in translated):
            raise TranslationError("Marian returned an empty sentence. Try rephrasing the update.")
        parts = iter(translated)
        return "\n".join(" ".join(next(parts) for _ in paragraph) for paragraph in paragraphs)
