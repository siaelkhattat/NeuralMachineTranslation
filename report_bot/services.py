from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from email import policy
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import format_datetime
import logging
import os
from pathlib import Path
import re
import smtplib
import sqlite3
import ssl
from threading import Lock
from zoneinfo import ZoneInfo

from email_validator import EmailNotValidError, validate_email

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = "saliit l-inventaire dyal stock lyoum. livraison ghadi t2kher sa3a."
EXAMPLE_ENGLISH = "I finished the stock inventory today. The delivery will be delayed by an hour."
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
    sender: str
    transport: str
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_security: str = "starttls"
    smtp_username: str = ""
    smtp_password: str = ""
    recipient_name: str = "Team"
    signature_name: str = ""
    report_timezone: str = "Africa/Casablanca"
    access_password: str = ""

    @classmethod
    def from_env(cls):
        transport = os.getenv("REPORT_TRANSPORT", "preview")
        smtp_security = os.getenv("SMTP_SECURITY", "starttls")
        if transport not in {"preview", "smtp"} or smtp_security not in {"starttls", "ssl"}:
            raise ValueError("Choose preview or smtp delivery, with starttls or ssl for SMTP.")
        sender = os.getenv("REPORT_SENDER")
        host = os.getenv("SMTP_HOST", "")
        username, password = os.getenv("SMTP_USERNAME", ""), os.getenv("SMTP_PASSWORD", "")
        if transport == "smtp" and not (sender and host and bool(username) == bool(password)):
            raise ValueError("SMTP requires REPORT_SENDER, SMTP_HOST and paired credentials if used.")
        access_password = os.getenv("REPORT_ACCESS_PASSWORD", "")
        if os.getenv("RENDER") == "true" and not access_password.strip():
            raise ValueError("Set REPORT_ACCESS_PASSWORD for private access on Render.")
        weights = os.getenv("REPORT_MODEL_WEIGHTS")
        return cls(
            state_dir=Path(os.getenv("REPORT_STATE_DIR", ROOT / "report_bot/.state")).expanduser(),
            model_dir=Path(os.getenv("REPORT_MODEL_DIR", ROOT / "checkpoints/report_bot")).expanduser(),
            weights=Path(weights).expanduser() if weights else None,
            demo=os.getenv("REPORT_DEMO") == "1",
            sender=mailbox(sender or "reports@example.test"),
            transport=transport,
            smtp_host=host,
            smtp_port=int(os.getenv("SMTP_PORT", "465" if smtp_security == "ssl" else "587")),
            smtp_security=smtp_security,
            smtp_username=username,
            smtp_password=password,
            recipient_name=os.getenv("REPORT_RECIPIENT_NAME", "").strip() or "Team",
            signature_name=os.getenv("REPORT_SIGNATURE_NAME", "").strip(),
            report_timezone=os.getenv("REPORT_TIMEZONE", "Africa/Casablanca"),
            access_password=access_password,
        )


def daily_email(english: str, settings: Settings, *, reply_to: str = "", now: datetime | None = None) -> tuple[str, str]:
    zone = ZoneInfo(settings.report_timezone)
    report_date = (now.astimezone(zone) if now is not None else datetime.now(zone)).date()
    display_date = f"{report_date.day} {report_date:%B %Y}"
    subject = f"Daily work update — {display_date}"
    body = (
        f"Dear {settings.recipient_name},\n\n"
        f"Please find below my work update for {display_date}.\n\n"
        f"{english.strip()}\n\n"
        f"Kind regards,\n{settings.signature_name or reply_to or 'Darija Reports'}"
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
        files = ("config.json", "vocab.json", "source.spm", "target.spm")
        model_weights = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
        return settings.demo or (
            all((settings.model_dir / name).is_file() for name in files)
            and any((settings.model_dir / name).is_file() for name in model_weights)
            and (settings.weights is None or settings.weights.is_file())
        )

    def translate(self, text: str) -> str:
        if self.settings.demo:
            if text.strip() != EXAMPLE:
                raise TranslationError("Use the supplied example in demo mode.")
            return EXAMPLE_ENGLISH

        if not self.ready:
            raise ModelUnavailable("Configure the local Marian checkpoint to translate.")
        import torch
        from transformers import AutoTokenizer, MarianMTModel

        # Keep the cased Arabizi text and decode each sentence using the Phase 7 settings.
        paragraphs = [re.split(r"(?<=[.!?])\s+", line.strip())
                      for line in text.splitlines() if line.strip()]
        sentences = [sentence for paragraph in paragraphs for sentence in paragraph]
        with self._lock, torch.inference_mode():
            if self._model is None:
                tokenizer = AutoTokenizer.from_pretrained(self.settings.model_dir, local_files_only=True)
                model = MarianMTModel.from_pretrained(self.settings.model_dir, local_files_only=True)
                if self.settings.weights is not None:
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


class Delivery:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.database = settings.state_dir / "delivery.sqlite3"
        self.outbox = settings.state_dir / "outbox"
        self.outbox.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS deliveries (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, created_at TEXT NOT NULL
            )""")

    def preview_path(self, draft_id: str) -> Path:
        return self.outbox / f"{draft_id}.eml"

    def deliver(self, draft_id: str, recipient: str, body: str, transport: str, subject: str, *, reply_to: str = "") -> dict:
        settings = self.settings
        if transport != settings.transport:
            return {"status": "delivery_failed", "detail": "Delivery settings changed. Create a new draft."}

        now = datetime.now(timezone.utc)
        with closing(sqlite3.connect(self.database)) as db, db:
            reservation = db.execute(
                "INSERT OR IGNORE INTO deliveries VALUES (?, ?, ?)",
                (draft_id, "sending", now.isoformat()),
            )
            if reservation.rowcount == 0:
                status, timestamp = db.execute(
                    "SELECT status, created_at FROM deliveries WHERE id = ?", (draft_id,)
                ).fetchone()
                # If a process stopped during SMTP, retrying could send a duplicate.
                if status == "sending":
                    status = "saved_preview" if transport == "preview" and self.preview_path(draft_id).is_file() else "delivery_unknown"
                return self.receipt(draft_id, status, timestamp)

        message = EmailMessage(policy=policy.SMTP)
        message["From"] = settings.sender
        message["To"] = recipient
        if reply_to:
            message["Reply-To"] = reply_to
        message["Subject"] = subject
        message["Date"] = format_datetime(now)
        message["Message-ID"] = f"<{draft_id}@{Address(addr_spec=settings.sender).domain}>"
        message.set_content(body)

        try:
            if transport == "preview":
                target = self.preview_path(draft_id)
                temporary = target.with_suffix(".tmp")
                temporary.write_bytes(message.as_bytes())
                temporary.replace(target)
                status = "saved_preview"
            else:
                self.send_smtp(message)
                status = "sent"
        except (smtplib.SMTPRecipientsRefused, smtplib.SMTPSenderRefused, smtplib.SMTPAuthenticationError):
            status = "delivery_failed"
        except (OSError, smtplib.SMTPException) as error:
            log.warning("Delivery %s stopped with %s", draft_id, type(error).__name__)
            status = "delivery_unknown" if transport == "smtp" else "delivery_failed"

        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE deliveries SET status = ? WHERE id = ?", (status, draft_id))
        return self.receipt(draft_id, status, now.isoformat())

    @staticmethod
    def receipt(draft_id: str, status: str, timestamp: str) -> dict:
        details = {
            "saved_preview": "The approved email was saved to the local preview outbox.",
            "sent": "The mail server accepted the approved report.",
            "delivery_failed": "Delivery failed. Check the email settings before creating another draft.",
            "delivery_unknown": "Delivery could not be verified. Check the recipient inbox before resending.",
        }
        return {"id": draft_id, "status": status, "created_at": timestamp, "detail": details[status]}

    def send_smtp(self, message: EmailMessage) -> None:
        settings = self.settings
        context = ssl.create_default_context()
        connect: Callable[..., smtplib.SMTP]
        if settings.smtp_security == "ssl":
            connect = lambda host, port: smtplib.SMTP_SSL(host, port, context=context, timeout=20)
        else:
            connect = lambda host, port: smtplib.SMTP(host, port, timeout=20)
        with connect(settings.smtp_host, settings.smtp_port) as smtp:
            if settings.smtp_security == "starttls":
                smtp.starttls(context=context)
            if settings.smtp_username:
                smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(message)
