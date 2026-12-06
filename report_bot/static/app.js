const get = (id) => document.getElementById(id);
const draftKey = "darija-reports-draft";
const browserDraftKey = "darija-reports-browser-draft";
let settings;
let current;
let busy = false;

async function request(url, data) {
  const res = await fetch(url, data === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const message = typeof body.detail === "string" ? body.detail :
      body.detail?.[0]?.msg || "The request failed. Please try again.";
    throw new Error(message);
  }
  return res.json();
}

function feedback(text = "", error = false) {
  get("feedback").textContent = text;
  get("feedback").classList.toggle("error", error);
  get("feedback").hidden = !text;
}

function updateButtons() {
  get("translate-button").disabled = busy || !settings?.model_ready || !get("source").value.trim();
  get("use-example").disabled = busy || !settings?.model_ready;
  get("approve").disabled = busy || !get("draft").value.trim();
  get("discard").disabled = busy;
}

function setStep(index, finished = false) {
  document.querySelectorAll("[data-step]").forEach((item) => {
    const step = Number(item.dataset.step);
    item.classList.toggle("complete", step < index || (finished && step === index));
    if (step === index && !finished) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
}

function mailLink(draft) {
  const recipient = encodeURIComponent(draft.recipient).replace(/%40/g, "@");
  const subject = encodeURIComponent(draft.subject || "Work update");
  const body = encodeURIComponent(draft.draft.replace(/\r\n|\r|\n/g, "\r\n"));
  return `mailto:${recipient}?subject=${subject}&body=${body}`;
}

function showDraft(draft) {
  current = draft;
  if (settings.browser_drafts) {
    sessionStorage.setItem(browserDraftKey, JSON.stringify(draft));
  } else {
    localStorage.setItem(draftKey, draft.id);
  }
  get("compose").hidden = true;
  get("conversation").hidden = false;
  get("original").textContent = draft.original;
  get("draft").value = draft.draft;
  get("draft-recipient").textContent = draft.recipient;
  get("recipient").value = draft.recipient;
  get("signature-email").value = draft.signature_email || "";
  get("draft-subject").textContent = draft.subject || "Work update";
  const reviewing = draft.status === "awaiting_review";
  const canOpen = ["ready_to_open", "approved", "saved_preview", "delivery_failed"].includes(draft.status);
  const completed = draft.status === "sent";
  get("draft").readOnly = !reviewing;
  get("review-actions").hidden = !reviewing;
  get("draft-subtitle").textContent = reviewing ? "Edit the translation before confirming." : "Reviewed report";

  const labels = {
    sent: "Previously sent",
    discarded: "Draft discarded",
    delivery_unknown: "Delivery status unverified",
  };
  get("receipt").hidden = !canOpen && !(draft.status in labels);
  get("receipt-title").textContent = canOpen ? "Email draft ready" : labels[draft.status] || "";
  get("receipt-detail").textContent = canOpen ? "Open the draft and send it from your mail app." : "";
  get("open-mail").hidden = !canOpen;
  if (canOpen) get("open-mail").href = mailLink(draft);
  else get("open-mail").removeAttribute("href");
  setStep(reviewing || draft.status === "discarded" ? 1 : 2, completed);
  updateButtons();
}

get("source").addEventListener("input", () => {
  get("source-count").textContent = `${get("source").value.length} / 1500`;
  updateButtons();
});
get("draft").addEventListener("input", updateButtons);
get("use-example").addEventListener("click", () => {
  get("source").value = settings.example;
  get("source").dispatchEvent(new Event("input"));
  get("source").focus();
});

get("translate-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  busy = true;
  updateButtons();
  feedback("Translating your update…");
  try {
    showDraft(await request("/api/drafts", {
      text: get("source").value,
      signature_email: get("signature-email").value,
      recipient: get("recipient").value,
    }));
    feedback();
    get("draft").focus();
  } catch (error) {
    feedback(error.message, true);
  } finally {
    busy = false;
    updateButtons();
  }
});

async function review(action) {
  if (busy || !current) return;
  busy = true;
  updateButtons();
  feedback(action === "approve" ? "Confirming draft…" : "Discarding draft…");
  try {
    const text = get("draft").value;
    if (settings.browser_drafts) {
      if (action === "approve" && !text.trim()) throw new Error("Enter an English draft before confirming.");
      showDraft(action === "approve" ?
        { ...current, draft: text, status: "ready_to_open" } :
        { ...current, status: "discarded" });
    } else {
      showDraft(await request(`/api/drafts/${current.id}/review`, { action, draft: text }));
    }
    feedback();
    get(action === "approve" ? "open-mail" : "new-update").focus();
  } catch (error) {
    feedback(error.message, true);
  } finally {
    busy = false;
    updateButtons();
  }
}

get("review-form").addEventListener("submit", (event) => {
  event.preventDefault();
  review("approve");
});
get("discard").addEventListener("click", () => review("discard"));
get("new-update").addEventListener("click", () => {
  current = null;
  if (settings.browser_drafts) sessionStorage.removeItem(browserDraftKey);
  else localStorage.removeItem(draftKey);
  get("source").value = "";
  get("source").dispatchEvent(new Event("input"));
  get("conversation").hidden = true;
  get("compose").hidden = false;
  setStep(0);
  feedback();
  get("source").focus();
});

(async function start() {
  try {
    settings = await request("/api/settings");
    if (!settings.model_ready) feedback(settings.model_setup, true);
    if (settings.browser_drafts) {
      const saved = sessionStorage.getItem(browserDraftKey);
      if (saved) {
        try {
          showDraft(JSON.parse(saved));
        } catch {
          sessionStorage.removeItem(browserDraftKey);
        }
      }
    } else {
      const id = localStorage.getItem(draftKey);
      if (!id) return;
      try {
        showDraft(await request(`/api/drafts/${id}`));
      } catch {
        localStorage.removeItem(draftKey);
      }
    }
  } catch (error) {
    feedback(error.message, true);
  } finally {
    updateButtons();
  }
})();
