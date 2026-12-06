const get = (id) => document.getElementById(id);
const draftKey = "darija-reports-draft";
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

function showDraft(draft) {
  current = draft;
  localStorage.setItem(draftKey, draft.id);
  get("compose").hidden = true;
  get("conversation").hidden = false;
  get("original").textContent = draft.original;
  get("draft").value = draft.draft;
  get("draft-recipient").textContent = draft.recipient;
  get("draft-reply-to").textContent = draft.reply_to || "";
  get("draft-reply-row").hidden = !draft.reply_to;
  get("recipient").value = draft.recipient;
  get("reply-to").value = draft.reply_to || "";
  get("draft-subject").textContent = draft.subject || "Work update";
  const reviewing = draft.status === "awaiting_review";
  const approved = draft.status === "approved";
  const completed = ["sent", "saved_preview"].includes(draft.status);
  get("draft").readOnly = !reviewing;
  get("review-actions").hidden = !reviewing && !approved;
  get("discard").hidden = approved;
  get("draft-subtitle").textContent = reviewing ? "Edit the translation before confirming." :
    approved ? "Resume delivery for the approved draft." : "Reviewed report";
  get("approve").firstChild.textContent = approved ? "Resume delivery " :
    draft.transport === "preview" ? "Confirm & save preview " : "Confirm & send ";

  const labels = {
    sent: "Report sent",
    saved_preview: "Email preview saved",
    discarded: "Draft discarded",
    delivery_failed: "Delivery failed",
    delivery_unknown: "Delivery status unverified",
  };
  get("receipt").hidden = !(draft.status in labels);
  get("receipt").classList.toggle("warning", draft.status.startsWith("delivery_"));
  get("receipt-title").textContent = labels[draft.status] || "";
  get("receipt-detail").textContent = draft.receipt?.detail || "";
  get("download").hidden = draft.status !== "saved_preview";
  get("download").href = `/api/drafts/${draft.id}/preview`;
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
      reply_to: get("reply-to").value,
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
  feedback(action === "approve" ? "Processing the approved report…" : "Discarding draft…");
  try {
    showDraft(await request(`/api/drafts/${current.id}/review`, { action, draft: get("draft").value }));
    feedback();
    get("new-update").focus();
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
  localStorage.removeItem(draftKey);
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
    get("mode").textContent = settings.transport === "preview" ? "Preview mode" : "Email delivery";
    get("confirm-step").textContent = settings.transport === "preview" ? "Save an email preview" : "Send the approved email";
    if (!settings.model_ready) feedback("Configure the local Marian checkpoint to translate.", true);
    const id = localStorage.getItem(draftKey);
    if (id) {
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
