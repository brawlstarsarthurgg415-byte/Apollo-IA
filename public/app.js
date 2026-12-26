const $ = (selector) => document.querySelector(selector);
const STORAGE_KEY = "apollo-ia-history-v1";
const MAX_THREADS = 40;
const MAX_STORED_MESSAGES = 80;

let threads = loadThreads();
let activeThreadId = threads[0]?.id || null;
let busy = false;

function loadThreads() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((item) => item && typeof item.id === "string" && Array.isArray(item.messages))
      .slice(0, MAX_THREADS)
      .map((item) => ({
        id: item.id,
        title: typeof item.title === "string" ? item.title.slice(0, 80) : "Conversa",
        updatedAt: Number(item.updatedAt) || Date.now(),
        messages: item.messages.slice(-MAX_STORED_MESSAGES).filter((message) =>
          message && ["user", "assistant"].includes(message.role) && typeof message.content === "string"
        )
      }));
  } catch {
    return [];
  }
}

function saveThreads() {
  try {
    threads.sort((a, b) => b.updatedAt - a.updatedAt);
    threads = threads.slice(0, MAX_THREADS);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(threads));
  } catch {
    showToast("Não foi possível salvar o histórico neste navegador.");
  }
}

function currentThread() {
  return threads.find((thread) => thread.id === activeThreadId) || null;
}

function createThread() {
  const thread = { id: crypto.randomUUID(), title: "Nova conversa", updatedAt: Date.now(), messages: [] };
  threads.unshift(thread);
  activeThreadId = thread.id;
  saveThreads();
  renderAll();
  $("#message-input").focus();
  return thread;
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.remove("show"), 3200);
}

async function api(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    credentials: "same-origin"
  });
  let data = {};
  try { data = await response.json(); } catch { data = {}; }
  if (response.status === 401) {
    showLogin("Sua sessão terminou. Entre novamente.");
    throw new Error(data.error || "Sessão expirada.");
  }
  if (!response.ok) throw new Error(data.error || "Não foi possível concluir a solicitação.");
  return data;
}

function showLogin(message = "") {
  $("#app-shell").classList.add("hidden");
  $("#login-screen").classList.remove("hidden");
  $("#login-error").textContent = message;
  $("#access-password").value = "";
  $("#access-password").focus();
}

function showApp(model) {
  $("#login-screen").classList.add("hidden");
  $("#app-shell").classList.remove("hidden");
  $("#model-label").textContent = model || "Modelo configurado no servidor";
  renderAll();
}

function addMessage(role, content, source = null) {
  let thread = currentThread();
  if (!thread) thread = createThread();
  thread.messages.push({ role, content, source, createdAt: Date.now() });
  if (role === "user" && (thread.title === "Nova conversa" || !thread.title)) {
    thread.title = content.replace(/\s+/g, " ").slice(0, 48) || "Conversa";
  }
  thread.updatedAt = Date.now();
  saveThreads();
  renderAll();
  return thread;
}

function appendRichText(container, content) {
  const pieces = String(content).split(/(```[\s\S]*?```)/g);
  for (const piece of pieces) {
    if (!piece) continue;
    if (piece.startsWith("```") && piece.endsWith("```")) {
      const code = piece.replace(/^```[^\n]*\n?/, "").replace(/\n?```$/, "");
      const pre = document.createElement("pre");
      const codeNode = document.createElement("code");
      codeNode.textContent = code;
      pre.append(codeNode);
      container.append(pre);
    } else {
      const paragraph = document.createElement("p");
      paragraph.textContent = piece;
      container.append(paragraph);
    }
  }
}

function renderMessages() {
  const thread = currentThread();
  const welcome = $("#welcome");
  const messagePanel = $("#messages");
  messagePanel.replaceChildren();
  if (!thread || thread.messages.length === 0) {
    welcome.classList.remove("hidden");
    messagePanel.classList.add("hidden");
    return;
  }
  welcome.classList.add("hidden");
  messagePanel.classList.remove("hidden");

  for (const message of thread.messages) {
    const row = document.createElement("article");
    row.className = `message ${message.role}`;
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = message.role === "assistant" ? "A" : "V";
    avatar.setAttribute("aria-hidden", "true");

    const content = document.createElement("div");
    content.className = "message-content";
    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = message.role === "assistant" ? "APOLLO IA" : "VOCÊ";
    const text = document.createElement("div");
    text.className = "message-text";
    appendRichText(text, message.content);
    content.append(meta, text);

    if (message.source && typeof message.source.url === "string") {
      const link = document.createElement("a");
      link.className = "message-source";
      link.href = message.source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = `↗ Fonte: ${message.source.title || message.source.url}`;
      content.append(link);
    }
    row.append(avatar, content);
    messagePanel.append(row);
  }
  messagePanel.scrollTop = messagePanel.scrollHeight;
  requestAnimationFrame(() => window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" }));
}

function renderHistory() {
  const nav = $("#history-list");
  nav.replaceChildren();
  for (const thread of threads) {
    const row = document.createElement("div");
    row.className = "history-item" + (thread.id === activeThreadId ? " active" : "");
    const title = document.createElement("button");
    title.className = "history-title";
    title.type = "button";
    title.textContent = thread.title || "Conversa";
    title.title = thread.title || "Conversa";
    title.addEventListener("click", () => {
      activeThreadId = thread.id;
      $("#research-panel").classList.add("hidden");
      renderAll();
      $("#sidebar").classList.remove("open");
    });
    const remove = document.createElement("button");
    remove.className = "history-delete";
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Excluir conversa ${thread.title}`);
    remove.addEventListener("click", () => {
      threads = threads.filter((item) => item.id !== thread.id);
      if (activeThreadId === thread.id) activeThreadId = threads[0]?.id || null;
      saveThreads();
      renderAll();
    });
    row.append(title, remove);
    nav.append(row);
  }
}

function renderAll() {
  renderHistory();
  renderMessages();
}

function setBusy(value) {
  busy = value;
  $("#send-button").disabled = value;
  $("#message-input").disabled = value;
  $("#send-button").textContent = value ? "…" : "↑";
}

async function sendChat(text) {
  if (busy || !text.trim()) return;
  if (!currentThread()) createThread();
  addMessage("user", text.trim());
  setBusy(true);
  const pendingThreadId = activeThreadId;
  const pending = { role: "assistant", content: "Analisando a solicitação…", createdAt: Date.now(), pending: true };
  const thread = currentThread();
  thread.messages.push(pending);
  renderAll();

  try {
    const payload = await api("/api/chat", {
      messages: thread.messages.filter((item) => !item.pending).slice(-16).map(({ role, content }) => ({ role, content }))
    });
    const target = threads.find((item) => item.id === pendingThreadId);
    if (target) {
      const index = target.messages.findIndex((item) => item.pending);
      if (index >= 0) target.messages[index] = { role: "assistant", content: payload.answer, createdAt: Date.now() };
      target.updatedAt = Date.now();
      saveThreads();
    }
  } catch (error) {
    const target = threads.find((item) => item.id === pendingThreadId);
    if (target) {
      const index = target.messages.findIndex((item) => item.pending);
      if (index >= 0) target.messages[index] = { role: "assistant", content: `Não consegui concluir: ${error.message}`, createdAt: Date.now() };
      saveThreads();
    }
  } finally {
    setBusy(false);
    renderAll();
    $("#message-input").focus();
  }
}

async function sendResearch(url, question) {
  if (busy) return;
  if (!currentThread()) createThread();
  const prompt = question.trim() || "Resuma os pontos mais importantes desta página.";
  addMessage("user", `Leia esta página: ${url}\nPergunta: ${prompt}`);
  setBusy(true);
  $("#research-error").textContent = "";
  const pendingThreadId = activeThreadId;
  const thread = currentThread();
  thread.messages.push({ role: "assistant", content: "Lendo a página pública e verificando o conteúdo…", createdAt: Date.now(), pending: true });
  renderAll();

  try {
    const result = await api("/api/research", { url, question: prompt });
    const target = threads.find((item) => item.id === pendingThreadId);
    if (target) {
      const index = target.messages.findIndex((item) => item.pending);
      if (index >= 0) target.messages[index] = {
        role: "assistant",
        content: result.answer,
        source: result.source,
        createdAt: Date.now()
      };
      target.updatedAt = Date.now();
      saveThreads();
    }
    $("#research-panel").classList.add("hidden");
  } catch (error) {
    const target = threads.find((item) => item.id === pendingThreadId);
    if (target) {
      const index = target.messages.findIndex((item) => item.pending);
      if (index >= 0) target.messages[index] = {
        role: "assistant",
        content: `Não consegui ler esta página: ${error.message}`,
        createdAt: Date.now()
      };
      saveThreads();
    }
    $("#research-error").textContent = error.message;
  } finally {
    setBusy(false);
    renderAll();
  }
}

$("#login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("#login-error").textContent = "";
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  try {
    await api("/api/login", { password: $("#access-password").value });
    const health = await api("/api/health");
    showApp(health.model);
  } catch (error) {
    $("#login-error").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

$("#new-chat").addEventListener("click", () => {
  createThread();
  $("#research-panel").classList.add("hidden");
  $("#sidebar").classList.remove("open");
});
$("#clear-history").addEventListener("click", () => {
  if (!threads.length) return;
  if (!window.confirm("Apagar todas as conversas salvas neste navegador?")) return;
  threads = [];
  activeThreadId = null;
  saveThreads();
  renderAll();
});
$("#logout").addEventListener("click", async () => {
  try { await api("/api/logout", {}); } catch { /* A sessão também expira no servidor. */ }
  showLogin("Sessão encerrada.");
});
$("#chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $("#message-input");
  const value = input.value;
  if (!value.trim()) return;
  input.value = "";
  input.style.height = "auto";
  sendChat(value);
});
$("#message-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("#chat-form").requestSubmit();
  }
});
$("#message-input").addEventListener("input", (event) => {
  event.currentTarget.style.height = "auto";
  event.currentTarget.style.height = `${Math.min(event.currentTarget.scrollHeight, 180)}px`;
});
document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    $("#message-input").value = button.dataset.prompt;
    $("#message-input").focus();
  });
});
$("#research-toggle").addEventListener("click", () => {
  $("#research-panel").classList.toggle("hidden");
  if (!$("#research-panel").classList.contains("hidden")) $("#research-url").focus();
});
$("#close-research").addEventListener("click", () => $("#research-panel").classList.add("hidden"));
$("#research-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const url = $("#research-url").value.trim();
  const question = $("#research-question").value;
  sendResearch(url, question);
});
$("#open-sidebar").addEventListener("click", () => $("#sidebar").classList.add("open"));
$("#close-sidebar").addEventListener("click", () => $("#sidebar").classList.remove("open"));

(async function init() {
  try {
    const session = await api("/api/session");
    if (!session.authenticated) return showLogin();
    const health = await api("/api/health");
    showApp(health.model);
  } catch {
    showLogin("Não foi possível validar a sessão.");
  }
})();
