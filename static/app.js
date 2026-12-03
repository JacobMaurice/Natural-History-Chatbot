const chat = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("q");
const send = document.getElementById("send");
const kInput = document.getElementById("k");
const statusEl = document.getElementById("status");
const tpl = document.getElementById("tpl-turn");
let busy = false;

// ---- status -------------------------------------------------------------
async function checkStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    if (!kInput.dataset.touched) kInput.value = s.top_k;
    if (!s.ollama) setStatus("bad", "Ollama not running", "Start Ollama (ollama serve), then reload.");
    else if (!s.model_available) setStatus("bad", `${s.model} not pulled`, `Run: ollama pull ${s.model}`);
    else setStatus("ok", s.model, "Local model ready");
  } catch { setStatus("bad", "server offline", "Is python app.py still running?"); }
}
function setStatus(cls, text, title) { statusEl.className = `status ${cls}`; statusEl.textContent = text; statusEl.title = title; }
kInput.addEventListener("change", () => (kInput.dataset.touched = "1"));
checkStatus();

// ---- rendering ----------------------------------------------------------
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function inline(s, nSources) {
  s = esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*(?!\*)/g, "$1<em>$2</em>");
  // [2] or [1, 3] -> clickable citation chips (only numbers that match a retrieved passage)
  return s.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (m, list) => {
    const nums = list.split(",").map((x) => parseInt(x, 10));
    if (!nums.every((n) => n >= 1 && n <= nSources)) return m;
    return nums.map((n) => `<button type="button" class="cite" data-n="${n}">${n}</button>`).join("");
  });
}

function blocks(text, nSources) {
  const out = [];
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const bullet = line.match(/^(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      if (!list) { list = []; out.push(list); }
      list.push(`<li>${inline(bullet[1], nSources)}</li>`);
      continue;
    }
    list = null;
    if (line) out.push(`<p>${inline(line.replace(/^#+\s*/, ""), nSources)}</p>`);
  }
  return out.map((b) => (Array.isArray(b) ? `<ul>${b.join("")}</ul>` : b)).join("");
}

// The prompt asks the model to put anything not in the passages under "Beyond the text:".
// Show that part visibly apart from the grounded answer.
function renderAnswer(text, nSources) {
  const m = text.match(/(?:^|\n)\s*(?:\*\*|#+\s*)?Beyond the text:?(?:\*\*)?:?\s*/i);
  if (!m) return blocks(text, nSources);
  const grounded = text.slice(0, m.index);
  const beyond = text.slice(m.index + m[0].length);
  return blocks(grounded, nSources) +
    `<div class="beyond"><div class="label">Beyond the text (not from the passages)</div>${blocks(beyond, nSources)}</div>`;
}

function renderSources(turn, sources) {
  const det = turn.querySelector(".sources");
  const ol = turn.querySelector(".source-list");
  turn.querySelector(".count").textContent = `(${sources.length})`;
  ol.innerHTML = sources.map((s) => {
    const part = s.total_parts > 1 ? ` · part ${s.part}/${s.total_parts}` : "";
    return `<li class="source" data-n="${s.n}">
      <button type="button" aria-expanded="false">
        <span class="num">[${s.n}]</span>
        <span class="ref"><b>Book ${s.book}, Chapter ${s.chapter}</b> · ${esc(s.title)}${part}</span>
        <span class="score" title="Similarity to your question">${s.score.toFixed(2)}</span>
      </button>
      <div class="passage">${esc(s.text)}</div>
    </li>`;
  }).join("");
  det.hidden = false;
}

chat.addEventListener("click", (e) => {
  const head = e.target.closest(".source > button");
  if (head) {
    const li = head.parentElement;
    li.classList.toggle("open");
    head.setAttribute("aria-expanded", li.classList.contains("open"));
    return;
  }
  const cite = e.target.closest(".cite");
  if (cite) {
    const turn = cite.closest(".turn");
    turn.querySelector(".sources").open = true;
    const li = turn.querySelector(`.source[data-n="${cite.dataset.n}"]`);
    li.classList.add("open");
    li.scrollIntoView({ behavior: "smooth", block: "center" });
    li.classList.add("flash");
    setTimeout(() => li.classList.remove("flash"), 1200);
  }
});

// ---- asking -------------------------------------------------------------
async function ask(question) {
  if (busy) return;
  busy = true; send.disabled = true;
  document.getElementById("empty")?.remove();

  const turn = tpl.content.firstElementChild.cloneNode(true);
  turn.querySelector(".question").textContent = question;
  const body = turn.querySelector(".body");
  chat.appendChild(turn);
  turn.scrollIntoView({ behavior: "smooth", block: "start" });

  let text = "", nSources = 0;
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, k: parseInt(kInput.value, 10) || 5 }),
    });
    if (!res.ok) throw new Error(`Server returned ${res.status}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 1);
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.type === "sources") {
          nSources = ev.sources.length;
          renderSources(turn, ev.sources);
          body.innerHTML = `<span class="thinking">Consulting ${nSources} passages…</span>`;
        } else if (ev.type === "token") {
          text += ev.text;
          body.innerHTML = renderAnswer(text, nSources);
        } else if (ev.type === "error") {
          body.innerHTML = renderAnswer(text, nSources) + `<div class="error">${esc(ev.message)}</div>`;
          checkStatus();
        }
      }
    }
  } catch (err) {
    body.innerHTML = `<div class="error">${esc(String(err.message || err))}</div>`;
  } finally {
    busy = false; send.disabled = false; input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  input.value = ""; autosize();
  ask(q);
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
function autosize() { input.style.height = "auto"; input.style.height = input.scrollHeight + "px"; }
input.addEventListener("input", autosize);
document.querySelectorAll(".suggestions button").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
