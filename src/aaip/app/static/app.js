/* AAIP Phase 6 — Persian RTL Streaming Chat & RAG Workspace Client
 * Zero external JS deps · Strictly XSS-safe Markdown renderer · Relative API URLs
 */
(() => {
  "use strict";

  const state = {
    activeSessionId: null,
    sessions: [],
    documents: [],
    isStreaming: false,
    abortController: null,
  };

  // DOM References
  const $ = (id) => document.getElementById(id);
  const el = {
    sidebar: $("sidebar"),
    sidebarBackdrop: $("sidebarBackdrop"),
    openSidebarBtn: $("openSidebarBtn"),
    closeSidebarBtn: $("closeSidebarBtn"),
    backendModeBadge: $("backendModeBadge"),
    newChatBtn: $("newChatBtn"),
    sessionList: $("sessionList"),
    ragDocList: $("ragDocList"),
    ragDocCountBadge: $("ragDocCountBadge"),
    statDocs: $("statDocs"),
    statChunks: $("statChunks"),
    ragDropZone: $("ragDropZone"),
    ragFileInput: $("ragFileInput"),
    pickFileBtn: $("pickFileBtn"),
    openPasteModalBtn: $("openPasteModalBtn"),
    pasteModal: $("pasteModal"),
    closePasteModalBtn: $("closePasteModalBtn"),
    cancelPasteBtn: $("cancelPasteBtn"),
    pasteRagForm: $("pasteRagForm"),
    pasteDocTitle: $("pasteDocTitle"),
    pasteDocBody: $("pasteDocBody"),
    activeSessionTitle: $("activeSessionTitle"),
    memoryStatusText: $("memoryStatusText"),
    toggleThinking: $("toggleThinking"),
    toggleRag: $("toggleRag"),
    ragHopsSelect: $("ragHopsSelect"),
    toggleWeb: $("toggleWeb"),
    toggleReconcile: $("toggleReconcile"),
    toggleCalc: $("toggleCalc"),
    epistemicModeSelect: $("epistemicModeSelect"),
    vaultCardCountBadge: $("vaultCardCountBadge"),
    vaultArchBits: $("vaultArchBits"),
    vaultTotalCards: $("vaultTotalCards"),
    vaultCategoryList: $("vaultCategoryList"),
    refreshVaultBtn: $("refreshVaultBtn"),
    runUnlockGateBtn: $("runUnlockGateBtn"),
    chatFeed: $("chatFeed"),
    welcomeCard: $("welcomeCard"),
    composerForm: $("composerForm"),
    messageInput: $("messageInput"),
    sendBtn: $("sendBtn"),
    stopBtn: $("stopBtn"),
    insertThinkCmd: $("insertThinkCmd"),
    insertDirectCmd: $("insertDirectCmd"),
    themeToggleBtn: $("themeToggleBtn"),
    themeIcon: $("themeIcon"),
    themeLabel: $("themeLabel"),
    toast: $("toast"),
  };

  // ==================== Helpers & Security ====================

  function toFaDigits(value) {
    const map = "۰۱۲۳۴۵۶۷۸۹";
    return String(value).replace(/\d/g, (d) => map[Number(d)]);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHttpUrl(rawUrl) {
    try {
      const parsed = new URL(String(rawUrl || ""));
      if (parsed.protocol === "https:" || parsed.protocol === "http:") {
        return parsed.href;
      }
    } catch (_) {
      /* ignore invalid URLs */
    }
    return null;
  }

  let toastTimer = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 3200);
  }

  // Strictly XSS-safe Persian/BiDi Markdown Renderer
  function renderSafeMarkdown(rawText) {
    if (!rawText) return "";
    const codeBlocks = [];
    const nonce = Math.random().toString(36).slice(2, 8);
    let text = String(rawText).replace(/\r\n/g, "\n");

    // Extract fenced code blocks before escaping so we wrap them in LTR blocks
    text = text.replace(/```([a-zA-Z0-9_-]*)[ \t]*\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "code", code });
      return `AAIPCB_${nonce}_${idx}_END`;
    });

    // Escape ALL HTML first
    let html = escapeHtml(text);

    // Inline code (LTR isolated)
    html = html.replace(/`([^`\n]+)`/g, (_, inner) => `<code>${inner}</code>`);

    // Citation pills [RAG-1] and [WEB-1]
    html = html.replace(/\[(RAG-\d+)\]/g, '<span class="cite-pill cite-rag">$1</span>');
    html = html.replace(/\[(WEB-\d+)\]/g, '<span class="cite-pill cite-web">$1</span>');

    // Bold & italic
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,؛،!؟]|$)/g, "$1<em>$2</em>");

    // Block-level conversion line-by-line
    const lines = html.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    const sentinelLineRe = new RegExp(`^AAIPCB_${nonce}_\\d+_END$`);
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeLists();
        continue;
      }
      if (sentinelLineRe.test(trimmed)) {
        closeLists();
        out.push(trimmed);
        continue;
      }
      const h3 = trimmed.match(/^###\s+(.+)$/);
      if (h3) { closeLists(); out.push(`<h3>${h3[1]}</h3>`); continue; }
      const h2 = trimmed.match(/^##\s+(.+)$/);
      if (h2) { closeLists(); out.push(`<h2>${h2[1]}</h2>`); continue; }
      const h1 = trimmed.match(/^#\s+(.+)$/);
      if (h1) { closeLists(); out.push(`<h2>${h1[1]}</h2>`); continue; }

      const ul = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ul) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${ul[1]}</li>`);
        continue;
      }
      const ol = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (ol) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${ol[1]}</li>`);
        continue;
      }
      closeLists();
      out.push(`<p>${trimmed}</p>`);
    }
    closeLists();

    let joined = out.join("\n");
    const sentinelReplaceRe = new RegExp(`AAIPCB_${nonce}_(\\d+)_END`, "g");
    joined = joined.replace(sentinelReplaceRe, (_, idxStr) => {
      const blk = codeBlocks[Number(idxStr)];
      if (!blk) return "";
      return (
        `<div class="code-block-wrap">` +
        `<div class="code-block-head"><span>${escapeHtml(blk.lang)}</span>` +
        `<button type="button" class="code-copy-btn" data-copy-idx="${idxStr}">کپی</button></div>` +
        `<pre><code>${escapeHtml(blk.code)}</code></pre></div>`
      );
    });
    return joined;
  }

  // ==================== Preferences & Theme ====================

  function loadPreferences() {
    try {
      const saved = JSON.parse(localStorage.getItem("aaip_prefs_v1") || "{}");
      if (typeof saved.thinking === "boolean") el.toggleThinking.checked = saved.thinking;
      if (typeof saved.rag === "boolean") el.toggleRag.checked = saved.rag;
      if (typeof saved.web === "boolean") el.toggleWeb.checked = saved.web;
      if (typeof saved.reconcile === "boolean") el.toggleReconcile.checked = saved.reconcile;
      if (typeof saved.calc === "boolean") el.toggleCalc.checked = saved.calc;
      if (saved.hops) el.ragHopsSelect.value = String(saved.hops);
      if (saved.theme === "light" || saved.theme === "dark") {
        applyTheme(saved.theme);
      }
    } catch (_) { /* ignore storage restrictions */ }
  }

  function savePreferences() {
    try {
      const theme = document.documentElement.getAttribute("data-theme") || "dark";
      localStorage.setItem(
        "aaip_prefs_v1",
        JSON.stringify({
          thinking: el.toggleThinking.checked,
          rag: el.toggleRag.checked,
          web: el.toggleWeb.checked,
          reconcile: el.toggleReconcile.checked,
          calc: el.toggleCalc.checked,
          hops: Number(el.ragHopsSelect.value),
          theme,
        })
      );
    } catch (_) { /* ignore */ }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    if (theme === "light") {
      el.themeIcon.textContent = "🌙";
      el.themeLabel.textContent = "پوسته تاریک";
    } else {
      el.themeIcon.textContent = "☀️";
      el.themeLabel.textContent = "پوسته روشن";
    }
  }

  // ==================== API Calls (Relative URLs Only!) ====================

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg =
        (data && data.detail && (data.detail.message || data.detail)) ||
        `خطای سرور (${resp.status})`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  async function refreshHealth() {
    try {
      const h = await apiJson("/api/health");
      const modeMap = {
        orchestrated: "آنلاین · ارکستراتور ابزارها",
        openai_compatible: "آنلاین · مدل ابری متصل",
        huggingface: "آنلاین · AAIP-Qwen2.5",
        gguf: "آنلاین · AAIP GGUF CPU",
      };
      el.backendModeBadge.textContent = modeMap[h.backend_mode] || `آنلاین · ${h.backend_mode}`;
    } catch (_) {
      el.backendModeBadge.textContent = "خطای اتصال به سرور";
    }
  }

  async function refreshSessions() {
    const data = await apiJson("/api/sessions");
    state.sessions = data.sessions || [];
    renderSessionList();
  }

  async function refreshDocuments() {
    const data = await apiJson("/api/rag/documents");
    state.documents = data.documents || [];
    const stats = data.stats || { num_documents: 0, num_chunks: 0 };
    el.ragDocCountBadge.textContent = toFaDigits(stats.num_documents || 0);
    el.statDocs.textContent = toFaDigits(stats.num_documents || 0);
    el.statChunks.textContent = toFaDigits(stats.num_chunks || 0);
    renderDocumentList();
  }

  function renderSessionList() {
    if (!state.sessions.length) {
      el.sessionList.innerHTML = '<div class="empty-hint">هنوز گفتگویی ثبت نشده است.</div>';
      return;
    }
    el.sessionList.innerHTML = "";
    for (const s of state.sessions) {
      const item = document.createElement("div");
      item.className = "session-item" + (s.session_id === state.activeSessionId ? " active" : "");

      const info = document.createElement("div");
      info.className = "session-info";
      info.innerHTML =
        `<div class="session-name">${escapeHtml(s.title || "گفتگوی جدید AAIP")}</div>` +
        `<div class="session-meta">${toFaDigits(s.num_turns || 0)} نوبت</div>`;
      info.addEventListener("click", () => loadSession(s.session_id));

      const delBtn = document.createElement("button");
      delBtn.className = "session-del-btn";
      delBtn.type = "button";
      delBtn.title = "حذف گفتگو";
      delBtn.textContent = "🗑";
      delBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await deleteSession(s.session_id);
      });

      item.appendChild(info);
      item.appendChild(delBtn);
      el.sessionList.appendChild(item);
    }
  }

  function renderDocumentList() {
    if (!state.documents.length) {
      el.ragDocList.innerHTML = '<div class="empty-hint">سندی در پایگاه دانش بارگذاری نشده است.</div>';
      return;
    }
    el.ragDocList.innerHTML = "";
    for (const doc of state.documents) {
      const item = document.createElement("div");
      item.className = "rag-doc-item";

      const info = document.createElement("div");
      const kb = Math.max(1, Math.round((doc.size_bytes || 0) / 1024));
      info.innerHTML =
        `<div class="rag-doc-title">${escapeHtml(doc.title || doc.original_filename)}</div>` +
        `<div class="rag-doc-meta">${escapeHtml(doc.doc_type.toUpperCase())} · ${toFaDigits(doc.num_chunks)} قطعه · ${toFaDigits(kb)} KB</div>`;

      const delBtn = document.createElement("button");
      delBtn.className = "doc-del-btn";
      delBtn.type = "button";
      delBtn.title = "حذف سند از RAG";
      delBtn.textContent = "✕";
      delBtn.addEventListener("click", async () => {
        try {
          await apiJson(`/api/rag/documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
          showToast("سند حذف و نمایه RAG بازسازی شد.");
          await refreshDocuments();
        } catch (err) {
          showToast(err.message);
        }
      });

      item.appendChild(info);
      item.appendChild(delBtn);
      el.ragDocList.appendChild(item);
    }
  }

  // ==================== Rendering Chat Turns & Rich Evidence Cards ====================

  function scrollToBottom() {
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
  }

  function appendUserBubble(text) {
    el.welcomeCard.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble-user";
    bubble.textContent = text;
    row.appendChild(bubble);
    el.chatFeed.appendChild(row);
    scrollToBottom();
  }

  function createAssistantCard() {
    el.welcomeCard.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const card = document.createElement("article");
    card.className = "msg-card-assistant";

    const head = document.createElement("div");
    head.className = "assistant-head";
    head.innerHTML = `<span class="assistant-label">✦ دستیار AAIP</span><span class="turn-meta"></span>`;

    const toolStrip = document.createElement("div");
    toolStrip.className = "tool-strip hidden";

    const thinkDrawer = document.createElement("details");
    thinkDrawer.className = "think-drawer hidden";
    thinkDrawer.innerHTML =
      `<summary><span class="think-pulse"></span><span class="think-label">در حال تفکر عمیق…</span></summary>` +
      `<div class="think-content"></div>`;

    const answerProse = document.createElement("div");
    answerProse.className = "answer-prose";

    const evidenceStack = document.createElement("div");
    evidenceStack.className = "evidence-stack";

    card.append(head, toolStrip, thinkDrawer, answerProse, evidenceStack);
    row.appendChild(card);
    el.chatFeed.appendChild(row);
    scrollToBottom();

    const toolPills = new Map();
    let thinkingBuffer = "";
    let answerBuffer = "";

    const api = {
      setMeta(text) {
        head.querySelector(".turn-meta").textContent = text;
      },
      upsertTool(data) {
        toolStrip.classList.remove("hidden");
        const key = data.call_id || `${data.tool}_${toolPills.size}`;
        let pill = toolPills.get(key);
        if (!pill) {
          pill = document.createElement("span");
          pill.className = "tool-pill";
          toolPills.set(key, pill);
          toolStrip.appendChild(pill);
        }
        const toolLabels = {
          rag_search: "📚 RAG عمیق",
          web_search: "🌐 جستجوی وب",
          reconcile_facts: "⚖️ تطبیق اطلاعات",
          calculate: "🧮 ماشین‌حساب",
        };
        const label = toolLabels[data.tool] || data.tool;
        pill.className = `tool-pill ${data.status || "running"}`;
        const dur = data.duration_ms != null ? ` · ${toFaDigits(Math.round(data.duration_ms))}ms` : "";
        const sum = data.summary ? ` — ${data.summary}` : " (در حال اجرا…)";
        pill.textContent = `${label}${sum}${dur}`;
        scrollToBottom();
      },
      appendThinking(delta, done) {
        thinkDrawer.classList.remove("hidden");
        if (delta) {
          thinkingBuffer += delta;
          thinkDrawer.querySelector(".think-content").textContent = thinkingBuffer;
        }
        if (done) {
          const pulse = thinkDrawer.querySelector(".think-pulse");
          if (pulse) pulse.classList.add("hidden");
          thinkDrawer.querySelector(".think-label").textContent = "🧠 فرآیند تفکر عمیق (برای مشاهده کلیک کنید)";
        }
        scrollToBottom();
      },
      appendAnswer(delta) {
        if (delta) {
          answerBuffer += delta;
          answerProse.innerHTML = renderSafeMarkdown(answerBuffer);
          wireCopyButtons(answerProse);
          scrollToBottom();
        }
      },
      renderCalculation(calc) {
        if (!calc || calc.status !== "ok") return;
        const box = document.createElement("div");
        box.className = "calc-card";
        box.innerHTML =
          `<div><strong>🧮 نتیجه ماشین‌حساب امن</strong><div class="calc-expr">${escapeHtml(calc.expression)}</div></div>` +
          `<div class="calc-res">= ${escapeHtml(calc.result)}</div>`;
        evidenceStack.appendChild(box);
        scrollToBottom();
      },
      renderReconciliation(rec) {
        if (!rec || rec.status === "error") return;
        const statusCls =
          rec.status === "consistent"
            ? "consistent"
            : rec.status === "consistent_with_nuance"
            ? "nuance"
            : rec.verdict === "api_deprecated_removed" || rec.verdict === "direct_contradiction"
            ? "severe"
            : "conflict";

        const box = document.createElement("div");
        box.className = `reconcile-card ${statusCls}`;
        const ragDates = ((rec.temporal_comparison || {}).rag_dates || []).join("، ");
        const webDates = ((rec.temporal_comparison || {}).web_dates || []).join("، ");
        const datesLine =
          ragDates || webDates
            ? `<div style="margin-top:4px;font-size:0.76rem;opacity:0.9;">تاریخ RAG: <span dir="ltr">${escapeHtml(ragDates || "—")}</span> · تاریخ وب: <span dir="ltr">${escapeHtml(webDates || "—")}</span></div>`
            : "";

        box.innerHTML =
          `<div class="reconcile-head"><span>⚖️ گزارش تطبیق اطلاعات</span><span class="verdict-badge">${escapeHtml(rec.verdict || rec.status)}</span></div>` +
          `<div>${escapeHtml(rec.summary || "")}</div>` +
          datesLine;
        evidenceStack.appendChild(box);
        scrollToBottom();
      },
      renderRagSources(rag) {
        const hits = (rag && rag.hits) || [];
        if (!hits.length) return;
        const details = document.createElement("details");
        details.className = "sources-details";
        details.innerHTML = `<summary>📚 منابع اسناد داخلی RAG (${toFaDigits(hits.length)} قطعه · ${toFaDigits(rag.hops_executed || 1)} گام)</summary>`;
        const grid = document.createElement("div");
        grid.className = "sources-grid";
        for (const h of hits) {
          const item = document.createElement("div");
          item.className = "source-item";
          item.innerHTML =
            `<div class="source-item-head"><span class="cite-pill cite-rag">${escapeHtml(h.id)}</span>` +
            `<span class="rag-doc-meta">گام ${toFaDigits(h.hop || 1)} · امتیاز ${escapeHtml(h.score)}</span></div>` +
            `<strong>${escapeHtml(h.source || "")}${h.heading ? " — " + escapeHtml(h.heading) : ""}</strong>` +
            `<div class="source-snippet">${escapeHtml(String(h.text || "").slice(0, 260))}</div>`;
          grid.appendChild(item);
        }
        details.appendChild(grid);
        evidenceStack.appendChild(details);
        scrollToBottom();
      },
      renderWebSources(web) {
        const results = (web && web.results) || [];
        if (!results.length) return;
        const details = document.createElement("details");
        details.className = "sources-details";
        const engines = (web.engines_queried || []).join(", ");
        details.innerHTML = `<summary>🌐 منابع جستجوی وب (${toFaDigits(results.length)} نتیجه · <span dir="ltr">${escapeHtml(engines)}</span>)</summary>`;
        const grid = document.createElement("div");
        grid.className = "sources-grid";
        for (const w of results) {
          const item = document.createElement("div");
          item.className = "source-item";
          const href = safeHttpUrl(w.url);
          const titleHtml = href
            ? `<a class="source-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(w.title || w.url)}</a>`
            : `<strong>${escapeHtml(w.title || "")}</strong>`;
          item.innerHTML =
            `<div class="source-item-head"><span class="cite-pill cite-web">${escapeHtml(w.id)}</span>` +
            `<span class="rag-doc-meta" dir="ltr">${escapeHtml(w.domain || "")}</span></div>` +
            titleHtml +
            `<div class="source-snippet">${escapeHtml(String(w.snippet || "").slice(0, 240))}</div>`;
          grid.appendChild(item);
        }
        details.appendChild(grid);
        evidenceStack.appendChild(details);
        scrollToBottom();
      },
    };
    return api;
  }

  function wireCopyButtons(container) {
    for (const btn of container.querySelectorAll(".code-copy-btn")) {
      if (btn.dataset.wired) continue;
      btn.dataset.wired = "1";
      btn.addEventListener("click", async () => {
        const pre = btn.closest(".code-block-wrap")?.querySelector("pre");
        if (!pre) return;
        try {
          await navigator.clipboard.writeText(pre.textContent || "");
          btn.textContent = "کپی شد ✓";
          setTimeout(() => (btn.textContent = "کپی"), 1500);
        } catch (_) {
          showToast("کپی در کلیپ‌بورد پشتیبانی نشد.");
        }
      });
    }
  }

  // ==================== Session Management ====================

  async function startNewChat() {
    state.activeSessionId = null;
    el.activeSessionTitle.textContent = "گفتگوی جدید AAIP";
    el.memoryStatusText.textContent = "حافظه چندنوبتی آماده";
    clearChatFeed();
    renderSessionList();
    closeMobileSidebar();
    el.messageInput.focus();
  }

  function clearChatFeed() {
    for (const child of Array.from(el.chatFeed.children)) {
      if (child !== el.welcomeCard) child.remove();
    }
    el.welcomeCard.classList.remove("hidden");
  }

  async function loadSession(sessionId) {
    try {
      const data = await apiJson(`/api/sessions/${encodeURIComponent(sessionId)}`);
      const sess = data.session;
      state.activeSessionId = sess.session_id;
      el.activeSessionTitle.textContent = sess.title || "گفتگوی AAIP";

      clearChatFeed();
      if (sess.turns && sess.turns.length) {
        el.welcomeCard.classList.add("hidden");
        for (const t of sess.turns) {
          appendUserBubble(t.user_text);
          const card = createAssistantCard();
          const meta = t.metadata || {};
          if (Array.isArray(meta.tool_calls)) {
            for (const tc of meta.tool_calls) card.upsertTool(tc);
          }
          if (t.assistant_thinking) {
            card.appendThinking(t.assistant_thinking, true);
          }
          card.appendAnswer(t.assistant_answer);
          if (meta.calculation) card.renderCalculation(meta.calculation);
          if (meta.reconciliation) card.renderReconciliation(meta.reconciliation);
          if (meta.rag_sources) card.renderRagSources(meta.rag_sources);
          if (meta.web_sources) card.renderWebSources(meta.web_sources);
          card.setMeta(`نوبت ${toFaDigits(t.turn_id)}`);
        }
        const lastMeta = sess.turns[sess.turns.length - 1].metadata || {};
        updateMemoryIndicator(lastMeta.estimated_prompt_tokens, Boolean(sess.memory_summary));
      }
      renderSessionList();
      closeMobileSidebar();
    } catch (err) {
      showToast(err.message);
    }
  }

  async function deleteSession(sessionId) {
    try {
      await apiJson(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
      if (state.activeSessionId === sessionId) {
        await startNewChat();
      }
      await refreshSessions();
      showToast("گفتگو حذف شد.");
    } catch (err) {
      showToast(err.message);
    }
  }

  function updateMemoryIndicator(tokens, hasSummary) {
    const tokText = tokens ? `~${toFaDigits(tokens)} توکن کانتکست` : "حافظه چندنوبتی فعال";
    el.memoryStatusText.textContent = hasSummary ? `${tokText} · خلاصه‌سازی چرخشی فعال` : tokText;
  }

  // ==================== Streaming Chat (POST + SSE ReadableStream) ====================

  function setStreamingUi(streaming) {
    state.isStreaming = streaming;
    el.sendBtn.disabled = streaming;
    el.stopBtn.classList.toggle("hidden", !streaming);
  }

  async function sendMessage(rawText) {
    const text = (rawText || "").trim();
    if (!text || state.isStreaming) return;

    appendUserBubble(text);
    const card = createAssistantCard();
    setStreamingUi(true);
    state.abortController = new AbortController();

    const engineMode = el.epistemicModeSelect ? el.epistemicModeSelect.value : "standard";
    let endpoint = "/api/chat/stream";
    let payload = {
      session_id: state.activeSessionId,
      message: text,
      mode: el.toggleThinking.checked ? "auto" : "direct",
      enable_thinking: el.toggleThinking.checked,
      enable_rag: el.toggleRag.checked,
      enable_web: el.toggleWeb.checked,
      enable_reconcile: el.toggleReconcile.checked,
      enable_calculator: el.toggleCalc.checked,
      rag_hops: Number(el.ragHopsSelect.value) || 2,
    };

    if (engineMode === "epistemic_default" || engineMode === "epistemic_disagreement") {
      endpoint = "/api/epistemic/chat/stream";
      payload = {
        session_id: state.activeSessionId,
        message: text,
        mode: engineMode === "epistemic_disagreement" ? "disagreement" : "default",
        max_steps: 15,
      };
    } else if (engineMode === "binary_discovery") {
      endpoint = "/api/epistemic/discover/stream";
      payload = {
        proposition: text,
        category_slug: "general/epistemic_discovery",
        max_rounds: 3,
      };
    }

    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortController.signal,
      });

      if (!resp.ok || !resp.body) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.detail || `خطای ارتباط با سرور (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let currentEvent = "message";

      const dispatchSseBlock = (block) => {
        let evName = "message";
        const dataLines = [];
        for (const rawLine of block.split("\n")) {
          const line = rawLine.replace(/\r$/, "");
          if (!line || line.startsWith(":")) continue;
          if (line.startsWith("event:")) {
            evName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trimStart());
          }
        }
        if (!dataLines.length) return;
        let data = {};
        try {
          data = JSON.parse(dataLines.join("\n"));
        } catch (_) {
          return;
        }
        currentEvent = evName;
        handleSseEvent(currentEvent, data, card);
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || "";
        for (const block of parts) {
          if (block.trim()) dispatchSseBlock(block);
        }
      }
      if (buffer.trim()) dispatchSseBlock(buffer);
    } catch (err) {
      if (err.name === "AbortError") {
        card.setMeta("توقف توسط کاربر");
      } else {
        card.appendAnswer(`**خطا:** ${err.message}`);
        showToast(err.message);
      }
    } finally {
      setStreamingUi(false);
      state.abortController = null;
      await refreshSessions();
    }
  }

  function handleSseEvent(eventName, data, card) {
    switch (eventName) {
      case "session":
        state.activeSessionId = data.session_id;
        el.activeSessionTitle.textContent = data.title || el.activeSessionTitle.textContent;
        updateMemoryIndicator(data.estimated_prompt_tokens, data.context_was_summarized);
        card.setMeta(`نوبت ${toFaDigits(data.turn_id || 1)}`);
        break;
      case "thinking":
        card.appendThinking(data.delta || "", Boolean(data.done));
        break;
      case "tool_call":
        card.upsertTool(data);
        break;
      case "calculation":
        card.renderCalculation(data);
        break;
      case "reconciliation":
        card.renderReconciliation(data);
        break;
      case "rag_sources":
        card.renderRagSources(data);
        break;
      case "web_sources":
        card.renderWebSources(data);
        break;
      case "answer":
        card.appendAnswer(data.delta || "");
        break;
      case "ask_user": {
        const opts = Array.isArray(data.options)
          ? "\n" + data.options.map((o, idx) => `${toFaDigits(idx + 1)}. ${o}`).join("\n")
          : "";
        card.appendAnswer(`\n**نیاز به انتخاب شما:** ${data.question || ""}${opts}`);
        break;
      }
      case "discovery_start":
        card.setMeta(data.dry_run ? "کشف دوقلو (حالت آزمایشی فاز ۸)" : "کشف دوقلو (زنده فاز ۹)");
        card.appendThinking(`شروع کشف دوقلو برای: ${data.proposition || ""}\n`, false);
        break;
      case "discovery_mirror_start":
        card.appendThinking(`دور ${toFaDigits(data.round || 1)} — اجرای ${data.role === "mirror_2_antithesis" ? "آینه ۲ (منتقد DoRA)" : "آینه ۱ (تز)"}\n`, false);
        break;
      case "discovery_mirror_done":
        card.appendThinking(`پایان ${data.role || ""}${data.conceded ? " (پذیرش صادقانه)" : ""}\n`, false);
        break;
      case "discovery_done": {
        card.appendThinking("جمع‌بندی داور جابه‌جا-میانگین‌گیر و فیلتر ارزش معرفتی تکمیل شد.\n", true);
        const arb = data.arbiter_summary || {};
        const cacheBadge = data.cache_hit ? "⚡ پاسخ فوری از کش میان‌بُر (Short-Circuit Cache > 0.85)" : `وضعیت ثبت: \`${data.status || "done"}\``;
        const evLines = Array.isArray(data.verified_evidence) && data.verified_evidence.length
          ? "\n\n**شواهد راستی‌آزمایی‌شده (`<v_quote>`):**\n" + data.verified_evidence.map((e) => `- \`${e.source}\`: ${e.v_quote}`).join("\n")
          : "";
        const scoreLine = arb.avg_m1_score !== undefined
          ? `\n\n**داور جابه‌جا-میانگین‌گیر:** آینه ۱ = \`${arb.avg_m1_score}\` | آینه ۲ = \`${arb.avg_m2_score}\` | اعتماد = \`${arb.avg_confidence}\``
          : "";
        card.appendAnswer(`${cacheBadge}\n\n${data.winning_conclusion || ""}${evLines}${scoreLine}`);
        refreshVault();
        break;
      }
      case "done":
        state.activeSessionId = data.session_id;
        if (data.title) el.activeSessionTitle.textContent = data.title;
        updateMemoryIndicator(data.estimated_prompt_tokens, data.context_was_summarized);
        break;
      case "error":
        card.appendAnswer(`**خطا:** ${data.message || "خطای نامشخص"}`);
        showToast(data.message || "خطا در پردازش پیام");
        break;
      default:
        break;
    }
  }

  // ==================== RAG File Upload & Direct Text Paste ====================

  async function uploadFile(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    showToast(`در حال نمایه‌سازی «${file.name}»…`);
    try {
      const res = await apiJson("/api/rag/upload", { method: "POST", body: fd });
      if (res.status === "duplicate") {
        showToast("این سند قبلاً در پایگاه دانش نمایه‌سازی شده است.");
      } else {
        showToast(`سند با موفقیت در ${toFaDigits(res.added_chunks)} قطعه نمایه‌سازی شد.`);
      }
      await refreshDocuments();
    } catch (err) {
      showToast(err.message);
    }
  }

  function closeMobileSidebar() {
    el.sidebar.classList.remove("open");
    el.sidebarBackdrop.classList.remove("open");
  }

  // ==================== Event Listeners ====================

  function bindEvents() {
    // Sidebar tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        $("panelChats").classList.toggle("active", target === "chats");
        $("panelRag").classList.toggle("active", target === "rag");
        const pv = $("panelVault");
        if (pv) pv.classList.toggle("active", target === "vault");
        if (target === "vault") refreshVault();
      });
    });

    el.openSidebarBtn.addEventListener("click", () => {
      el.sidebar.classList.add("open");
      el.sidebarBackdrop.classList.add("open");
    });
    el.closeSidebarBtn.addEventListener("click", closeMobileSidebar);
    el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

    el.newChatBtn.addEventListener("click", startNewChat);

    // Preferences persistence
    [
      el.toggleThinking,
      el.toggleRag,
      el.toggleWeb,
      el.toggleReconcile,
      el.toggleCalc,
      el.ragHopsSelect,
    ].forEach((input) => input.addEventListener("change", savePreferences));

    el.themeToggleBtn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      savePreferences();
    });

    // Starter prompt cards
    document.querySelectorAll(".starter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const prompt = btn.dataset.prompt || "";
        el.messageInput.value = "";
        sendMessage(prompt);
      });
    });

    // Quick inline directives
    el.insertThinkCmd.addEventListener("click", () => {
      el.messageInput.value = `/فکر ${el.messageInput.value.replace(/^\/(فکر|مستقیم|think|no_think)\s*/i, "")}`;
      el.messageInput.focus();
    });
    el.insertDirectCmd.addEventListener("click", () => {
      el.messageInput.value = `/مستقیم ${el.messageInput.value.replace(/^\/(فکر|مستقیم|think|no_think)\s*/i, "")}`;
      el.messageInput.focus();
    });

    // Auto-resize composer textarea + Enter to send
    el.messageInput.addEventListener("input", () => {
      el.messageInput.style.height = "auto";
      el.messageInput.style.height = `${Math.min(el.messageInput.scrollHeight, 180)}px`;
    });
    el.messageInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        el.composerForm.requestSubmit();
      }
    });

    el.composerForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const val = el.messageInput.value;
      if (!val.trim() || state.isStreaming) return;
      el.messageInput.value = "";
      el.messageInput.style.height = "auto";
      sendMessage(val);
    });

    el.stopBtn.addEventListener("click", () => {
      if (state.abortController) state.abortController.abort();
    });

    // RAG upload drag & drop + picker
    el.pickFileBtn.addEventListener("click", () => el.ragFileInput.click());
    el.ragFileInput.addEventListener("change", () => {
      const f = el.ragFileInput.files?.[0];
      if (f) uploadFile(f);
      el.ragFileInput.value = "";
    });
    ["dragenter", "dragover"].forEach((evName) => {
      el.ragDropZone.addEventListener(evName, (ev) => {
        ev.preventDefault();
        el.ragDropZone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evName) => {
      el.ragDropZone.addEventListener(evName, (ev) => {
        ev.preventDefault();
        el.ragDropZone.classList.remove("drag-over");
      });
    });
    el.ragDropZone.addEventListener("drop", (ev) => {
      const f = ev.dataTransfer?.files?.[0];
      if (f) uploadFile(f);
    });

    // Direct text paste modal
    const closeModal = () => el.pasteModal.classList.add("hidden");
    el.openPasteModalBtn.addEventListener("click", () => {
      el.pasteModal.classList.remove("hidden");
      el.pasteDocTitle.focus();
    });
    el.closePasteModalBtn.addEventListener("click", closeModal);
    el.cancelPasteBtn.addEventListener("click", closeModal);
    el.pasteModal.addEventListener("click", (ev) => {
      if (ev.target === el.pasteModal) closeModal();
    });
    el.pasteRagForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const title = el.pasteDocTitle.value.trim();
      const text = el.pasteDocBody.value.trim();
      if (!title || !text) return;
      try {
        const res = await apiJson("/api/rag/text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title, text }),
        });
        el.pasteDocTitle.value = "";
        el.pasteDocBody.value = "";
        closeModal();
        showToast(`سند «${title}» در ${toFaDigits(res.added_chunks || 0)} قطعه نمایه‌سازی شد.`);
        await refreshDocuments();
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  // ==================== Private 32-Bit Dialectical Vault ====================

  async function refreshVault() {
    if (!el.vaultCategoryList) return;
    try {
      const [status, cats] = await Promise.all([
        apiJson("/api/epistemic/status"),
        apiJson("/api/vault/categories"),
      ]);
      const total = Number(cats.total_cards || 0);
      if (el.vaultCardCountBadge) el.vaultCardCountBadge.textContent = toFaDigits(total);
      if (el.vaultTotalCards) el.vaultTotalCards.textContent = toFaDigits(total);
      if (el.vaultArchBits) {
        el.vaultArchBits.textContent = `${toFaDigits(status.architecture_bits || 64)}-بیت (${status.embedder_mode || "lexical_f16"})`;
      }
      const list = Array.isArray(cats.categories) ? cats.categories : [];
      if (!list.length) {
        el.vaultCategoryList.innerHTML = `<div class="empty-hint">هنوز کارت تاییدشده‌ای در مخزن کشف ثبت نشده است (${status.discovery_dry_run_default ? "حالت آزمایشی فاز ۸" : "حالت زنده فاز ۹"}).</div>`;
        return;
      }
      el.vaultCategoryList.innerHTML = list
        .map(
          (c) => `
          <div class="doc-item">
            <div class="doc-info">
              <div class="doc-title" dir="ltr">${escapeHtml(c.category_slug)}</div>
              <div class="doc-meta">${toFaDigits(c.card_count)} کارت تاییدشده</div>
            </div>
          </div>`
        )
        .join("");
    } catch (_) {
      /* optional panel */
    }
  }

  async function runUnlockGateCheck() {
    showToast("در حال اجرای آزمون گیت فاز ۹ (قفل فاز ۰ + کشف دوقلو + فایروال نقل‌قول)…");
    try {
      const res = await apiJson("/api/epistemic/unlock-gate", { method: "POST" });
      if (res.ok) {
        showToast(`✅ گیت فاز ۹ پاس شد! امتیاز کش میان‌بُر: ${res.short_circuit_score}`);
      } else {
        showToast("❌ یکی از شروط گیت فاز ۹ پاس نشد.");
      }
    } catch (err) {
      showToast(err.message);
    }
  }

  // ==================== Boot ====================

  async function init() {
    loadPreferences();
    bindEvents();
    if (el.refreshVaultBtn) el.refreshVaultBtn.addEventListener("click", refreshVault);
    if (el.runUnlockGateBtn) el.runUnlockGateBtn.addEventListener("click", runUnlockGateCheck);
    await Promise.all([refreshHealth(), refreshSessions(), refreshDocuments(), refreshVault()]);
  }

  init();
})();
