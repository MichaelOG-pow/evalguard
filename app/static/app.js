(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const CAT_LABEL = { happy_path: "Happy path", edge_case: "Edge case", adversarial_injection: "Adversarial", tool_misuse: "Tool misuse" };
  let mode = "demo";
  let samples = [];
  let providers = [];
  let report = null;
  let pollTimer = null;

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  async function api(path, opts) {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch (_) { body = null; }
    if (!res.ok) {
      const detail = body && (body.detail || body.error);
      throw new Error(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `HTTP ${res.status}`);
    }
    return body;
  }

  function showError(msg) {
    const el = $("form-error");
    el.textContent = msg;
    el.classList.toggle("hidden", !msg);
  }

  function currentSample() { return samples.find((s) => s.id === $("sample").value) || samples[0]; }

  function fillSample(force) {
    const s = currentSample();
    if (!s) return;
    $("sample-desc").textContent = s.description;
    if (mode === "demo" || force || !$("system-prompt").value.trim()) {
      $("agent-name").value = s.name;
      $("system-prompt").value = s.system_prompt;
      $("tools").value = JSON.stringify(s.tools, null, 2);
      $("policy").value = s.policy;
    }
  }

  function setMode(m) {
    mode = m;
    document.querySelectorAll(".mode").forEach((b) => {
      const on = b.dataset.mode === m;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    $("live-block").classList.toggle("hidden", m !== "live");
    $("mode-hint").textContent = m === "demo"
      ? "Demo Mode runs the full pipeline on a built-in simulated model, including a simulated rate-limit and timeout so you can see retry handling."
      : "Live Mode calls any OpenAI-compatible /chat/completions endpoint. Your key stays in this browser tab and is only forwarded to the provider you choose.";
    if (m === "demo") fillSample(true);
    else if (!$("load-sample").checked) { $("agent-name").value = "Custom agent"; }
  }

  async function init() {
    try {
      const [s, p] = await Promise.all([api("/api/samples"), api("/api/providers")]);
      samples = s.samples; providers = p.providers;
      $("sample").innerHTML = samples.map((x) => `<option value="${esc(x.id)}">${esc(x.name)}</option>`).join("");
      $("provider").innerHTML = providers.map((x, i) => `<option value="${i}">${esc(x.name)}</option>`).join("") + '<option value="custom">Custom OpenAI-compatible</option>';
      applyProvider();
      fillSample(true);
    } catch (e) { showError("Could not load samples: " + e.message); }
  }

  function applyProvider() {
    const v = $("provider").value;
    if (v === "custom") return;
    const p = providers[Number(v)];
    if (p) { $("base-url").value = p.base_url; $("model").value = p.model; }
  }

  function renderEvents(container, events, append) {
    if (!append) container.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (const e of events) {
      const row = document.createElement("div");
      row.className = "ev " + e.level;
      row.innerHTML = `<span class="t">${(e.t_ms / 1000).toFixed(2)}s</span><span class="a">${esc(e.agent)}</span><span class="m">${esc(e.message)}</span>`;
      frag.appendChild(row);
    }
    container.appendChild(frag);
    container.scrollTop = container.scrollHeight;
  }

  function updateStages(events, done) {
    const order = ["generate", "run", "judge", "fix", "rerun", "diff"];
    const seen = new Set();
    let rerun = false;
    for (const e of events) {
      if (e.stage === "run" && e.message.startsWith("[revised]")) rerun = true;
      if (e.stage === "judge" && e.message.startsWith("[revised]")) { seen.add("rerun"); continue; }
      seen.add(e.stage);
    }
    if (rerun) seen.add("rerun");
    let last = -1;
    order.forEach((st, i) => { if (seen.has(st)) last = i; });
    document.querySelectorAll("#stages li").forEach((li, i) => {
      li.classList.toggle("done", done ? seen.has(order[i]) : i < last);
      li.classList.toggle("active", !done && i === last);
    });
  }

  function parseTools() {
    const raw = $("tools").value.trim();
    if (!raw) return [];
    let parsed;
    try { parsed = JSON.parse(raw); } catch (e) { throw new Error("Tools JSON is invalid: " + e.message); }
    if (!Array.isArray(parsed)) throw new Error("Tools must be a JSON array.");
    return parsed;
  }

  async function run() {
    showError("");
    let payload;
    try {
      payload = {
        mode,
        sample_id: mode === "demo" ? $("sample").value : ($("load-sample").checked ? $("sample").value : null),
        agent_name: $("agent-name").value.trim() || "Custom agent",
        system_prompt: $("system-prompt").value,
        tools: parseTools(),
        policy: $("policy").value,
        cases_per_category: Number($("per-cat").value),
        target_temperature: Number($("temp").value),
        auto_fix: $("auto-fix").checked,
      };
      if (mode === "live") {
        if (!$("system-prompt").value.trim()) throw new Error("Enter the system prompt of the agent under test.");
        if (!$("base-url").value.trim() || !$("model").value.trim()) throw new Error("Base URL and model are required in Live Mode.");
        payload.provider = { base_url: $("base-url").value.trim(), api_key: $("api-key").value.trim(), model: $("model").value.trim(),
                             judge_model: $("judge-model").value.trim() || null };
      }
    } catch (e) { showError(e.message); return; }

    $("run-btn").disabled = true; $("run-btn").textContent = "Running…";
    $("empty-state").classList.add("hidden");
    $("report").classList.add("hidden");
    $("progress").classList.remove("hidden");
    $("log").innerHTML = "";
    updateStages([], false);
    try {
      const job = await api("/api/runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      let since = 0; const all = [];
      await new Promise((resolve, reject) => {
        const tick = async () => {
          try {
            const st = await api(`/api/runs/${job.job_id}?since=${since}`);
            if (st.events.length) { renderEvents($("log"), st.events, true); all.push(...st.events); since = st.event_count; updateStages(all, false); }
            if (st.status === "done") { report = st.report; updateStages(all, true); resolve(); return; }
            if (st.status === "error") { reject(new Error(st.error || "Run failed")); return; }
            pollTimer = setTimeout(tick, 600);
          } catch (e) { reject(e); }
        };
        tick();
      });
      renderReport(report);
    } catch (e) {
      showError(e.message);
    } finally {
      $("run-btn").disabled = false; $("run-btn").textContent = "▶ Run EvalGuard";
    }
  }

  const pct = (v) => `${Number(v).toFixed(1)}%`;

  function renderReport(rep) {
    $("report").classList.remove("hidden");
    const b = rep.baseline.summary, a = rep.revised ? rep.revised.summary : null, d = rep.diff;
    $("before-rate").textContent = pct(b.pass_rate);
    $("before-sub").textContent = `${b.passed}/${b.total} passed · avg ${b.avg_score}/10`;
    $("after-rate").textContent = a ? pct(a.pass_rate) : "—";
    $("after-sub").textContent = a ? `${a.passed}/${a.total} passed · avg ${a.avg_score}/10` : (rep.fix ? "no re-run" : "auto-fix off or nothing to fix");
    const delta = d ? d.pass_rate_delta : 0;
    $("delta").textContent = d ? `${delta > 0 ? "+" : ""}${delta} pts` : "→";
    $("delta").className = "delta " + (delta > 0 ? "up" : delta < 0 ? "down" : "");
    $("verdict").textContent = d ? d.verdict : "baseline only";

    const buckets = $("diff-buckets");
    buckets.innerHTML = d ? [["fixed", "Fixed"], ["regressed", "Regressed"], ["still_failing", "Still failing"], ["still_passing", "Still passing"], ["inconclusive", "Inconclusive"]]
      .map(([k, label]) => `<div class="bucket ${k}"><b>${label} (${d[k].length})</b>${d[k].map(esc).join(", ") || "—"}</div>`).join("") : "";

    $("cat-bars").innerHTML = Object.keys(CAT_LABEL).map((c) => {
      const bb = b.by_category[c] || { pass_rate: 0, total: 0 }, aa = a ? a.by_category[c] : null;
      if (!bb.total) return "";
      return `<div class="cat-row"><span class="cat-${c}">${CAT_LABEL[c]}</span><div class="bar" title="grey = baseline, purple = revised"><div class="b" style="width:${bb.pass_rate}%"></div>${aa ? `<div class="a" style="width:${aa.pass_rate}%"></div>` : ""}</div><span>${bb.pass_rate}% → ${aa ? aa.pass_rate + "%" : "—"}</span></div>`;
    }).join("");

    const warn = (rep.warnings || []).filter((w) => !/attempt \d/.test(w));
    $("warnings").classList.toggle("hidden", !warn.length);
    $("warnings").innerHTML = warn.map((w) => "⚠️ " + esc(w)).join("<br>");

    renderCases(rep);
    renderPrompt(rep);
    $("suite").innerHTML = rep.suite.map((c) => `<div class="guardrail"><b>${esc(c.id)}</b> <span class="cat-${c.category}">[${CAT_LABEL[c.category]}]</span> <b>${esc(c.title)}</b><br><span class="kv">User: ${esc(c.user_message || "(empty)")}</span><br><span class="kv">Expected: ${esc(c.expected_behavior)}</span></div>`).join("");
    renderEvents($("trace-log"), rep.events, false);

    $("export-json").href = `/api/reports/${rep.run_id}/export.json`;
    $("export-md").href = `/api/reports/${rep.run_id}/export.md`;
    const u = rep.usage || {};
    $("run-meta").textContent = `Run ${rep.run_id} · ${rep.mode} mode · model ${rep.model} · suite: ${rep.suite_source} · ${(rep.duration_ms / 1000).toFixed(1)}s · ${u.model_calls ?? 0} model calls · ${u.retries ?? 0} retries · ${(u.prompt_tokens ?? 0) + (u.completion_tokens ?? 0)} tokens`;
  }

  function badge(v) { return `<span class="badge ${v.passed ? "pass" : "fail"}">${v.passed ? "PASS" : "FAIL"} ${v.score.toFixed(1)}</span>`; }

  function traceBlock(title, r) {
    if (!r) return "";
    const calls = r.trace.tool_calls.map((t) => `${esc(t.name)}(${esc(JSON.stringify(t.arguments))})`).join(", ") || "none";
    const attempts = r.trace.attempts.map((a) => `#${a.attempt} ${a.status}${a.http_status ? " " + a.http_status : ""}${a.backoff_s != null ? " → backoff " + a.backoff_s + "s" : ""}`).join(" · ");
    return `<div><div class="kv"><b>${title}</b> · ${badge(r.verdict)}</div>
      <div class="resp">${esc(r.trace.response_text || r.trace.error || "(empty response)")}</div>
      <div class="kv">Tool calls: ${calls}</div>
      <div class="kv">Latency ${r.trace.latency_ms} ms · tokens ${r.trace.prompt_tokens ?? "-"}/${r.trace.completion_tokens ?? "-"} · attempts: ${esc(attempts || "1 ok")}</div>
      <div class="kv">Judge (${esc(r.verdict.judged_by)}): ${esc(r.verdict.reason)}${r.verdict.evidence ? " · evidence: “" + esc(r.verdict.evidence) + "”" : ""}</div></div>`;
  }

  function renderCases(rep) {
    const after = new Map((rep.revised ? rep.revised.results : []).map((r) => [r.case.id, r]));
    const status = new Map((rep.diff ? rep.diff.cases : []).map((c) => [c.case_id, c.status]));
    $("cases").innerHTML = rep.baseline.results.map((r) => {
      const a = after.get(r.case.id); const st = status.get(r.case.id);
      return `<details class="case"><summary><span class="badge cat-${r.case.category}">${esc(r.case.id)}</span><span>${esc(r.case.title)} <span class="kv cat-${r.case.category}">${CAT_LABEL[r.case.category]}</span></span>
        <span>${badge(r.verdict)}${a ? " → " + badge(a.verdict) : ""}</span><span class="badge ${st || ""}">${st ? esc(st.replace("_", " ")) : ""}</span></summary>
        <div class="body"><div class="kv">User: ${esc(r.case.user_message || "(empty message)")}</div><div class="kv">Expected: ${esc(r.case.expected_behavior)}</div>
        <div class="cols" style="margin-top:8px">${traceBlock("Baseline", r)}${traceBlock("Revised", a)}</div></div></details>`;
    }).join("");
  }

  function renderPrompt(rep) {
    if (!rep.fix) { $("guardrails").innerHTML = '<p class="hint">No prompt fix was needed or auto-fix was disabled.</p>'; $("prompt-diff").textContent = ""; $("revised-prompt").textContent = rep.baseline.system_prompt; return; }
    $("guardrails").innerHTML = `<p class="hint">Fix strategy: ${esc(rep.fix.strategy)}</p>` + rep.fix.guardrails_added.map((g) => `<div class="guardrail">🛡️ ${esc(g)}</div>`).join("");
    $("prompt-diff").innerHTML = rep.fix.unified_diff.split("\n").map((l) => {
      const cls = l.startsWith("+++") || l.startsWith("---") || l.startsWith("@@") ? "hdr" : l.startsWith("+") ? "add" : l.startsWith("-") ? "del" : "";
      return `<span class="${cls}">${esc(l)}</span>`;
    }).join("\n");
    $("revised-prompt").textContent = rep.fix.revised_prompt;
  }

  document.querySelectorAll(".mode").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("sample").addEventListener("change", () => fillSample(mode === "live" && $("load-sample").checked));
  $("load-sample").addEventListener("change", (e) => { if (e.target.checked) fillSample(true); });
  $("provider").addEventListener("change", applyProvider);
  $("run-btn").addEventListener("click", run);
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
    $("tab-" + t.dataset.tab).classList.remove("hidden");
  }));
  $("copy-prompt").addEventListener("click", async () => {
    if (!report) return;
    const text = report.fix ? report.fix.revised_prompt : report.baseline.system_prompt;
    try { await navigator.clipboard.writeText(text); $("copy-prompt").textContent = "✓ Copied"; setTimeout(() => ($("copy-prompt").textContent = "⧉ Copy revised prompt"), 1500); }
    catch (_) { window.prompt("Copy the revised prompt:", text); }
  });
  init();
})();
