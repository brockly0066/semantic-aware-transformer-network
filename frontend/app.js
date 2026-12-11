const state = {
  activeInputTab: "text",
  selectedFile: null,
  lastJobId: null,
  lastResult: null,
  lastBenchmark: null,
};

const PRESETS = {
  article: `Global semiconductor manufacturers accelerated investments in wafer fabrication facilities across Arizona, Dresden, and Kumamoto during 2025. Supply chain analysts noted that next-generation 2-nanometer architectures require extreme ultraviolet lithography machines costing upwards of $380 million per unit. Meanwhile, energy grid operators warned that expanding AI data centers and fabrication plants could raise regional industrial electricity demand by 28 percent over five years. To mitigate bottlenecks, consortium partners proposed closed-loop water recycling systems and onsite solar-plus-storage microgrids, reporting a 41 percent drop in net municipal water consumption across pilot facilities.`,
  paragraph: `The Semantic-Aware Transformer Network (SATN) integrates contextual attention with automated knowledge extraction so long documents can be condensed without losing critical facts or relationships. Rather than treating every word uniformly, SATN weights named entities, quantitative indicators, and domain-specific concepts while removing cross-sentence redundancy through latent clustering.`,
  scientific: `Text summarization is a key Natural Language Processing (NLP) task that enables efficient extraction of important information from large volumes of text. Traditional summarization methods often struggle to capture deep semantic meaning and long-range contextual relationships. This work proposes a Semantic-Aware Transformer Network (SATN) for abstractive text summarization integrated with automated knowledge extraction. The framework employs a Transformer encoder with a semantic-aware attention mechanism to identify the most relevant concepts and generate coherent, context-rich summaries while minimizing redundancy and information loss. Evaluated on CNN/DailyMail and XSum using ROUGE, BERTScore, and factual consistency metrics, SATN improves semantic preservation and knowledge graph construction for healthcare, legal analytics, finance, and scientific literature.`,
  clinical: `Patient 48-year-old male presented to St. Jude Clinical Center with persistent hypertension (156/94 mmHg) and elevated HbA1c of 7.8 percent. Cardiology review confirmed mild left ventricular hypertrophy on echocardiogram. Physician initiated Lisinopril 10 mg daily alongside Metformin 500 mg twice daily and scheduled a renal panel and lipid profile follow-up in 6 weeks. Patient reported zero adverse reactions to aspirin and maintained adherence to low-sodium dietary therapy.`,
};

function $(id) {
  return document.getElementById(id);
}

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setupTabs() {
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".input-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      state.activeInputTab = btn.dataset.inputTab;
      $(state.activeInputTab === "text" ? "textInputPane" : "fileInputPane").classList.add("active");
    });
  });

  document.querySelectorAll(".result-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".result-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".result-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = {
        summary: "tabSummary",
        knowledge: "tabKnowledge",
        qa: "tabQa",
        benchmark: "tabBenchmark",
      }[btn.dataset.resultTab];
      $(target).classList.add("active");
    });
  });
}

function setupInputs() {
  const txt = $("rawTextInput");
  const updateCounter = () => {
    const val = txt.value;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    $("charCounter").textContent = `${val.length.toLocaleString()} chars • ${words.toLocaleString()} words`;
  };
  txt.addEventListener("input", updateCounter);

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      txt.value = PRESETS[btn.dataset.preset] || "";
      updateCounter();
    });
  });

  const dropzone = $("dropzone");
  const fileInput = $("fileInput");

  const setFile = (file) => {
    if (!file) return;
    state.selectedFile = file;
    $("selectedFileBadge").textContent = `${file.name} (${formatBytes(file.size)})`;
  };

  fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });
}

function setProgress(visible, stage = "", percent = 0, message = "") {
  const card = $("progressCard");
  if (!visible) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  $("progressStage").textContent = stage;
  $("progressPercent").textContent = `${Math.round(percent)}%`;
  $("progressFill").style.width = `${Math.min(100, Math.max(0, percent))}%`;
  $("progressMessage").textContent = message;
}

function uploadFileWithProgress(formData) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs/file");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = (ev.loaded / ev.total) * 100;
        setProgress(
          true,
          "Uploading File",
          pct * 0.25,
          `Streaming upload: ${formatBytes(ev.loaded)} / ${formatBytes(ev.total)} (${pct.toFixed(1)}%)`
        );
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText));
      } else {
        reject(new Error(xhr.responseText || `Upload failed (${xhr.status})`));
      }
    };
    xhr.onerror = () => reject(new Error("Network error during upload"));
    xhr.send(formData);
  });
}

function listenJobStream(jobId) {
  return new Promise((resolve, reject) => {
    const es = new EventSource(`/api/jobs/${jobId}/stream`);
    es.onmessage = async (ev) => {
      const data = JSON.parse(ev.data);
      const p = data.progress || {};
      const scaledPct = 20 + (p.percent || 0) * 0.8;
      setProgress(true, p.stage || data.status, scaledPct, p.message || "");

      if (data.status === "completed") {
        es.close();
        const res = await fetch(`/api/jobs/${jobId}`);
        const full = await res.json();
        resolve(full.result);
      } else if (data.status === "failed") {
        es.close();
        reject(new Error(data.error || "Job failed"));
      }
    };
    es.onerror = () => {
      es.close();
      reject(new Error("Lost SSE connection while monitoring job"));
    };
  });
}

async function handleRun() {
  const btn = $("runBtn");
  btn.disabled = true;

  try {
    let jobResp;
    const summary_length = $("lengthSelect").value;
    const backbone_model = "facebook/bart-large-cnn";
    const use_neural_decoder = true;
    const extract_knowledge = true;
    const run_fact_check = true;
    const focus_query = $("focusQuery").value.trim();

    if (state.activeInputTab === "text") {
      const text = $("rawTextInput").value.trim();
      if (!text) {
        alert("Please enter text or switch to Upload File.");
        btn.disabled = false;
        return;
      }
      setProgress(true, "Submitting", 8, "Starting SATN text job...");
      const res = await fetch("/api/jobs/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          summary_length,
          backbone_model,
          use_neural_decoder,
          extract_knowledge,
          run_fact_check,
          focus_query,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      jobResp = await res.json();
    } else {
      if (!state.selectedFile) {
        alert("Please select or drop a file first.");
        btn.disabled = false;
        return;
      }
      const fd = new FormData();
      fd.append("file", state.selectedFile);
      fd.append("summary_length", summary_length);
      fd.append("backbone_model", backbone_model);
      fd.append("use_neural_decoder", "true");
      fd.append("extract_knowledge", "true");
      fd.append("run_fact_check", "true");
      fd.append("focus_query", focus_query);
      jobResp = await uploadFileWithProgress(fd);
    }

    state.lastJobId = jobResp.job_id;
    const result = await listenJobStream(jobResp.job_id);
    state.lastResult = result;
    renderResult(result);
    setProgress(true, "Completed", 100, "Summary and Knowledge Graph ready.");
  } catch (err) {
    const msg = String(err?.message || err || "Unknown error");
    const friendly =
      msg === "Load failed" || msg.includes("Failed to fetch") || msg.includes("NetworkError")
        ? `Cannot reach the SATN server at ${window.location.origin}. Check Terminal for the active URL (e.g., http://127.0.0.1:8089 or 8090), or restart run_server.py and reload.`
        : `Error: ${msg}`;
    alert(friendly);
    setProgress(false);
  } finally {
    btn.disabled = false;
  }
}

function formatDomainLabel(textType, domains) {
  const prettyMap = {
    technical_infrastructure: "Energy & Infrastructure",
    energy_infrastructure: "Energy Infrastructure",
    healthcare_clinical: "Healthcare Clinical",
    academic_scientific: "Scientific Research",
    legal_financial: "Legal & Finance",
    conversational_review: "Reviews & Dialogue",
    structured_report: "Structured Data",
    article: "News / Article",
    paragraph: "General Prose",
    mixed_prose: "Multi-Topic Prose",
  };
  const primary = prettyMap[textType] || (textType || "—").replace(/_/g, " ");
  const dom = (domains || []).find((d) => d && d !== "general");
  const prettyDom = dom ? (prettyMap[dom] || dom.replace(/_/g, " ")) : "";
  if (prettyDom && !primary.toLowerCase().includes(prettyDom.toLowerCase().split(" ")[0])) {
    return `${primary} (${prettyDom})`;
  }
  return primary;
}

function renderResult(res) {
  const prof = res.profile || {};
  $("mType").textContent = formatDomainLabel(prof.text_type, prof.detected_domains);
  $("mSize").textContent = formatBytes(prof.byte_size);
  $("mClusters").textContent = `${res.segments_processed.toLocaleString()} / ${res.clusters_formed}`;
  $("mFact").textContent = res.fact_check
    ? `${Math.round(res.fact_check.overall_consistency_score * 100)}%`
    : "Skipped";

  const ratio = res.pipeline_stats?.compression_ratio;
  if (ratio != null) {
    const compressedPct = Math.max(0, Math.min(99, Math.round((1 - ratio) * 100)));
    $("mComp").textContent = `${compressedPct}% Compressed`;
  } else {
    $("mComp").textContent = "—";
  }
  $("mTime").textContent = `${res.processing_seconds}s`;

  $("backendBadge").textContent = res.backend_used || "SATN + BART-Large-CNN";
  $("summaryText").textContent = res.summary || "";

  // Fact claims
  const claimsEl = $("factClaimsList");
  if (res.fact_check && res.fact_check.claims.length) {
    claimsEl.innerHTML = res.fact_check.claims
      .map(
        (c) => `
      <div class="claim-item">
        <div class="claim-top">
          <span class="${c.is_consistent ? "ok-tag" : "warn-tag"}">
            ${c.is_consistent ? "Verified" : "Review Suggested"} (${Math.round(c.grounding_score * 100)}%)
          </span>
          <span>${c.unverified_tokens.length ? `Unmatched: ${escapeHtml(c.unverified_tokens.join(", "))}` : "Grounded"}</span>
        </div>
        <div>${escapeHtml(c.claim)}</div>
        <div class="evidence-txt">Evidence: ${escapeHtml(c.matched_evidence)}</div>
      </div>`
      )
      .join("");
  } else {
    claimsEl.innerHTML = `<div class="empty-note">No claim checks available.</div>`;
  }

  // Highlights
  const hlEl = $("highlightsList");
  if (res.selected_highlights && res.selected_highlights.length) {
    hlEl.innerHTML = res.selected_highlights
      .map(
        (h) => `
      <div class="highlight-item">
        <div class="claim-top">
          <span>Segment #${h.segment_index} (${escapeHtml(h.source_hint || "text")})</span>
          <span class="ok-tag">Salience: ${h.salience_score}</span>
        </div>
        <div class="evidence-txt">${escapeHtml(h.preview)}</div>
      </div>`
      )
      .join("");
  } else {
    hlEl.innerHTML = `<div class="empty-note">No highlights available.</div>`;
  }

  // Knowledge Extraction + QA Sync
  const ke = res.knowledge;
  if (ke) {
    $("entityCount").textContent = ke.named_entities.length;
    $("entitiesContainer").innerHTML = ke.named_entities.length
      ? ke.named_entities
          .slice(0, 18)
          .map(
            (e) =>
              `<span class="tag-chip">${escapeHtml(e.text)} <small>${escapeHtml(e.type)}</small></span>`
          )
          .join("")
      : `<div class="empty-note">No named entities found.</div>`;

    const phraseChips = [
      ...ke.domain_concepts.slice(0, 4).map(
        (c) =>
          `<span class="tag-chip">${escapeHtml(c.concept)} <small>${escapeHtml(c.domain)}</small></span>`
      ),
      ...ke.key_phrases.slice(0, 8).map(
        (p) => `<span class="tag-chip">${escapeHtml(p.phrase)}</span>`
      ),
    ];
    $("phrasesContainer").innerHTML = phraseChips.length
      ? phraseChips.join("")
      : `<div class="empty-note">No key phrases found.</div>`;

    const tbody = $("triplesTable").querySelector("tbody");
    tbody.innerHTML = ke.semantic_relationships.length
      ? ke.semantic_relationships
          .slice(0, 12)
          .map(
            (t) => `
        <tr>
          <td>${escapeHtml(t.subject)}</td>
          <td><code>${escapeHtml(t.relation)}</code></td>
          <td>${escapeHtml(t.object)}</td>
          <td>${Math.round(t.confidence * 100)}%</td>
        </tr>`
          )
          .join("")
      : `<tr><td colspan="4" class="empty-note">No explicit SVO triples matched.</td></tr>`;

    renderKnowledgeGraph(ke.knowledge_graph || { nodes: [], edges: [] });

    // Sync QA state & auto-generate clickable sample question pills
    const suggestions = ke.suggested_questions || [];
    const sugEl = $("qaSuggestions");
    if (suggestions.length) {
      sugEl.innerHTML =
        `<span class="preset-label">Try asking:</span>` +
        suggestions
          .map(
            (q) =>
              `<button class="chip-btn qa-sug-btn" data-q="${escapeHtml(q)}">${escapeHtml(q)}</button>`
          )
          .join("");
      sugEl.querySelectorAll(".qa-sug-btn").forEach((b) => {
        b.addEventListener("click", () => {
          $("qaInput").value = b.dataset.q;
          handleQA();
        });
      });
    } else {
      sugEl.innerHTML = "";
    }

    const pCount = (ke.qa_passages || []).length;
    const tCount = (ke.semantic_relationships || []).length;
    $("qaResults").innerHTML = `<div class="empty-note">Document indexed (${pCount} passages, ${tCount} triples ready) &mdash; click a suggested question above or type your own query.</div>`;
  }
}

function renderKnowledgeGraph(kg) {
  const svg = $("kgSvg");
  svg.innerHTML = "";
  const nodes = (kg.nodes || []).slice(0, 22);
  const edges = kg.edges || [];
  if (!nodes.length) {
    svg.innerHTML = `<text x="400" y="180" fill="#94a3b8" text-anchor="middle" font-size="14">No graph nodes available for this input.</text>`;
    return;
  }

  const width = 800;
  const height = 360;
  const cx = width / 2;
  const cy = height / 2;

  const pos = {};
  nodes.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / nodes.length;
    const radius = idx === 0 ? 0 : idx < 8 ? 105 : 155;
    pos[n.id] = {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle) * 0.85,
      node: n,
    };
  });

  for (let iter = 0; iter < 40; iter++) {
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = pos[nodes[i].id];
        const b = pos[nodes[j].id];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        if (dist < 88) {
          const push = (88 - dist) * 0.14;
          const ux = dx / dist;
          const uy = dy / dist;
          a.x = Math.max(70, Math.min(width - 70, a.x - ux * push));
          a.y = Math.max(40, Math.min(height - 40, a.y - uy * push));
          b.x = Math.max(70, Math.min(width - 70, b.x + ux * push));
          b.y = Math.max(40, Math.min(height - 40, b.y + uy * push));
        }
      }
    }
  }

  const ns = "http://www.w3.org/2000/svg";
  const edgeGroup = document.createElementNS(ns, "g");
  const nodeGroup = document.createElementNS(ns, "g");

  edges.forEach((e) => {
    const p1 = pos[e.source];
    const p2 = pos[e.target];
    if (!p1 || !p2) return;
    const isCooccur = e.relation === "mentions";
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", p1.x);
    line.setAttribute("y1", p1.y);
    line.setAttribute("x2", p2.x);
    line.setAttribute("y2", p2.y);
    line.setAttribute("stroke", isCooccur ? "rgba(148, 163, 184, 0.20)" : "rgba(56, 189, 248, 0.52)");
    line.setAttribute("stroke-width", isCooccur ? "1" : "1.8");
    if (isCooccur) {
      line.setAttribute("stroke-dasharray", "4 4");
    }
    const title = document.createElementNS(ns, "title");
    title.textContent = `${e.source} —[${e.relation}]→ ${e.target}`;
    line.appendChild(title);
    edgeGroup.appendChild(line);

    if (!isCooccur) {
      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", (p1.x + p2.x) / 2);
      lbl.setAttribute("y", (p1.y + p2.y) / 2 - 4);
      lbl.setAttribute("fill", "#94a3b8");
      lbl.setAttribute("font-size", "9.5");
      lbl.setAttribute("text-anchor", "middle");
      lbl.textContent = String(e.relation).slice(0, 18);
      edgeGroup.appendChild(lbl);
    }
  });

  const palette = {
    ORG: "#38bdf8",
    LOC: "#34d399",
    PERSON: "#c084fc",
    PROPN: "#60a5fa",
    SUBJECT: "#818cf8",
    OBJECT: "#f472b6",
    METRIC: "#fbbf24",
    DATE: "#fb923c",
    CONCEPT: "#2dd4bf",
  };

  nodes.forEach((n) => {
    const p = pos[n.id];
    const g = document.createElementNS(ns, "g");

    const title = document.createElementNS(ns, "title");
    title.textContent = n.full_label || n.label;
    g.appendChild(title);

    const circle = document.createElementNS(ns, "circle");
    circle.setAttribute("cx", p.x);
    circle.setAttribute("cy", p.y);
    circle.setAttribute("r", Math.min(20, 10 + Math.sqrt(n.weight || 1) * 2));
    circle.setAttribute("fill", palette[n.group] || "#60a5fa");
    circle.setAttribute("fill-opacity", "0.85");
    circle.setAttribute("stroke", "#0f172a");
    circle.setAttribute("stroke-width", "2");

    const text = document.createElementNS(ns, "text");
    text.setAttribute("x", p.x);
    text.setAttribute("y", p.y + 24);
    text.setAttribute("fill", "#e2e8f0");
    text.setAttribute("font-size", "10.5");
    text.setAttribute("text-anchor", "middle");
    text.textContent = String(n.label);

    g.appendChild(circle);
    g.appendChild(text);
    nodeGroup.appendChild(g);
  });

  svg.appendChild(edgeGroup);
  svg.appendChild(nodeGroup);
}

async function handleQA() {
  if (!state.lastJobId) {
    alert("Process a document or text input first.");
    return;
  }
  const q = $("qaInput").value.trim();
  if (!q) return;

  $("qaResults").innerHTML = "Searching extracted triples & evidence passages...";
  const res = await fetch(`/api/jobs/${state.lastJobId}/qa`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: q }),
  });
  const data = await res.json();

  const topScore = (data.matched_passages && data.matched_passages[0])
    ? `${Math.min(99, Math.max(50, Math.round(data.matched_passages[0].score * 100)))}%`
    : "Grounded";

  const answerHtml = data.direct_answer
    ? `<div class="claim-item" style="border-color: rgba(52, 211, 153, 0.45);">
         <div class="claim-top">
           <span class="ok-tag">Best Grounded Answer</span>
           <span class="ok-tag">Match: ${topScore}</span>
         </div>
         <div>${escapeHtml(data.direct_answer)}</div>
       </div>`
    : "";

  const tripleHtml = (data.matched_triples || [])
    .map(
      (t) =>
        `<div class="claim-item"><strong>${escapeHtml(t.subject)}</strong> &rarr; <code>${escapeHtml(t.relation)}</code> &rarr; <strong>${escapeHtml(t.object)}</strong> <small>(Match: ${Math.min(99, Math.round(t.match_score * 100))}%)</small></div>`
    )
    .join("");
  const passageHtml = (data.matched_passages || [])
    .map(
      (p) =>
        `<div class="highlight-item"><div class="claim-top"><span>${escapeHtml(p.source)}</span><span class="ok-tag">Match: ${Math.min(99, Math.round(p.score * 100))}%</span></div><div>${escapeHtml(p.text)}</div></div>`
    )
    .join("");

  $("qaResults").innerHTML =
    answerHtml +
    (tripleHtml || "") +
    (passageHtml || `<div class="empty-note">No supporting passages matched.</div>`);
}

function renderBenchmarkTable() {
  const data = state.lastBenchmark;
  if (!data) return;
  const filter = $("benchDatasetFilter").value;
  let rows = [];
  if (filter === "macro") {
    rows = data.summary_table || [];
  } else if (filter === "per_dataset") {
    rows = data.per_dataset_summary || [];
  } else {
    rows = (data.per_dataset_summary || []).filter((r) => r.dataset === filter);
  }
  const tbody = $("benchmarkTable").querySelector("tbody");
  tbody.innerHTML = rows
    .map(
      (r) => `
    <tr>
      <td>${escapeHtml(r.dataset || "All")}</td>
      <td><strong>${escapeHtml(r.model)}</strong></td>
      <td>${r.rouge_1}</td>
      <td>${r.rouge_l}</td>
      <td>${r.bert_score_f1}</td>
      <td>${r.factual_consistency != null ? `${Math.round(r.factual_consistency * 100)}%` : "—"}</td>
    </tr>`
    )
    .join("");
}

async function handleBenchmark() {
  const btn = $("runBenchmarkBtn");
  btn.disabled = true;
  btn.textContent = "Loading...";
  try {
    const res = await fetch("/api/benchmark/summary");
    if (!res.ok) return;
    const data = await res.json();
    state.lastBenchmark = data;
    if (data.dataset_source) {
      $("benchmarkSourceHint").textContent = `${data.dataset_source} | Evaluated with ${data.backend_used}`;
    }
    renderBenchmarkTable();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Evaluation Report";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupInputs();
  $("runBtn").addEventListener("click", handleRun);
  $("qaBtn").addEventListener("click", handleQA);
  $("runBenchmarkBtn").addEventListener("click", handleBenchmark);
  $("benchDatasetFilter").addEventListener("change", renderBenchmarkTable);
  $("copySummaryBtn").addEventListener("click", async () => {
    const txt = $("summaryText").textContent?.trim() || "";
    if (!txt || txt.startsWith("Submit any paragraph")) return;
    try {
      await navigator.clipboard?.writeText(txt);
      const btn = $("copySummaryBtn");
      const prev = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = prev; }, 1600);
    } catch {
      alert("Copy failed — please select and copy the summary text manually.");
    }
  });
  $("downloadJsonBtn").addEventListener("click", () => {
    if (!state.lastResult) {
      alert("Run SATN summarization first before exporting JSON.");
      return;
    }
    const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "satn_output.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
});
