import {$, contains, entity, fingerprint, labels, markedText, option} from "./core.js";
import {escape, fixed, optionLabel} from "./pipeline.js";

function cardOutput(card, ranked, errors) {
  const {published, gold} = card;
  const first = ranked[0];
  const runner = ranked[1];
  const relevant = ranked.find(item => item.label === gold);
  const status = gold ? first.label === gold ? "Khớp nhãn chuẩn" : "Khác nhãn chuẩn" : "Chưa gán nhãn chuẩn";
  const statusClass = gold ? first.label === gold ? "status-good" : "status-bad" : "muted";
  if (errors && (!gold || first.label === gold)) return "";
  const signal = relevant ? first.contributions.map((value, i) => value - relevant.contributions[i]) : [];
  const scoreRows = errors && relevant ? [first, relevant] : ranked;
  return `<article class="case-result ${statusClass}">
    <div class="result-top">
      <p class="result-sentence">${markedText(published)}</p>
      <button type="button" data-trace="${card.id}" data-play="true">8 bước ▶</button>
    </div>
    <div class="result-prediction">
      <b class="head">${escape(entity(published,"head"))}</b><span aria-hidden="true">→</span>
      <b class="ctx">${escape(optionLabel(first.label))}</b><span aria-hidden="true">→</span>
      <b class="tail">${escape(entity(published,"tail"))}</b>
    </div>
    <p class="result-meta"><strong class="${statusClass}">${status}</strong>${gold ? ` · ${escape(optionLabel(gold))}` : ""}
      <span class="mono">điểm ${fixed(first.score)}${runner ? ` · cách hạng 2 ${fixed(first.score - runner.score)}` : ""}</span>
    </p>
    ${errors ? `<p class="error-note">${relevant
      ? `Chênh lệch với nhãn chuẩn ${fixed(first.score - relevant.score)}
           <span class="mono ctx">context ${fixed(signal[0])}</span>
           <span class="mono head">head ${fixed(signal[1])}</span>
           <span class="mono tail">tail ${fixed(signal[2])}</span>`
      : "Nhãn chuẩn đang nằm ngoài tập ứng viên."}</p>` : ""}
    <div class="result-scores">${scoreRows.map(({label,score}) => `<button type="button"
      data-trace="${card.id}" data-label="${escape(label)}" title="Xem ba cosine của ${escape(optionLabel(label))}">
      <span>${escape(optionLabel(label))}${label === gold ? " ★" : ""}</span><b class="mono">${fixed(score)}</b>
    </button>`).join("")}</div>
  </article>`;
}

function drawOutputs(state, rank) {
  const cards = state.profile.cards.filter(c => c.active && c.published && (state.scope === "all" || c.id === state.cardId));
  const rows = cards.map(card => ({card, ranked:rank(card.published).ranked}));
  const labelled = rows.filter(({card}) => card.gold);
  const correct = labelled.filter(({card,ranked}) => ranked[0].label === card.gold).length;
  $("output-meta").textContent = `${rows.length} câu · ${state.profile.candidates.size} nhãn` +
    (labelled.length ? ` · khớp chuẩn ${correct}/${labelled.length}` : "");
  const result = $("output-results");
  const top = result.scrollTop;
  if (state.output === "graph") {
    result.innerHTML = rows.length ? `<p class="band-note">Các cạnh là dự đoán độc lập cho từng câu.</p>
      <div class="graph">${rows.map(({card,ranked}) => `<div class="graph-edge">
        <span class="head">${escape(entity(card.published,"head"))}</span><i></i>
        <button type="button" data-trace="${card.id}" data-label="${escape(ranked[0].label)}">
          ${escape(optionLabel(ranked[0].label))} <b class="mono">${fixed(ranked[0].score)}</b></button>
        <i class="edge-arrow"></i><span class="tail">${escape(entity(card.published,"tail"))}</span>
      </div>`).join("")}</div>` : "";
  } else {
    result.innerHTML = rows.map(({card,ranked}) => cardOutput(card, ranked, state.output === "errors")).join("");
  }
  if (!result.innerHTML) result.textContent = state.output === "errors" && rows.length
    ? "Không có ca sai trong các câu đã gán nhãn đang hiển thị." : "Chưa có kết quả cho các câu đang chọn.";
  result.scrollTop = top;
}

function drawSpanLink(tagger, head, tail) {
  tagger.querySelector(".span-link")?.remove();
  if (!head || !tail) return;
  const anchor = span => [...tagger.querySelectorAll("[data-word]")]
    .slice(...span).map(element => element.getBoundingClientRect());
  const left = anchor(head), right = anchor(tail);
  const row = left[0]?.top;
  if (row === undefined || !right.length || [...left,...right].some(rect => rect.top !== row)) return;
  const width = tagger.clientWidth;
  if (!width) return;
  const bounds = tagger.getBoundingClientRect();
  const center = items => (items[0].left + items.at(-1).right)/2 - bounds.left - tagger.clientLeft;
  const x1 = center(left), x2 = center(right);
  if (Math.abs(x1-x2) < 10) return;
  const y = row - bounds.top - tagger.clientTop + tagger.scrollTop - 3;
  const peak = y-13;
  tagger.insertAdjacentHTML("beforeend",`<svg class="span-link" viewBox="0 0 ${width} ${tagger.scrollHeight}"
    height="${tagger.scrollHeight}" width="${width}" aria-hidden="true">
    <defs><marker id="entity-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
      <path d="M0 0L10 5L0 10Z" fill="var(--tail)"/></marker></defs>
    <circle cx="${x1}" cy="${y}" r="2" fill="var(--head)"/>
    <path d="M${x1} ${y}C${x1} ${peak} ${x2} ${peak} ${x2} ${y}"
      fill="none" stroke="var(--ctx)" stroke-width="1.1" marker-end="url(#entity-arrow)"/>
  </svg>`);
}

export function bindIO(state, {refresh, rank, openTrace, run}) {
  const card = () => state.profile.cards.find(item => item.id === state.cardId);
  const candidates = () => state.profile.candidates;
  const allLabels = () => state.study.domains[state.profile.domain];
  let nextId = 1;
  let drag = null;
  let editorId = null;

  function openEditor(open) {
    $("raw-editor").hidden = !open;
    $("toggle-editor").setAttribute("aria-expanded", String(open));
    editorId = open ? card().id : null;
    if (open) {
      $("sentence").value = card().sentence.join(" ");
      $("sentence").focus();
    }
  }

  function changeCard(id) {
    if (state.pending) return;
    openEditor(false);
    state.cardId = id;
    refresh();
  }

  function drawTokens(span = null) {
    const current = card();
    const tagger = $("tagger");
    const top = tagger.scrollTop;
    const head = span && state.brush === "head" ? span : current.head;
    const tail = span && state.brush === "tail" ? span : current.tail;
    tagger.dataset.brush = state.brush;
    tagger.innerHTML = current.sentence.length ? current.sentence.map((word,i) => {
      const h = contains(head,i), t = contains(tail,i);
      return `<button type="button" class="word ${h && t ? "both" : h ? "head" : t ? "tail" : ""}"
        data-word="${i}" aria-label="${escape(word)} · token ${i}${h ? " · Head" : ""}${t ? " · Tail" : ""}"
        aria-pressed="${state.brush === "head" ? h : t}"><small class="mono">${i}</small>${escape(word)}</button>`;
    }).join("") : `<p class="muted">Nhập câu để đánh dấu cặp thực thể.</p>`;
    tagger.scrollTop = top;
    drawSpanLink(tagger,head,tail);
  }
  new ResizeObserver(() => {
    const current = card();
    drawSpanLink($("tagger"),current.head,current.tail);
  }).observe($("tagger"));

  function drawPicker() {
    if ($("picker").hidden) return;
    const query = $("candidate-search").value.trim().toLocaleLowerCase("vi");
    $("candidate-options").innerHTML = allLabels().filter(id => optionLabel(id).toLocaleLowerCase("vi").includes(query))
      .map(id => `<button type="button" data-candidate="${escape(id)}" aria-pressed="${candidates().has(id)}">
        ${candidates().has(id) ? "✓ " : "+ "}${escape(optionLabel(id))}</button>`).join("")
      || '<span class="muted">Không tìm thấy quan hệ.</span>';
  }

  function setCandidate(id) {
    if (state.pending) return;
    if (!candidates().has(id)) candidates().add(id);
    else if (candidates().size > 1) candidates().delete(id);
    refresh();
  }

  function mark(span) {
    const current = card();
    const before = fingerprint(current);
    current[state.brush] = span;
    if (fingerprint(current) !== before) {
      current.gold = null;
      state.message = "";
    }
    refresh();
  }

  $("tagger").onpointerdown = event => {
    const target = event.target.closest("[data-word]");
    if (!target || event.button !== 0 || state.pending || event.pointerType === "touch") return;
    event.preventDefault();
    const i = Number(target.dataset.word);
    drag = {start:i, end:i, pointer:event.pointerId};
    $("tagger").setPointerCapture(event.pointerId);
  };
  $("tagger").onpointermove = event => {
    if (drag?.pointer !== event.pointerId) return;
    const target = document.elementFromPoint(event.clientX, event.clientY)?.closest("[data-word]");
    if (!target || !$("tagger").contains(target)) return;
    const end = Number(target.dataset.word);
    if (drag.end === end) return;
    drag.end = end;
    drawTokens([Math.min(drag.start, drag.end), Math.max(drag.start, drag.end) + 1]);
  };
  $("tagger").onpointerup = event => {
    if (drag?.pointer !== event.pointerId) return;
    const {start,end} = drag;
    drag = null;
    mark([Math.min(start,end), Math.max(start,end) + 1]);
  };
  $("tagger").onpointercancel = () => { drag = null; drawTokens(); };
  $("tagger").onclick = event => {
    const token = event.target.closest("[data-word]");
    if (state.pending || !token) return;
    const i = Number(token.dataset.word);
    const old = card()[state.brush];
    // A shift-click also lets keyboard users mark a contiguous span.
    mark(event.shiftKey && old ? [Math.min(i,old[0]), Math.max(i+1,old[1])] : [i,i+1]);
    $("tagger").querySelector(`[data-word="${i}"]`)?.focus({preventScroll:true});
  };
  $("toggle-editor").onclick = () => { if (!state.pending) openEditor($("raw-editor").hidden); };
  $("raw-editor").onsubmit = event => {
    event.preventDefault();
    if (state.pending) return;
    const current = card();
    const words = $("sentence").value.trim().split(/\s+/u).filter(Boolean);
    if (words.join(" ") !== current.sentence.join(" ")) {
      for (const role of ["head","tail"]) {
        const span = current[role];
        if (span && current.sentence.slice(...span).join(" ") !== words.slice(...span).join(" ")) current[role] = null;
      }
      current.sentence = words;
      current.gold = null;
      state.message = "";
    }
    openEditor(false);
    refresh();
  };
  $("reset-input").onclick = () => {
    if (state.pending) return;
    const current = card();
    if (current.base) {
      const base = current.base;
      Object.assign(current, {sentence:[...base.sentence], head:[...base.head], tail:[...base.tail],
        gold:base.gold, published:base, saved:fingerprint(base)});
    } else Object.assign(current, {head:null, tail:null, gold:null});
    state.message = "";
    openEditor(false);
    refresh();
  };
  $("add-sentence").onclick = () => {
    if (state.pending || state.profile.cards.length >= 8) return;
    const id = `custom-${nextId++}`;
    state.message = "";
    state.profile.cards.push({id, sentence:[], head:null, tail:null, gold:null, active:true});
    changeCard(id);
    openEditor(true);
  };
  $("gold").onchange = event => { card().gold = event.target.value || null; refresh(); };
  $("case-tabs").onclick = event => {
    const element = event.target.closest("button");
    if (!element || state.pending) return;
    const {selectCase, toggleCase, removeCase} = element.dataset;
    const cards = state.profile.cards;
    if (selectCase) return changeCard(selectCase);
    const row = cards.find(c => c.id === (toggleCase || removeCase));
    if (toggleCase) row.active = !row.active;
    if (removeCase) {
      cards.splice(cards.indexOf(row),1);
      if (state.cardId === row.id) state.cardId = cards[0].id;
      openEditor(false);
    }
    refresh();
  };
  document.querySelectorAll("[data-brush]").forEach(button => button.onclick = () => {
    if (!state.pending) { state.brush = button.dataset.brush; refresh(); }
  });
  $("toggle-picker").onclick = () => {
    $("picker").hidden = !$("picker").hidden;
    $("toggle-picker").setAttribute("aria-expanded", String(!$("picker").hidden));
    drawPicker();
    if (!$("picker").hidden) $("candidate-search").focus();
  };
  $("candidate-search").oninput = drawPicker;
  for (const host of [$("candidate-options"), $("candidate-list")]) {
    host.onclick = event => {
      const button = event.target.closest("[data-candidate]");
      if (button) setCandidate(button.dataset.candidate);
    };
  }
  $("alpha").oninput = event => { state.profile.alpha = Number(event.target.value)/100; refresh(); };
  $("projection").onchange = event => { state.profile.projection = event.target.checked; refresh(); };
  $("run").onclick = () => run(false);
  $("run-pipeline").onclick = () => run(true);
  for (const type of ["output","scope"]) {
    document.querySelectorAll(`[data-${type}]`).forEach(button => button.onclick = () => {
      state[type] = button.dataset[type];
      refresh();
    });
  }
  $("output-results").onclick = event => {
    const button = event.target.closest("[data-trace]");
    if (button) openTrace(button.dataset.trace, button.dataset.label, button.dataset.play === "true");
  };

  return function renderIO() {
    const current = card();
    if (editorId && editorId !== current.id) openEditor(false);
    $("case-tabs").innerHTML = state.profile.cards.map((c,i) => `<div class="case-tab ${c.id === current.id ? "active" : ""}">
      <button type="button" aria-label="Bật/tắt câu ${i+1}" aria-pressed="${c.active}" data-toggle-case="${c.id}"
        ${state.pending ? "disabled" : ""}><span class="case-dot"></span></button>
      <button type="button" data-select-case="${c.id}" aria-pressed="${c.id === current.id}" title="${escape(c.base?.title || "Câu tùy chỉnh")}">E${i+1}</button>
      ${(!c.base && state.profile.cards.length > 1) ? `<button type="button" data-remove-case="${c.id}" aria-label="Xóa câu ${i+1}">×</button>` : ""}
    </div>`).join("");
    for (const type of ["brush","output","scope"]) document.querySelectorAll(`[data-${type}]`).forEach(button =>
      button.setAttribute("aria-pressed", String(button.dataset[type] === state[type])));
    $("gold").innerHTML = option("", "Chưa gán") + labels(allLabels(),current.gold);
    $("gold").value = current.gold || "";
    $("input-meta").innerHTML = ["head","tail"].map(role =>
      `<span class="${role}">${role.toUpperCase()} ${current[role] ? `[${current[role].join(", ")}) · ${escape(entity(current,role))}` : "· Chưa chọn"}</span>`).join("") +
      `<span class="muted">${escape(current.base && fingerprint(current) === fingerprint(current.base)
        ? current.base.source : "Câu tùy chỉnh")}</span>`;
    $("candidate-count").textContent = `${candidates().size} nhãn`;
    $("candidate-list").innerHTML = [...candidates()].map(id =>
      `<button type="button" data-candidate="${escape(id)}" title="Bỏ quan hệ" ${candidates().size === 1 ? "disabled" : ""}>
        ${escape(optionLabel(id))} <span aria-hidden="true">×</span></button>`).join("");
    $("alpha").value = Math.round(state.profile.alpha*100);
    $("alpha-value").textContent = fixed(state.profile.alpha,2);
    $("projection").checked = state.profile.projection;
    const dirty = state.profile.cards.some(c => c.active && c.saved !== fingerprint(c));
    $("run-status").textContent = state.message || (dirty
      ? state.live ? "Có thay đổi chưa chạy. Bảng điểm vẫn hiển thị kết quả gần nhất."
        : "Câu hoặc span mới cần checkpoint. Các ca mẫu vẫn dùng được trace đã ghi."
      : "");
    for (const id of ["run","run-pipeline","toggle-editor","reset-input","gold","projection","alpha","case"]) $(id).disabled = !!state.pending;
    $("add-sentence").disabled = !!state.pending || state.profile.cards.length >= 8;
    drawTokens();
    drawPicker();
    drawOutputs(state,rank);
  };
}
