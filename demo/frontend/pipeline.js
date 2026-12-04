const roles = ["ctx", "head", "tail"];
const names = ["Context", "Head", "Tail"];
export const escape = value => String(value).replace(/[&<>"']/g, char => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
export const fixed = (number, places = 4) => Number(number).toFixed(places).replace(/^-0\.0+$/, (zero) => zero.slice(1));
export const relation = label => ({
  P108: "Employer", P166: "Award received", P272: "Production company",
  P50: "Author", P749: "Parent organization",
})[label] || label;
export const optionLabel = label => relation(label) === label ? label : `${label} · ${relation(label)}`;
const breakLabel = label => escape(label).replaceAll("_", "_<wbr>");
const heading = (title, note = "", start = .08) =>
  `<div class="lane-heading" data-reveal="${start}"><h3>${title}</h3><small>${note}</small></div>`;
const detail = (title, value, css = "", start = .75) =>
  `<div class="mini-detail" data-reveal="${start}"><span>${title}</span><strong class="mono ${css}">${value}</strong></div>`;
const node = (title, note, css = "", phase = "") =>
  `<div class="node ${css}" data-reveal="${phase ? phase.split(",")[0] : .09}"
    ${phase ? `data-phase="${phase}"` : ""}><strong>${title}</strong><small>${note}</small></div>`;
const arrow = (phase, reverse = false) => `<span class="connector${reverse ? " reverse" : ""}" aria-hidden="true" data-phase="${phase}"></span>`;
const lane = inner => `<section class="lane">${inner}</section>`;
const columns = (left, right, equal = false) => `<div class="two${equal ? " equal" : ""}">${lane(left)}${lane(right)}</div>`;
const sourceRole = (index, head, tail) => {
  const h = head.includes(index), t = tail.includes(index);
  return h && t ? "both" : h ? "head" : t ? "tail" : "neutral";
};
const indices = ([start, end]) => Array.from({length: end - start}, (_, index) => start + index);
export function chips(tokens, color, label = i => i, animate = false) {
  return `<div class="token-strip${animate ? " transfer" : ""}">${tokens.map((token, i) => {
    const sub = label(i);
    const start = .32 + .36 * i / Math.max(1, tokens.length - 1);
    return `<span class="token ${color(i)}" ${animate ? `data-phase="${start},.19" data-reveal="${start},.12"` : ""}>
      ${sub === null ? "" : `<small>${escape(sub)}</small>`}${escape(token)}</span>`;
  }).join("")}</div>`;
}
function inputSentence(c) {
  const head = indices(c.head), tail = indices(c.tail);
  return `<p class="sentence" data-reveal=".09">${c.sentence.map((word, i) => {
    const space = i > 0 && !/^(?:[.,;:!?%)\]]|['’])/.test(word) ? " " : "";
    return `${space}<span class="${sourceRole(i, head, tail)}">${escape(word)}</span>`;
  }).join("")}</p>`;
}
function pieceRole(t, i) {
  if (i === t.markers[0]) return "head marker";
  if (i === t.markers[1]) return "tail marker";
  return sourceRole(i, t.head, t.tail);
}
function vectors(rows, dense = false, start = .12) {
  return `<table class="math-table ${dense ? "dense" : ""}"><thead data-reveal="${start}"><tr><th scope="col">Tọa độ</th>${Array.from({length: 8}, (_, i) => `<th scope="col">${i}</th>`).join("")}</tr></thead><tbody>
    ${rows.map(({name, values, css = "neutral", phase = ""}, i) => `<tr class="matrix-line ${css}"
      data-reveal="${phase ? phase.split(",")[0] : start + i * .02}" ${phase ? `data-phase="${phase}"` : ""}>
      <td>${name}</td>${values.map(value => `<td class="heat" style="--tint:${Math.min(23, Math.abs(value) * 11)}%">${fixed(value, 2)}</td>`).join("")}</tr>`).join("")}
    </tbody></table>`;
}
const row = (name, vector, css, phase = "") => ({name, css, values: vector.values, phase});
function bar(value, limit, signed, css, phase) {
  const length = Math.min(100, Math.abs(value) / limit * (signed ? 50 : 100));
  const start = signed ? 50 - (value < 0 ? length : 0) : 0;
  return `<div class="track${signed ? " signed" : ""}"><span class="fill ${css}" style="--width:${length}%;--start:${start}%;--origin:${value < 0 ? "right" : "left"}" data-phase="${phase}"></span></div>`;
}
function chart(items, {limit = 1, signed = true, className = "", label = "Giá trị"} = {}) {
  return `<div class="chart ${className}" aria-label="${label}"><div class="bar-row axis-label" aria-hidden="true" data-reveal=".08">
    <span class="tick-row"><span>${signed ? `−${limit}` : "0"}</span>${signed ? "<span>0</span>" : ""}<span>${limit}</span></span></div>
    ${items.map(({name, value, css, attrs = "", selected = false, phase = ".1,.69"}) => {
      const [start,duration] = phase.split(",").map(Number);
      return `<div class="bar-row" data-reveal="${start}">
        ${attrs ? `<button type="button" ${attrs} aria-pressed="${selected}">${name}</button>` : `<span class="${css}">${name}</span>`}
        ${bar(value, limit, signed, css, phase)}<span class="value" data-value="${value}"
          data-reveal="${start + .55 * duration}">${fixed(value)}</span>
      </div>`;
    }).join("")}</div>`;
}
const flow = (...parts) => `<div class="flow">${parts.join("")}</div>`;

function tokenize({c, t, ranked}) {
  const head = escape(c.sentence.slice(...c.head).join(" "));
  const tail = escape(c.sentence.slice(...c.tail).join(" "));
  return columns(
    heading("Câu nguồn", `${c.sentence.length} token · span [đầu, cuối)`) + inputSentence(c) +
    flow(node(`${c.sentence.length} token`, "Span head / tail"), arrow(".04,.36"),
      node("Chèn marker", `Mở # ${t.markers[0]} · @ ${t.markers[1]}`, "neutral", ".17,.31"),
      arrow(".31,.36"), node(`${t.pieces.length} WordPiece`, "Gồm CLS và SEP", "ctx", ".54,.34")) +
    `<div class="short-scroll">${chips(t.pieces, i => pieceRole(t, i), i => i, true)}</div>`,
    heading("Cặp thực thể", c.domain.toUpperCase()) +
    detail(`<span class="head">Head · [${c.head.join(", ")})</span>`, head, "head", .17) +
    detail(`<span class="tail">Tail · [${c.tail.join(", ")})</span>`, tail, "tail", .25) +
    heading("Quan hệ được chọn", `${ranked.length} ứng viên`, .72) +
    `<div class="winner-row" data-reveal=".78"><div class="outcome ctx">${breakLabel(relation(ranked[0].label))}</div><small class="mono">${relation(ranked[0].label) !== ranked[0].label
      ? `${escape(ranked[0].label)} · ` : ""}${fixed(ranked[0].score)}</small></div>` +
    (c.gold ? detail("Nhãn chuẩn", breakLabel(optionLabel(c.gold))) : detail("Nguồn", "Câu tùy chỉnh"))
  );
}

function bert({t}) {
  const [h, tail] = t.markers;
  const source = (label, index, css) => ({name: `${label}[${index}]`, values: t.hidden[index], css});
  const entityRows = (list, css) => list.slice(0, 2).map(i => source(escape(t.pieces[i]), i, css));
  return columns(
    heading("Marker mở → context", "BERT · hidden state tầng 12") +
    flow(node("# và @", `H[${h}], H[${tail}]`), arrow(".03,.3"),
      node("Nối vector", "768 + 768", "ctx", ".18,.27"), arrow(".35,.32"),
      node("Lớp tuyến tính", "1536 → 768", "ctx", ".53,.38")) +
    vectors([source("#", h, "head"), source("@", tail, "tail"), row("Context x", t.raw, "ctx", ".58,.32")]) +
    detail("Chuẩn context trước chiếu", `‖x‖ = ${fixed(t.raw.norm)}`, "ctx"),
    heading("Token thực thể → MaxPool + tanh", "8 / 768 tọa độ") +
    vectors([...entityRows(t.head, "head"), row("Head max", t.head_pooled, "head", ".20,.25"),
      row("Head tanh", t.head_final, "head", ".49,.28"),
      ...entityRows(t.tail, "tail"), row("Tail max", t.tail_pooled, "tail", ".20,.25"),
      row("Tail tanh", t.tail_final, "tail", ".49,.28")], true) +
    `<p class="caption" data-reveal=".70">Head ${t.head.length} và tail ${t.tail.length} WordPiece. Bảng hiện tối đa hai hàng đầu mỗi span.</p>`
  );
}

function description({protos, label, branch}) {
  const selected = protos[branch];
  const texts = protos.map((p, i) => `<div class="role-text ${roles[i]}" data-reveal="${.1 + i * .1}"><strong>${names[i]}</strong><span>${escape(p.text)}</span></div>`).join("");
  return columns(
    heading("Ba chuỗi mô tả", escape(optionLabel(label))) + texts +
    flow(node("Mô tả", "3 chuỗi độc lập"), arrow(".02,.28"),
      node("Sentence-BERT", "stsb-bert-base", roles[branch], ".19,.32"),
      arrow(".43,.35"), node("Mean pooling", "mask → 768 chiều", roles[branch], ".65,.27")),
    heading(`WordPiece · ${names[branch]}`, `${selected.ids.length} token`, .30) +
    `<div class="short-scroll">${chips(selected.pieces, () => roles[branch], i => selected.ids[i], true)}</div>` +
    vectors([row(names[branch], selected, roles[branch], ".73,.24")], false, .69) +
    detail("Chuẩn vector mô tả", fixed(selected.norm), roles[branch])
  );
}

function aggregate({t, tokenIndex, coordinate}) {
  const chosen = t.attention.map((value, i) => ({value, i})).sort((a, b) => b.value - a.value).slice(0, 6);
  if (!chosen.some(item => item.i === tokenIndex)) chosen.push({value:t.attention[tokenIndex], i:tokenIndex});
  const token = escape(t.pieces[tokenIndex]);
  const limit = Math.min(1, Math.max(.1, Math.ceil(chosen[0].value * 10) / 10));
  return `<div class="attention-grid">${lane(
    heading("Phân bố trọng số gom", `Top 6 / ${t.pieces.length} token`) +
    chart(chosen.map(({value, i}, order) => ({
      value, name:`<span class="mono">${i} · ${escape(t.pieces[i])}</span>`, css:"common",
      attrs:`data-token="${i}"`, selected:i === tokenIndex, phase:`${.1 + .025 * order},.51`,
    })), {limit, signed:false, className:"attention-row", label:"Trọng số softmax của query gom"}) +
    `<p class="caption" data-reveal=".64">Chọn một hàng hoặc một WordPiece để xem đóng góp.</p>`
  )}${lane(
    heading(`Đóng góp của ${token}`, `WordPiece ${tokenIndex}`, .19) +
    detail("Tích vô hướng q · Hⱼ", fixed(t.logit[tokenIndex]), "common", .25) +
    `<div class="math-equation multiply" data-reveal=".33">
      <span class="formula-number common">${fixed(t.attention[tokenIndex])}</span> ×
      <span class="formula-number">${fixed(t.hidden[tokenIndex][coordinate])}</span> =
      <span class="formula-number common" data-reveal=".48" data-phase=".48,.20">${fixed(t.attention[tokenIndex] * t.hidden[tokenIndex][coordinate])}</span>
    </div><p class="caption" data-reveal=".56">aⱼ × Hⱼ[${coordinate}] · đóng góp tại tọa độ đang chọn</p>` +
    vectors([row("Query q", t.query, "neutral"), row("Tổng x*", t.common, "common", ".6,.34")]) +
    detail("Tổng trọng số mọi token", fixed(t.attention.reduce((a, b) => a + b, 0)), "common")
  )}</div>`;
}

function projectionPlot(t) {
  const [parallel, kept] = t.plane;
  // A common data scale preserves the direction and length ratios in this plane.
  const scale = Math.min(200 / Math.max(Math.abs(parallel), 1), 144 / Math.max(Math.abs(kept), 1));
  const ox = 267, oy = 172;
  const x = ox + parallel * scale, y = oy - kept * scale;
  const line = (a, b, c, d, color, phase, extra = "") => `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}"
      stroke="var(--${color})" pathLength="1" data-phase="${phase}" class="vector" ${extra}/>`;
  const right = parallel >= 0;
  return `<svg class="plot" data-reveal=".07" viewBox="0 0 534 207" role="img" aria-label="Phân rã context trên mặt phẳng của thành phần chung và phần dư">
    <defs>${["ctx","common","muted"].map(color => `<marker id="ar-${color}" viewBox="0 0 10 10" refX="8" refY="5"
      markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="var(--${color})"/></marker>`).join("")}</defs>
    <path class="axis" d="M20 ${oy}H514 M${ox} 14V190" fill="none"/>
    <path class="guide" data-reveal=".25" d="M${ox} ${y}H${x}V${oy}" fill="none"/>
    ${line(ox, oy, x, y, "muted", ".02,.25", 'marker-end="url(#ar-muted)"')}
    ${line(ox, oy, x, oy, "common", ".25,.33", 'marker-end="url(#ar-common)"')}
    ${line(ox, oy, ox, y, "ctx", ".55,.35", 'marker-end="url(#ar-ctx)"')}
    <circle cx="${ox}" cy="${oy}" r="3" fill="var(--text)"/>
    <text data-reveal=".25" x="511" y="193" text-anchor="end">Hướng x*</text>
    <text data-reveal=".55" x="${ox + (right ? -12 : 12)}" y="18" text-anchor="${right ? "end" : "start"}">Hướng phần dư</text>
    <text data-reveal=".14" x="${x + (right ? 10 : -10)}" y="${Math.max(18, y - 6)}" text-anchor="${right ? "start" : "end"}" style="fill:var(--ctx)">x</text>
  </svg>`;
}

function projection({t, useProjection, projectionWinners}) {
  return columns(
    heading("Phân rã vector context", "Tỉ lệ chiều dài giữ nguyên") + projectionPlot(t) +
    `<div class="projection-stats"><span class="common" data-reveal=".39">Dọc x* <b class="mono">${fixed(t.plane[0])}</b></span>
      <span class="ctx" data-reveal=".67">Trực giao <b class="mono">${fixed(t.plane[1])}</b></span>
      <span class="muted" data-reveal=".75">r · x* <b class="mono">${fixed(t.orthogonal_dot, 6)}</b></span></div>`,
    heading("Tách và chuẩn bị nhánh context", "8 / 768 tọa độ") +
    vectors([row("x", t.raw, "ctx"), row("Bỏ đi", t.removed, "common", ".18,.28"),
      row("Phần dư r", t.residual, "neutral", ".42,.26"),
      row("Chiếu lên r", t.projected, "ctx", ".57,.25"), row("Sau tanh", t.context, "ctx", ".73,.22")], true) +
    detail("‖Phần bị loại‖ / ‖x‖", fixed(t.removed.norm / (t.raw.norm || 1)), "common") +
    `<div class="ablation" data-reveal=".85">${projectionWinners.map(({label, score}, i) =>
      `<div class="${Boolean(i) !== useProjection ? "active" : ""}"><small>${i ? "Tắt phép chiếu" : "Có phép chiếu"}</small>
        <strong>${breakLabel(relation(label))}</strong><span class="mono">${fixed(score)}</span></div>`).join("")}</div>`
  );
}

function matching({t, label, protos, scores, branch, useProjection}) {
  const selected = scores.find(item => item.label === label);
  const context = useProjection ? t.context : t.unprojected;
  const branches = [context, t.head_final, t.tail_final];
  return columns(
    heading("Cùng vai trò, cùng hệ tọa độ", escape(optionLabel(label))) +
    roles.map((role, i) => flow(
      node(names[i], "vector câu · 768", role),
      arrow(`${i * .15 + .05},.31`),
      node("Cosine", fixed(selected.parts[i]), role, `${i * .15 + .27},.33`),
      arrow(`${i * .15 + .05},.31`, true), node(names[i], "vector mô tả · 768", role),
    )).join("") +
    vectors([row("Câu", branches[branch], roles[branch]), row("Mô tả", protos[branch], roles[branch])]),
    heading("Độ tương đồng theo nhánh", "Trục chung [−1, 1]") +
    chart(selected.parts.map((value, i) => ({name:names[i], value, css:roles[i], phase:`${i * .16 + .21},.36`}))) +
    `<p class="caption" data-reveal=".72">Bảng đối chiếu đang hiện nhánh ${names[branch]}.</p>`,
    true
  );
}

function weighting({label, scores, ranked, alpha}) {
  const selected = scores.find(item => item.label === label);
  const weights = [1 - 2 * alpha, alpha, alpha];
  const limit = Math.max(.1, Math.ceil(Math.max(...scores.flatMap(item => item.contributions.map(Math.abs))) * 10) / 10);
  return columns(
    heading("Nhân trọng số và cộng", escape(optionLabel(label))) +
    `<table class="math-table weight-table"><thead data-reveal=".08"><tr><th scope="col">Nhánh</th><th scope="col">Cosine</th>
      <th scope="col">Trọng số</th><th scope="col">Đóng góp</th></tr></thead>
      <tbody>${names.map((name, i) => `<tr class="${roles[i]}" data-reveal="${.12 + i * .13}"><td>${name}</td><td>${fixed(selected.parts[i])}</td>
       <td>× ${fixed(weights[i], 2)}</td><td class="value" data-phase="${.22 + i * .13},.22"
         data-reveal="${.22 + i * .13}">${fixed(selected.contributions[i])}</td></tr>`).join("")}</tbody></table>` +
    `<div class="math-equation sumline" data-reveal=".60">${selected.contributions.map((v,i) => `<span class="${roles[i]}">${fixed(v)}</span>`).join(" + ")}
       = <strong class="ctx" data-reveal=".77" data-phase=".77,.18">${fixed(selected.score)}</strong></div>`,
    heading("Đóng góp theo vai trò", `Top hiện tại · ${escape(relation(ranked[0].label))}`, .66) +
    chart(selected.contributions.map((value, i) => ({name:names[i], value, css:roles[i], phase:`${.22 + i * .13},.22`})), {limit}) +
    detail("Điểm dùng để xếp hạng", fixed(selected.score), "ctx", .84),
    true
  );
}

function ranking({c, ranked, scores}) {
  const first = ranked[0], second = ranked[1], gold = scores.find(item => item.label === c.gold);
  const delta = gold?.contributions.map((value, i) => first.contributions[i] - value);
  const status = !c.gold ? "Câu tùy chỉnh" : first.label === c.gold ? "Khớp nhãn gốc" : "Khác nhãn gốc";
  const statusClass = c.gold ? first.label === c.gold ? "status-good" : "status-bad" : "muted";
  return columns(
    heading("Xếp hạng ứng viên", `${ranked.length} nhãn · trục chung [−1, 1]`) +
    chart(ranked.map((item, i) => ({
      name:`<span class="mono">${i + 1} · ${breakLabel(optionLabel(item.label))}</span>`, value:item.score,
      css:i === 0 ? "ctx" : "neutral", attrs:`data-relation="${escape(item.label)}"`, selected:i === 0,
      phase:`${.08 + Math.min(i, 6) * .05},.41`,
    })), {className:"rank-chart", label:"Điểm xếp hạng quan hệ"}),
    heading("Argmax", status, .61) +
    `<div class="winner-row" data-phase=".65,.30" data-reveal=".65"><small class="${statusClass}">${status}</small>
      <div class="outcome ctx">${escape(relation(first.label))}</div><small class="mono">${escape(first.label)} · ${fixed(first.score)}</small></div>` +
    (second ? detail("Cách hạng 2", fixed(first.score - second.score)) : "") +
    (c.gold ? detail("Nhãn gốc", escape(optionLabel(c.gold))) : "") +
    (c.gold && !gold ? `<p class="mismatch" data-reveal=".81">Nhãn gốc đang nằm ngoài tập ứng viên.</p>` : "") +
    (gold && first.label !== gold.label ? heading("Đóng góp vào chênh lệch với nhãn gốc", fixed(first.score - gold.score), .82) +
      `<div class="math-equation" data-reveal=".86">${delta.map((value, i) => `<span class="${roles[i]}">${names[i]} ${fixed(value)}</span>`).join(" + ")}</div>` : "")
  );
}

export const scenes = [
  ["Input", "WordPiece và marker thực thể", "Chọn một câu, kiểm tra cặp head/tail và chuỗi BERT nhận.", "§3.2.2 · entity_spans.py", tokenize],
  ["BERT", "Mã hóa câu qua BERT", "Marker mở tạo context. Token trong từng span tạo vector thực thể.", "Eq. 1–4 · model.py", bert],
  ["SBERT", "Mã hóa mô tả quan hệ", "Context và hai template thực thể được mã hóa thành ba vector độc lập.", "§3.2.1 · data_process.py", description],
  ["Gom", "Gom thành phần chung", "Query học được chấm từng hidden state, softmax rồi lấy tổng có trọng số.", "Eq. 5–6 · dot_attention", aggregate],
  ["Chiếu", "Tách phần context", "Chiếu lên hướng chung, trừ thành phần đó rồi đưa phần giữ lại qua tanh.", "Eq. 9–11 · emb_proj", projection],
  ["Cosine", "So khớp ba nhánh", "Mỗi vector của câu đi với vector mô tả cùng vai trò.", "Eq. 12 · evaluation.py", matching],
  ["Cộng", "Cộng điểm có trọng số", "Thay α để xem từng nhánh tác động đến điểm quan hệ.", "Eq. 12 · evaluation.py", weighting],
  ["Xếp hạng", "Xếp hạng và chọn quan hệ", "So sánh trên cùng trục điểm và kiểm tra nhãn gốc của ca.", "§3.4 · argmax", ranking],
];
