import {escape, optionLabel} from "./pipeline.js";

export const $ = id => document.getElementById(id);
export const option = (value, label, selected = false) =>
  `<option value="${escape(value)}"${selected ? " selected" : ""}>${escape(label)}</option>`;
export const contains = (span, index) => !!span && index >= span[0] && index < span[1];

export function rankings(trace, selection, alpha, defaultAlpha, projection = true) {
  const f = Math.fround;
  const scores = [...selection].map(label => {
    const saved = trace.scores[label];
    const parts = [saved.cosines[projection ? 0 : 3], ...saved.cosines.slice(1, 3)];
    const weights = [1 - 2 * alpha, alpha, alpha];
    const contributions = parts.map((value, i) => f(value * f(weights[i])));
    const score = projection && alpha === defaultAlpha
      ? saved.score : f(f(contributions[0] + contributions[1]) + contributions[2]);
    return {label, parts, contributions, score};
  });
  return {scores, ranked:[...scores].sort((a, b) => b.score - a.score)};
}

export const fingerprint = input => JSON.stringify([input.sentence, input.head, input.tail]);

export function makeProfile(study, domain) {
  const presets = study.cases.filter(item => item.domain === domain);
  const cards = presets.map(base => ({
    id:base.id, base, sentence:[...base.sentence], head:[...base.head], tail:[...base.tail],
    gold:base.gold, published:base, saved:fingerprint(base), active:true,
  }));
  return {domain, cards, candidates:new Set(presets[0].candidates), alpha:study.alpha, projection:true};
}

export function markedText(input) {
  return input.sentence.map((word, index) => {
    const head = contains(input.head, index), tail = contains(input.tail, index);
    const role = head && tail ? "both" : head ? "head" : tail ? "tail" : "";
    const space = index && !/^(?:[.,;:!?%)\]]|['’])/u.test(word) ? " " : "";
    return `${space}<span class="${role}">${escape(word)}</span>`;
  }).join("");
}

export const entity = (input, role) => input.sentence.slice(...input[role]).join(" ");
export const labels = (ids, selected) => ids.map(id => option(id, optionLabel(id), id === selected)).join("");
