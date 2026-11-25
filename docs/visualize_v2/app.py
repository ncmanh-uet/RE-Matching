"""Standalone Streamlit visualization for the concepts in RE-Matching."""

from collections import Counter
from html import escape
import json
from math import acos, degrees, hypot
from pathlib import Path

# Complete pandas initialization before Altair validates its first chart schema.
from pandas import DataFrame
import altair as alt
import streamlit as st

from examples import EXAMPLES, activate, cosine, embed, pretty, rank, weights


ROOT = Path(__file__).resolve().parents[2]
PARTS = ("Head", "Tail", "Ngữ cảnh")
COLORS = ("#af651e", "#2d729e", "#228572")
SECTIONS = ("Input → output", "Pipeline", "Ba nhánh so khớp", "Lọc ngữ cảnh", "Train / validation / test")
STAGES = ("Token & mask", "BERT câu", "SBERT mô tả", "Attention q", "Phép chiếu", "Ba cosine", "Argmax")
PALETTE = alt.Scale(domain=list(PARTS), range=list(COLORS))


def sentence(example):
    st.markdown(f"{example.before}:orange-background[**{example.head}**]"
                f"{example.between}:blue-background[**{example.tail}**]{example.after}")
    st.caption("Head màu cam · Tail màu xanh dương")


def data_chart(rows):
    return alt.Chart(alt.Data(values=rows))


def vector_plot(vectors, *, limit, height=200):
    origin_x, origin_y = 118, 113
    scale = 87 / limit
    paths = []
    markers = []
    for i, (name, (x, y), color) in enumerate(vectors):
        markers.append(
            f'<marker id="tip{i}" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">'
            f'<path d="M0 0 L7 3.5 L0 7z" fill="{color}"/></marker>'
        )
        paths.append(
            f'<line x1="{origin_x}" y1="{origin_y}" x2="{origin_x + x * scale}" y2="{origin_y - y * scale}" '
            f'stroke="{color}" stroke-width="2.5" marker-end="url(#tip{i})"><title>{escape(name)}</title></line>'
        )
    diagram = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 236 230">'
        '<title>Hướng vector trên hai trục có cùng tỷ lệ</title>'
        '<rect width="236" height="230" rx="10" fill="#f7fafb"/>'
        f'<defs>{"".join(markers)}</defs>'
        '<path d="M20 113 H216 M118 15 V211" fill="none" stroke="#9aaab6"/>'
        '<text x="170" y="131" font-size="11" fill="#485869">Chiều 1</text>'
        '<text x="123" y="23" font-size="11" fill="#485869">Chiều 2</text>'
        + "".join(paths) + '</svg>'
    )
    st.image(diagram, width=height + 35)


def contributions(rows):
    points = [{"Ứng viên": row["label"], "Nhánh": name, "Điểm": score}
              for row in rows for name, score in zip(PARTS, row["parts"])]
    st.altair_chart(data_chart(points).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Điểm:Q", title="Đóng góp có trọng số (điểm)", stack="zero"),
        y=alt.Y("Ứng viên:N", sort=[row["label"] for row in rows], title=None),
        color=alt.Color("Nhánh:N", scale=PALETTE),
        tooltip=["Ứng viên:N", "Nhánh:N", alt.Tooltip("Điểm:Q", format=".4f")],
    ).properties(height=140))


def ranking_table(rows, gold):
    table = DataFrame([{"Quan hệ": row["label"], "Nhãn chuẩn": row["label"] == gold,
                        **{name: f"{value:.4f} → {part:.4f}" for name, value, part in
                           zip(PARTS, row["scores"], row["parts"])},
                        "Tổng điểm": round(row["total"], 4)} for row in rows])
    st.dataframe(table, hide_index=True)


def view_input(example, state):
    choices = ("1. Câu và cặp thực thể", "2. Quan hệ ứng viên", "3. Chấm điểm", "4. Bộ ba đầu ra")
    step = st.segmented_control("Bước minh họa", range(4), format_func=choices.__getitem__, required=True, default=0)
    sentence(example)
    rows = rank(example, state)
    winner = rows[0]["label"]
    if step == 0:
        left, right = st.columns(2)
        left.metric("Head", example.head)
        right.metric("Tail", example.tail)
        st.write("Bài toán chọn một nhãn quan hệ có chiều từ head đến tail. Cặp thực thể được cung cấp cùng câu.")
    elif step == 1:
        st.dataframe([{"Ứng viên": r.label, "Mô tả": r.meaning} for r in example.candidates], hide_index=True)
        st.write("Ở bài toán zero-shot, quan hệ test có mô tả để so khớp và nằm ngoài tập nhãn huấn luyện.")
    elif step == 2:
        contributions(rows)
        ranking_table(rows, example.gold)
    else:
        st.subheader(f"{example.head} → {winner} → {example.tail}")
        status = st.success if winner == example.gold else st.warning
        status(f"Nhãn dự đoán: {winner} · Nhãn chuẩn: {example.gold}")
    st.button("Xem pipeline của ví dụ này", on_click=lambda: st.session_state.update(section="Pipeline"))


def view_tokens(example, state):
    sentence(example)
    st.code(" ".join(text for text, _ in state["tokens"]), language=None)
    st.dataframe([{"Vị trí": i, "Token": token, "Mask thực thể": role if role in ("head", "tail") else "",
                   "Mask marker": role if role.startswith("mở") else "", "Attention mask": 1}
                  for i, (token, role) in enumerate(state["tokens"])], hide_index=True, height=270)
    st.caption("Dãy token được rút gọn để minh họa. Mã nguồn tokenizer dùng WordPiece.")


def view_bert(example, state):
    st.subheader("Token đi qua BERT thành ma trận hidden state")
    cells = [{"token": f"{i} · {token}", "chiều": f"H{j + 1}", "giá trị": value}
             for i, ((token, _), vector) in enumerate(zip(state["tokens"], state["states"]))
             for j, value in enumerate(vector)]
    heatmap = data_chart(cells).encode(
        x=alt.X("token:N", sort=list(dict.fromkeys(cell["token"] for cell in cells)), title=None,
                axis=alt.Axis(labelAngle=-55)), y=alt.Y("chiều:N", title=None),
        tooltip=["token:N", "chiều:N", "giá trị:Q"],
    )
    st.altair_chart((heatmap.mark_rect().encode(color=alt.Color("giá trị:Q", scale=alt.Scale(domain=[-1, 1], scheme="redblue")))
                     + heatmap.mark_text().encode(text=alt.Text("giá trị:Q", format=".1f"),
                                                  color=alt.condition("abs(datum['giá trị']) > 0.65",
                                                                      alt.value("white"), alt.value("#263849"))))
                    .properties(height=120))
    columns = st.columns(3)
    for col, label, text, values in zip(
            columns, PARTS, (f"{example.head} → pool → tanh", f"{example.tail} → pool → tanh", "# và @ mở đầu → ghép → Linear"),
            (state["head"], state["tail"], example.raw)):
        with col.container(border=True):
            st.markdown(f"**{label}**")
            st.caption(text)
            st.code(pretty(values), language=None)
    with st.expander("Công thức và đầu vào của phép Linear"):
        st.latex(r"x^h=\tanh(\max_j(m_j^h H_j)),\quad x^t=\tanh(\max_j(m_j^t H_j))")
        st.latex(r"x=W[\operatorname{pool}(\#);\operatorname{pool}(@)]+b")
        st.write(f"Hai vector marker sau pool được ghép thành {pretty(state['markers'])}. Mask nhân 0 ngoài span trước khi lấy max.")


def view_sbert(relation):
    steps = ("Nhận mô tả", "Tách các trường", "Tạo chuỗi kiểu", "Nhúng bằng SBERT")
    step = st.segmented_control("Bước SBERT", steps, default=steps[0], required=True)
    if step == steps[0]:
        st.info(f"{relation.label} · {relation.meaning}")
        st.write("Nhánh này mã hóa thông tin của quan hệ ứng viên.")
        return
    fields = (relation.head_types, relation.tail_types, (relation.meaning,))
    for col, label, words, vector in zip(st.columns(3), PARTS, fields, relation.vectors):
        with col.container(border=True):
            st.markdown(f"**{label}**")
            if step == steps[1]:
                for word in words:
                    st.badge(word)
            else:
                text = "the entity types including " + " and ".join(words) if label != "Ngữ cảnh" else words[0]
                st.write(text)
                if step == steps[3]:
                    st.caption("↓ Sentence-BERT")
                    st.code(pretty(vector), language=None)
    if step == steps[1]:
        st.caption("Bản ghi cung cấp sẵn hai trường kiểu thực thể và một trường mô tả.")
    elif step == steps[3]:
        st.latex(r"d^h=\mathrm{SBERT}(text_h),\quad d^t=\mathrm{SBERT}(text_t),\quad d=\mathrm{SBERT}(description)")


def view_attention(state):
    steps = ("Chấm điểm token", "Chuẩn hóa softmax", "Cộng vector có trọng số")
    step = st.segmented_control("Bước Attention q", steps, default=steps[0], required=True)
    index = steps.index(step)
    if index < 2:
        key, scale, label = (("logits", 1, "Điểm tích vô hướng"), ("attention", 100, "Trọng số (%)"))[index]
        rows = [{"Token": f"{i} · {token}", "Vai trò": role, "Giá trị": value * scale}
                for i, ((token, role), value) in enumerate(zip(state["tokens"], state[key]))]
        st.altair_chart(data_chart(rows).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("Token:N", sort=[row["Token"] for row in rows], title=None, axis=alt.Axis(labelAngle=-50)),
            y=alt.Y("Giá trị:Q", title=label), color=alt.Color("Vai trò:N"),
            tooltip=["Token:N", alt.Tooltip("Giá trị:Q", format=".3f")]).properties(height=220))
        if index == 0:
            st.write(f"Query q = {pretty(state['query'])}")
            st.latex(r"z_j = q \cdot H_j + mask_j")
        else:
            st.metric("Tổng trọng số của mọi token", f"{sum(state['attention']):.0%}")
            st.latex(r"a_j=\frac{\exp(z_j)}{\sum_k\exp(z_k)}")
        return
    rows = [{"Chiều": f"H{i + 1}", "Thành phần": value, "Token": f"{n} · {token}"}
            for n, ((token, _), term) in enumerate(zip(state["tokens"], state["terms"]))
            for i, value in enumerate(term)]
    st.altair_chart(data_chart(rows).mark_bar().encode(x=alt.X("Thành phần:Q", title="Đóng góp vào x*", stack="zero"),
                    y="Chiều:N", color=alt.Color("Token:N", legend=None),
                    tooltip=["Token:N", "Chiều:N", alt.Tooltip("Thành phần:Q", format=".4f")]).properties(height=105))
    st.metric("Vector x*", pretty(state["common"]))
    st.latex(r"x^*=\sum_j a_jH_j")


def view_projection(example, state):
    vector_plot([("x · ban đầu", example.raw, "#405268"), ("x̂ · phần trừ", state["removed"], COLORS[0]),
                 ("r · phần dư", state["residual"], COLORS[2])], limit=1.4)
    st.caption("Xanh xám · x ban đầu. Cam · x̂ bị trừ. Xanh lá · r còn lại.")
    st.latex(r"\hat{x}=\frac{x\cdot x^*}{\max(x^*\cdot x^*,\epsilon)}x^*,\qquad r=x-\hat{x}")
    st.write(f"Hướng x* = {pretty(state['common'])}. Repo dùng phép chiếu thứ hai rồi tanh, "
             f"thu được xᵖ = {pretty(state['context'])}. Trên hình là r trước tanh.")


def view_cosines(example, state, relation, alpha, filtered):
    context = state["context"] if filtered else activate(example.raw)
    vectors = (state["head"], state["tail"], context)
    row = next(row for row in rank(example, state, alpha, filtered) if row["label"] == relation.label)
    st.caption("Đoạn xanh xám biểu diễn hướng vector câu. Đoạn xanh lá ngắn hơn biểu diễn hướng vector mô tả.")
    for col, part, a, b, score, w, points in zip(
            st.columns(3), PARTS, vectors, relation.vectors, row["scores"], weights(alpha), row["parts"]):
        with col:
            st.markdown(f"**{part}**")
            # The description segment is shortened so coincident directions remain visible.
            vector_plot([("Câu", tuple(x / hypot(*a) for x in a), "#405268"),
                         ("Mô tả", tuple(.72 * x / hypot(*b) for x in b), COLORS[2])], limit=1.12, height=155)
            st.metric("Góc giữa hai hướng", f"{degrees(acos(max(-1, min(1, score)))):.1f}°")
            st.caption(f"cos = {score:.4f} · × {w:.2f} → {points:.4f} điểm")
    st.latex(r"s=\alpha\cos(x^h,d^h)+\alpha\cos(x^t,d^t)+(1-2\alpha)\cos(x^p,d)")
    st.write(f"Tổng điểm cho **{relation.label}** là **{row['total']:.4f}**.")


def view_argmax(example, state, alpha, filtered):
    rows = rank(example, state, alpha, filtered)
    winner = rows[0]
    gold = next(row for row in rows if row["label"] == example.gold)
    opponent = next(row for row in rows if row["label"] != example.gold)
    status = st.success if winner == gold else st.warning
    status(f"Dự đoán {winner['label']} · Nhãn chuẩn {example.gold}")
    delta = [a - b for a, b in zip(opponent["parts"], gold["parts"])]
    st.altair_chart(data_chart([{"Nhánh": name, "Chênh lệch": score} for name, score in zip(PARTS, delta)])
                    .mark_bar().encode(x=alt.X("Chênh lệch:Q", title="Đối thủ − nhãn chuẩn (điểm)"),
                                       y=alt.Y("Nhánh:N", sort=list(PARTS)),
                                       color=alt.Color("Nhánh:N", scale=PALETTE, legend=None),
                                       tooltip=["Nhánh:N", alt.Tooltip("Chênh lệch:Q", format=".4f")]).properties(height=120))
    st.write(f"**{opponent['label']} − {example.gold}**: " +
             " · ".join(f"{name} {score:+.4f}" for name, score in zip(PARTS, delta)))
    without = rank(example, state, alpha, False)[0]["label"]
    after = rank(example, state, alpha, True)[0]["label"]
    st.caption(f"Nhãn đứng đầu trước → sau chiếu: {without} → {after}.")
    ranking_table(rows, example.gold)


def view_pipeline(example, state):
    step = st.segmented_control("Công đoạn", range(len(STAGES)), format_func=lambda i: f"{i + 1}. {STAGES[i]}",
                                default=1, required=True)
    relation = next(r for r in example.candidates if r.label == example.gold)
    if step in (2, 5):
        relation = st.selectbox("Quan hệ ứng viên", example.candidates,
                                index=example.candidates.index(relation), format_func=lambda r: r.label)
    if step in (5, 6):
        left, right = st.columns(2, vertical_alignment="bottom")
        alpha = left.slider("Trọng số thực thể α", 0., .5, .33, .01, key="pipeline_alpha")
        filtered = right.toggle("Dùng context sau chiếu", value=True, key="projection_switch")
        if step == 5:
            view_cosines(example, state, relation, alpha, filtered)
        else:
            view_argmax(example, state, alpha, filtered)
    else:
        renderers = (lambda: view_tokens(example, state), lambda: view_bert(example, state),
                     lambda: view_sbert(relation), lambda: view_attention(state), lambda: view_projection(example, state))
        renderers[step]()
    with st.expander("Trong huấn luyện, q và BERT học từ đâu?"):
        st.write("GRL giữ nguyên x* ở lượt đi và đảo gradient ở lượt về, nên q học làm khó bộ phân loại nhãn seen. "
                 "Repo dùng detach ở nhánh tổng hợp. Matching loss vẫn cập nhật q qua phép chiếu.")
        st.latex(r"L=\mathrm{mean}\!\left[\max(0,\gamma-s^++s^-)+\mathrm{CE}\right]")
        st.caption("Khi suy luận, mô hình dùng cosine có trọng số và chọn ứng viên cao điểm nhất.")


def view_matching(example, state):
    alpha = st.slider("Trọng số thực thể α", 0., .5, .33, .01)
    filtered = st.toggle("Dùng context sau chiếu", True)
    sentence(example)
    rows = rank(example, state, alpha, filtered)
    st.metric("Ứng viên đứng đầu", rows[0]["label"])
    contributions(rows)
    ranking_table(rows, example.gold)


def view_filter():
    placeholder = st.container()
    noise = st.slider("Thành phần theo hướng cần loại", 0., 3., 1.8, .1)
    before, after, description = (noise, 2), (0, 2), (0, 1)
    with placeholder:
        for col, caption, values in zip(st.columns(2), ("Trước lọc", "Sau lọc"), (before, after)):
            with col:
                st.subheader(caption)
                vector_plot([("Câu", values, "#405268"), ("Hướng d", description, COLORS[1])], limit=3.2)
                st.metric("Cosine với d", f"{cosine(values, description):.3f}")
        st.caption("Xanh xám · vector câu. Xanh dương · hướng quan hệ d.")
    st.write(f"Ví dụ chọn x* = (1, 0). Phép chiếu trừ ({noise:.1f}, 0) và giữ (0, 2).")
    st.latex(r"x^p=x-\operatorname{Proj}(x,x^*)")
    st.caption("Hình giả định đã biết hướng cần loại. Trong pipeline RE-Matching, hướng đó do q tổng hợp từ hidden states.")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Đang đọc dữ liệu trong repo…")
def dataset_summary(dataset):
    folder = ROOT / "data" / dataset
    rows = read_json(folder / f"{dataset}_dataset.json")
    counts = Counter(row["relation"] for row in rows)
    samples = {}
    for row in rows:
        samples.setdefault(row["relation"], row)
    descriptions = read_json(folder / "relation_description" / "relation_description_addsynonym_processed.json")
    return counts, samples, {row["relation"]: row for row in descriptions}


def view_split():
    names = {"fewrel": "FewRel", "wikizsl": "Wiki-ZSL"}
    first, second, third = st.columns(3)
    dataset = first.selectbox("Dataset", names, format_func=names.get)
    unseen = second.selectbox("Số quan hệ test m", (5, 10, 15), index=1)
    folder = ROOT / "data" / "rel2id" / f"{dataset}_rel2id"
    prefix = f"{dataset}_rel2id_{unseen}_"
    files = {file.stem.removeprefix(prefix): file for file in sorted(folder.glob(f"{prefix}*.json"))}
    seed = third.selectbox("Relation split", list(files), index=list(files).index("42"))
    split = read_json(files[seed])
    counts, samples, descriptions = dataset_summary(dataset)
    split_names = {"train": "Train", "eval": "Validation", "test": "Test"}
    for col, (key, name) in zip(st.columns(3), split_names.items()):
        col.metric(name, f"{len(split[key])} quan hệ")
        col.caption(f"{sum(counts[rid] for rid in split[key]):,} câu")
    labels = {rid: name for key, name in split_names.items() for rid in split[key]}
    rid = st.selectbox("Xem quan hệ", sorted(labels, key=lambda value: int(value[1:])),
                       format_func=lambda value: f"{value} · {labels[value]}")
    desc = descriptions[rid]
    sample = samples[rid]
    st.write(" ".join(desc["description"]))
    st.caption(f"Head · {' / '.join(desc['h'])} → Tail · {' / '.join(desc['t'])}")
    tokens = [token.replace("[", r"\[").replace("]", r"\]") for token in sample["token"]]
    for role, color in (("h", "orange"), ("t", "blue")):
        start, end = sample[role]["pos"]
        for i in range(start, end):
            tokens[i] = f":{color}-background[{tokens[i]}]" if not tokens[i].startswith(":orange-") else tokens[i]
    st.markdown(" ".join(tokens))
    st.caption("Câu đầu tiên của quan hệ trong dataset. Các nhãn được chia theo quan hệ, mỗi câu theo split của nhãn.")
    st.caption(f"Nguồn trong repo · {files[seed].relative_to(ROOT).as_posix()}")


def main():
    st.set_page_config(page_title="RE-Matching · Visualize v2", layout="wide")
    st.sidebar.title("RE-Matching")
    section = st.sidebar.radio("Nội dung", SECTIONS, key="section")
    st.title(section)
    if section in SECTIONS[:3]:
        st.caption("Ví dụ minh họa với vector 2D.")
        example = st.selectbox("Tình huống", EXAMPLES, format_func=lambda item: item.title, key="example")
        state = embed(example)
        if section == SECTIONS[0]:
            view_input(example, state)
        elif section == SECTIONS[1]:
            view_pipeline(example, state)
        else:
            view_matching(example, state)
    elif section == SECTIONS[3]:
        view_filter()
    else:
        view_split()
    st.sidebar.markdown("[Paper RE-Matching](https://aclanthology.org/2023.acl-long.369/)")


if __name__ == "__main__":
    main()

