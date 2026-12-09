import os, re, base64, html, pickle
from collections import Counter, defaultdict
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

ART_PATH = "outputs/rag_artifacts.pkl"
ABSTAIN = "Informasi tidak ditemukan dalam korpus."
TOKEN_RE = re.compile(r"[a-z0-9]+")
CITE_RE = re.compile(r"\[\s*((?:NA-\d{4}|\d{2,7})(?:\s*,\s*(?:NA-\d{4}|\d{2,7}))*)\s*\]")

try:
    import streamlit as st
    _cache = st.cache_resource
except Exception:                      # dipakai tanpa streamlit (mis. pengujian fungsi)
    st = None
    def _cache(f=None, **kw): return f if f else (lambda g: g)

@_cache(show_spinner=False)
def load_artifacts():
    with open(ART_PATH, "rb") as f: A = pickle.load(f)
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        A["_stemmer"] = StemmerFactory().create_stemmer()
    except Exception:
        A["_stemmer"] = None
    A["_doc_url"] = dict(zip(A["corpus"]["doc_id"], A["corpus"]["url"]))
    return A

A = load_artifacts()

# ------------------------------------------------------------------ retrieval & generation
def tokenize(text):
    t = re.sub(r"[’‘'`ʼ]", "", str(text).lower()); out = []
    for w in TOKEN_RE.findall(t):
        if w in A["stop"] or len(w) <= 1: continue
        if w not in A["stem_cache"]:
            A["stem_cache"][w] = A["_stemmer"].stem(w) if (A["_stemmer"] and len(w) > 3 and not w.isdigit()) else w
        out.append(A["stem_cache"][w])
    return out

def graph_qe(tokens, tau, m, alpha):
    wq = dict(Counter(tokens)); ctx = defaultdict(float); adj = A["graph_adj"]
    for s in [t for t in wq if t in adj]:
        for nb, w in adj[s].items():
            if w >= tau and nb not in wq: ctx[nb] += w
    top = sorted(ctx.items(), key=lambda x: -x[1])[:m]
    for t, s in top: wq[t] = wq.get(t, 0) + alpha * s / top[0][1]
    return wq, [t for t, _ in top]

def rrf(*S, k=60):
    out = np.zeros_like(S[0], dtype=float)
    for s in S:
        r = np.empty_like(s, dtype=int); r[np.argsort(-s)] = np.arange(len(s)); out += 1 / (k + r + 1)
    return out

def search(query, top_k=5):
    qt = tokenize(query); wq, exp = graph_qe(qt, **A["best_g"])
    voc = A["bm25_vocab"]; cols = [voc[t] for t in wq if t in voc]
    qv = sp.csr_matrix(([wq[t] for t in wq if t in voc], ([0] * len(cols), cols)), shape=(1, len(voc)))
    s_bm = np.asarray((qv @ A["bm25_chk_W"]).todense()).ravel()
    tv, idf = A["tfidf_vocab"], A["tfidf_idf"]; cnt = Counter(t for t in qt if t in tv)
    x = sp.csr_matrix(([(1 + np.log(c)) * idf[tv[t]] for t, c in cnt.items()], ([0] * len(cnt), [tv[t] for t in cnt])), shape=(1, len(tv)))
    ql = normalize(A["svd"].transform(normalize(x)))[0]
    s_ls = A["E_lsa_chk"] @ ql
    R = np.argsort(-rrf(s_bm, s_ls))[:top_k]
    c0 = R[0]; cov = len(set(qt) & set(A["chunks"]["tokens"].iloc[c0])) / max(1, len(set(qt)))
    return qt, exp, R, float(s_ls[c0] * cov)

def build_context(R, max_words=900):
    parts, n = [], 0
    for c in R:
        ch = A["chunks"].iloc[c]; d = A["corpus"].iloc[ch["doc_idx"]]; w = len(ch["text"].split())
        if parts and n + w > max_words: break
        parts.append(f"[{d['doc_id']}] ({d['url'] or 'URL tidak tersedia'})\n{ch['text']}"); n += w
    return "\n\n".join(parts)

def extractive_answer(qt, R, n_sent=3):
    q = set(qt); cands = []
    for rank, c in enumerate(R):
        ch = A["chunks"].iloc[c]
        for s in re.split(r"(?<=[\.\?\!])\s+", ch["text"].replace("\n", " ")):
            if 6 <= len(s.split()) <= 60:
                cands.append((len(q & set(tokenize(s))) / max(1, len(q)) - 0.01 * rank, s, ch["doc_id"]))
    cands.sort(key=lambda x: -x[0])
    return "\n".join(f"* {s} [{d}]" for _, s, d in cands[:n_sent])

@_cache(show_spinner=False)
def _client(key):
    from google import genai
    return genai.Client(api_key=key)

def answer(query, top_k=5):
    qt, exp, R, conf = search(query, top_k)
    if conf < A["theta"]:
        return ABSTAIN, "Ditolak: skor retrieval di bawah ambang", qt, exp, R, conf
    key = os.environ.get("GEMINI_API_KEY")
    if key and A.get("gemini_model"):
        try:
            from google.genai import types
            resp = _client(key).models.generate_content(
                model=A["gemini_model"], contents=A["prompt"].format(context=build_context(R), question=query),
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=2048))
            return (resp.text or ABSTAIN), f"LLM · {A['gemini_model']}", qt, exp, R, conf
        except Exception as e:
            return extractive_answer(qt, R), f"Ekstraktif (LLM gagal: {type(e).__name__})", qt, exp, R, conf
    return extractive_answer(qt, R), "Ekstraktif (tanpa API key)", qt, exp, R, conf

def is_abstain(text):
    t = str(text).strip()
    if re.search(r"informasi tidak ditemukan dalam korpus", t, re.I): return True
    first = re.split(r"(?<=[.!?])\s|\n", t)[0]
    soft = re.search(r"^\W*(maaf,?\s*)?(berdasarkan|menurut|dari)\s+(konteks|teks|sumber|informasi)[^.]{0,60}?(tidak|belum)\s+"
                     r"((ada|terdapat|ditemukan)\s+(informasi|pembahasan|penjelasan|jawaban|data|keterangan)|disebutkan|dibahas|dijelaskan)", first, re.I)
    return bool(soft) and not re.search(r"\b(namun|akan tetapi)\b", t, re.I)

# ------------------------------------------------------------------ tampilan
BLUE, YELLOW = "#14497F", "#FFCB05"

def img_b64(path):
    try:
        with open(path, "rb") as f: return base64.b64encode(f.read()).decode()
    except Exception: return None

def md_to_html(text):
    """Konversi markdown sederhana dari LLM ke HTML; sitasi [id] jadi lencana yang bisa diklik."""
    out, in_list = [], None
    for raw in str(text).strip().split("\n"):
        line = html.escape(raw.strip())
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        line = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", line)
        def cite(m):
            ids = [i.strip() for i in m.group(1).split(",")]
            return "".join(f'<a class="cite" href="{A["_doc_url"].get(i) or "#"}" target="_blank">{i}</a>' for i in ids)
        line = CITE_RE.sub(cite, line)
        m_ul, m_ol = re.match(r"^[\*\-•]\s+(.*)", line), re.match(r"^\d+[\.\)]\s+(.*)", line)
        kind = "ul" if m_ul else "ol" if m_ol else None
        if kind != in_list:
            if in_list: out.append(f"</{in_list}>")
            if kind: out.append(f"<{kind}>")
            in_list = kind
        if kind: out.append(f"<li>{(m_ul or m_ol).group(1)}</li>")
        elif line: out.append(f"<p>{line}</p>")
    if in_list: out.append(f"</{in_list}>")
    return "".join(out)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html {{ font-size: 18px !important; }}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea {{ font-family: 'Inter', 'Segoe UI', sans-serif !important; }}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {{ visibility: hidden; height: 0; }}
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {{ visibility: visible !important; display: flex !important; opacity: 1 !important; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button {{ background: #FFFFFF !important; color: {BLUE} !important;
     border: 1.5px solid {BLUE} !important; border-radius: 10px !important; box-shadow: 0 2px 6px rgba(20,73,127,.18) !important; }}
[data-testid="stExpandSidebarButton"] svg, [data-testid="stSidebarCollapsedControl"] svg {{ color: {BLUE} !important; }}
[data-testid="stHeader"] {{ background: transparent; }}
.stApp {{ background: #F4F6FA; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1320px; }}
.topbar {{ background: #FFFFFF; border-radius: 16px; padding: 18px 28px; display: flex; align-items: center;
          justify-content: space-between; box-shadow: 0 1px 3px rgba(20,73,127,.08); border-bottom: 4px solid {YELLOW}; }}
.topbar img.unair {{ height: 78px; }} .topbar img.ftmm {{ height: 58px; }}
.hero {{ margin-top: 18px; background: linear-gradient(120deg, {BLUE} 0%, #0F3A66 100%); color: #FFFFFF; border-radius: 18px;
        padding: 34px 38px 30px; position: relative; overflow: hidden; }}
.hero:after {{ content: ""; position: absolute; right: -70px; top: -70px; width: 260px; height: 260px; border-radius: 50%;
              border: 34px solid rgba(255,203,5,.16); }}
.hero .eyebrow {{ color: {YELLOW}; font-weight: 700; letter-spacing: .12em; font-size: .82rem; text-transform: uppercase; }}
.hero h1 {{ color: #FFFFFF; font-size: 2.3rem; font-weight: 800; margin: .35rem 0 .5rem; line-height: 1.2; padding: 0; }}
.hero p {{ color: rgba(255,255,255,.9); font-size: 1.05rem; max-width: 900px; margin: 0; line-height: 1.55; }}
.stats {{ display: flex; gap: 10px; margin-top: 20px; flex-wrap: wrap; position: relative; z-index: 1; }}
.stat {{ background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.18); border-radius: 999px; padding: 7px 16px; font-size: .9rem; }}
.stat b {{ color: {YELLOW}; }}
.section-title {{ font-weight: 700; color: {BLUE}; font-size: 1.2rem; margin: 30px 0 12px; display: flex; align-items: center; gap: 8px; }}
.section-title:before {{ content: ""; width: 6px; height: 20px; background: {YELLOW}; border-radius: 3px; display: inline-block; }}
div[data-testid="stForm"] {{ background: #FFFFFF; border: 1px solid #E3E8F0; border-radius: 16px; padding: 22px 24px 8px; }}
.stTextInput input {{ border-radius: 12px !important; border: 1.5px solid #D5DDE8 !important; padding: 14px 16px !important; font-size: 1.05rem !important; }}
.stTextInput input:focus {{ border-color: {BLUE} !important; box-shadow: 0 0 0 3px rgba(20,73,127,.12) !important; }}
div[data-testid="stFormSubmitButton"] button, .stButton button[kind="primary"] {{ background: {BLUE} !important; color: #FFFFFF !important;
     border: none !important; border-radius: 12px !important; font-weight: 700 !important; padding: .62rem 1.4rem !important; }}
div[data-testid="stFormSubmitButton"] button:hover {{ background: #0F3A66 !important; }}
.stButton button[kind="secondary"] {{ background: #FFFFFF; color: {BLUE}; border: 1.5px solid #D5DDE8; border-radius: 999px;
     font-size: .92rem; padding: .4rem 1rem; font-weight: 500; }}
.stButton button[kind="secondary"]:hover {{ border-color: {BLUE}; color: {BLUE}; background: #F2F6FB; }}
.answer {{ background: #FFFFFF; border-radius: 16px; padding: 22px 26px; border: 1px solid #E3E8F0; border-left: 6px solid {BLUE};
          line-height: 1.7; color: #1B2430; font-size: 1.08rem; }}
.answer p {{ margin: 0 0 .6rem; }} .answer ul, .answer ol {{ margin: .2rem 0 .7rem 1.2rem; }} .answer li {{ margin-bottom: .35rem; }}
.answer.abstain {{ border-left-color: {YELLOW}; background: #FFFBEA; }}
.answer .abs-title {{ font-weight: 700; color: #7A5B00; font-size: 1.05rem; }}
a.cite {{ display: inline-block; background: {YELLOW}; color: #1B2430 !important; font-weight: 700; font-size: .8rem;
          border-radius: 6px; padding: 1px 8px; margin: 0 2px; text-decoration: none !important; vertical-align: 1px; }}
a.cite:hover {{ background: {BLUE}; color: #FFFFFF !important; }}
.meta {{ display: grid; grid-template-columns: 1fr 1fr 1.4fr; gap: 12px; margin-top: 14px; }}
.tile {{ background: #FFFFFF; border: 1px solid #E3E8F0; border-radius: 14px; padding: 14px 16px; }}
.tile .lbl {{ font-size: .8rem; color: #66758A; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }}
.tile .val {{ font-size: 1.08rem; color: #1B2430; font-weight: 600; margin-top: 4px; }}
.bar {{ height: 8px; background: #E7ECF3; border-radius: 99px; margin-top: 10px; position: relative; }}
.bar .fill {{ height: 8px; background: {BLUE}; border-radius: 99px; }}
.bar .th {{ position: absolute; top: -4px; width: 2px; height: 16px; background: {YELLOW}; }}
.chip {{ display: inline-block; background: #EEF3F9; color: {BLUE}; border-radius: 999px; padding: 4px 12px; margin: 5px 5px 0 0; font-size: .9rem; font-weight: 600; }}
.src {{ background: #FFFFFF; border: 1px solid #E3E8F0; border-radius: 14px; padding: 14px 18px; margin-bottom: 4px; display: flex; gap: 14px; align-items: center; }}
.src .rank {{ background: {BLUE}; color: #FFFFFF; font-weight: 800; border-radius: 10px; min-width: 34px; height: 34px; display: flex; align-items: center; justify-content: center; }}
.src .title {{ font-weight: 600; color: #1B2430; font-size: 1.05rem; }}
.src .sub {{ font-size: .9rem; color: #66758A; margin-top: 2px; }}
.src .sub a {{ color: {BLUE}; font-weight: 600; text-decoration: none; }}
.src .id {{ background: {YELLOW}; color: #1B2430; font-weight: 700; border-radius: 6px; padding: 0 7px; font-size: .82rem; }}
[data-testid="stExpander"] {{ border-radius: 12px !important; border: 1px solid #E3E8F0 !important; background: #FFFFFF; margin-bottom: 12px; }}
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #E3E8F0; }}
.side-h {{ color: {BLUE}; font-weight: 800; font-size: 1.1rem; margin: 6px 0 8px; }}
.step {{ display: flex; gap: 10px; margin-bottom: 14px; font-size: .95rem; color: #333F4D; line-height: 1.45; }}
.step .n {{ background: {YELLOW}; color: #1B2430; font-weight: 800; border-radius: 50%; min-width: 26px; height: 26px; display: flex; align-items: center; justify-content: center; font-size: .85rem; }}
.note {{ background: #F4F6FA; border-radius: 12px; padding: 14px 16px; font-size: .9rem; color: #4A5868; line-height: 1.5; }}
.foot {{ text-align: center; color: #7D8A9C; font-size: .9rem; margin-top: 36px; }}
@media (max-width: 800px) {{ .meta {{ grid-template-columns: 1fr; }} .hero h1 {{ font-size: 1.6rem; }} .topbar img.unair {{ height: 40px; }} .topbar img.ftmm {{ height: 28px; }} }}
</style>
"""

EXAMPLES = {"🍼 Susuan & mahram": "berapa kali susuan yang membuat anak menjadi mahram",
            "📖 Mushaf yang robek": "mendaur ulang lembaran alquran yang sudah robek",
            "🏠 Tinggal dengan mertua": "istri dipaksa suami tinggal serumah dengan mertua",
            "🍛 Resep rendang": "resep rendang daging sapi"}

def main():
    st.set_page_config(page_title="Tanya Jawab IslamQA · FTMM UNAIR", page_icon="📚", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    u, f = img_b64("assets/logo_unair.png"), img_b64("assets/logo_ftmm.png")
    logos = (f'<img class="unair" src="data:image/png;base64,{u}" alt="Universitas Airlangga">' if u else "<b>Universitas Airlangga</b>") + \
            (f'<img class="ftmm" src="data:image/png;base64,{f}" alt="FTMM UNAIR">' if f else "<b>FTMM</b>")
    st.markdown(f'<div class="topbar">{logos}</div>', unsafe_allow_html=True)
    n_doc, n_chk = f'{len(A["corpus"]):,}'.replace(",", "."), f'{len(A["chunks"]):,}'.replace(",", ".")
    model = A.get("gemini_model") or "ekstraktif"
    st.markdown(f"""<div class="hero"><div class="eyebrow">Retrieval-Augmented Generation · Semantic Query Expansion berbasis Graf</div>
        <h1>Asisten Tanya Jawab IslamQA</h1>
        <p>Ajukan pertanyaan dalam bahasa Indonesia. Sistem mencari jawaban di korpus IslamQA, menyusun jawaban hanya dari sumber yang ditemukan,
        menyertakan sitasi, dan memilih tidak menjawab bila buktinya tidak cukup.</p>
        <div class="stats"><span class="stat"><b>{n_doc}</b> dokumen</span><span class="stat"><b>{n_chk}</b> potongan teks</span>
        <span class="stat">LLM <b>{html.escape(model)}</b></span><span class="stat">Bahasa <b>Indonesia</b></span></div></div>""",
        unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="side-h">Cara kerja sistem</div>', unsafe_allow_html=True)
        for i, t in enumerate(["<b>Query expansion berbasis graf.</b> Kata pada pertanyaan diperluas dengan kata yang bermakna dekat dari graf Word2Vec.",
                               "<b>Hybrid retrieval.</b> BM25 dan representasi semantik (LSA) digabung dengan Reciprocal Rank Fusion.",
                               "<b>Generasi ter-grounding.</b> LLM hanya boleh memakai potongan sumber dan wajib menulis ID sumber.",
                               "<b>Abstention.</b> Bila bukti tidak cukup, sistem menjawab “Informasi tidak ditemukan dalam korpus.”"], 1):
            st.markdown(f'<div class="step"><div class="n">{i}</div><div>{t}</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="side-h">Pengaturan</div>', unsafe_allow_html=True)
        k = st.slider("Jumlah potongan sumber (top-k)", 3, 10, 6)
        st.markdown('<div class="note">⚠️ Jawaban disusun otomatis dari korpus IslamQA dan <b>bukan fatwa</b>. '
                    'Untuk keputusan ibadah, rujuk sumber asli dan ulama yang kompeten.</div>', unsafe_allow_html=True)
        st.markdown('<div class="note" style="margin-top:10px">Proyek UAS Kapita Selekta Sains Data · Kelompok 8<br>'
                    'Teknologi Sains Data, FTMM Universitas Airlangga · 2026</div>', unsafe_allow_html=True)

    if "q" not in st.session_state: st.session_state.q = ""
    st.markdown('<div class="section-title">Ajukan pertanyaan</div>', unsafe_allow_html=True)
    with st.form("ask", border=False):
        c1, c2 = st.columns([6, 1])
        q = c1.text_input("Pertanyaan", value=st.session_state.q, placeholder="Contoh: bolehkah membagi bacaan dzikir ke beberapa waktu?",
                          label_visibility="collapsed")
        go = c2.form_submit_button("Tanya", use_container_width=True)
    st.markdown('<div style="font-size:.9rem;color:#66758A;margin:12px 0 6px">Coba contoh:</div>', unsafe_allow_html=True)
    ex = st.columns(len(EXAMPLES))
    for col, (lbl, e) in zip(ex, EXAMPLES.items()):
        if col.button(lbl, use_container_width=True, key=f"ex_{lbl}"):
            st.session_state.q = e; st.rerun()
    if go: st.session_state.q = q
    q = st.session_state.q.strip()
    if not q:
        st.markdown('<div class="foot">Pilih contoh pertanyaan di atas atau ketik pertanyaan Anda sendiri.</div>', unsafe_allow_html=True)
        return

    with st.spinner("Mencari sumber dan menyusun jawaban..."):
        ans, mode, qt, exp, R, conf = answer(q, k)
    abst = is_abstain(ans)
    st.markdown('<div class="section-title">Jawaban</div>', unsafe_allow_html=True)
    if abst:
        st.markdown(f'<div class="answer abstain"><div class="abs-title">Informasi tidak ditemukan dalam korpus</div>'
                    f'<p style="margin-top:6px">Sistem tidak menemukan bukti yang cukup di korpus IslamQA untuk menjawab pertanyaan ini, '
                    f'sehingga memilih tidak menjawab daripada menebak.</p>'
                    + (f'<details><summary style="cursor:pointer;color:#7A5B00">Lihat respons model</summary>{md_to_html(ans)}</details>' if ans.strip() != ABSTAIN else "")
                    + '</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="answer">{md_to_html(ans)}</div>', unsafe_allow_html=True)
    th = A["theta"]; pct = max(0, min(100, conf / max(th * 2.5, 1e-9) * 100)); thp = min(100, th / max(th * 2.5, 1e-9) * 100)
    chips = "".join(f'<span class="chip">{html.escape(t)}</span>' for t in exp) or '<span class="chip">tidak ada</span>'
    st.markdown(f"""<div class="meta">
        <div class="tile"><div class="lbl">Mode jawaban</div><div class="val">{html.escape(mode)}</div></div>
        <div class="tile"><div class="lbl">Skor keyakinan retrieval</div><div class="val">{conf:.3f} <span style="color:#66758A;font-weight:500;font-size:.8rem">ambang {th:.3f}</span></div>
            <div class="bar"><div class="fill" style="width:{pct:.0f}%"></div><div class="th" style="left:{thp:.0f}%"></div></div></div>
        <div class="tile"><div class="lbl">Term ekspansi (Graph QE)</div><div>{chips}</div></div></div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Sumber yang dipakai</div>', unsafe_allow_html=True)
    groups = {}                                   # satu kartu per dokumen, urut sesuai peringkat potongan terbaiknya
    for c in R: groups.setdefault(int(A["chunks"].iloc[c]["doc_idx"]), []).append(c)
    for i, (di, cs) in enumerate(groups.items(), 1):
        d = A["corpus"].iloc[di]
        link = f'<a href="{d["url"]}" target="_blank">Buka di IslamQA ↗</a>' if d["url"] else "URL tidak tersedia"
        n_txt = f" · {len(cs)} potongan" if len(cs) > 1 else ""
        st.markdown(f'<div class="src"><div class="rank">{i}</div><div><div class="title">{html.escape(str(d["judul"]))}</div>'
                    f'<div class="sub"><span class="id">{d["doc_id"]}</span> · {html.escape(str(d["kategori"]))}{n_txt} · {link}</div></div></div>',
                    unsafe_allow_html=True)
        with st.expander("Lihat potongan teks yang dipakai"):
            for j, c in enumerate(cs):
                if j: st.divider()
                st.write(A["chunks"].iloc[c]["text"])
    st.markdown('<div class="foot">Dibangun dengan BM25, Word2Vec Graph QE, LSA, dan Gemini · Data: IslamQA (islamqa.info/id)</div>', unsafe_allow_html=True)

if __name__ == "__main__" and st is not None:
    main()
