"""
Críticas de Filmes — Análise de Sentimento com XLNet
Rodar:  streamlit run app.py
Cartazes: pasta 'posters/' ao lado deste arquivo (nomes definidos em FILMES).
"""

import os
import csv
import base64
from datetime import datetime

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import XLNetTokenizer, XLNetForSequenceClassification

CAMINHO_MODELO = "modelo_xlnet"
ARQUIVO_CSV = "criticas.csv"
PASTA_POSTERS = "posters"
MAX_LENGTH = 128

# >>> ATUALIZE após re-treinar sem stopwords <<<
ACCURACY = 0.90

FILMES = [
    {"titulo": "Baby Driver",       "ano": 2017, "diretor": "Edgar Wright",      "poster": "babydriver.jpg"},
    {"titulo": "Coraline",          "ano": 2009, "diretor": "Henry Selick",      "poster": "coraline.jpg"},
    {"titulo": "Forrest Gump",      "ano": 1994, "diretor": "Robert Zemeckis",   "poster": "forrestgump.jpg"},
    {"titulo": "The Hobbit",        "ano": 2012, "diretor": "Peter Jackson",     "poster": "hobbit.jpg"},
    {"titulo": "Interstellar",      "ano": 2014, "diretor": "Christopher Nolan", "poster": "interstellar.jpg"},
    {"titulo": "Project Hail Mary", "ano": 2026, "diretor": "Lord & Miller",     "poster": "project_hail_mary.jpg"},
]

st.set_page_config(page_title="Críticas de Filmes", page_icon="\U0001F3AC", layout="wide")


def clean_html(s):
    return "\n".join(line.strip() for line in s.strip().splitlines())


@st.cache_resource
def carregar_modelo():
    if not os.path.isdir(CAMINHO_MODELO):
        return None, None
    tok = XLNetTokenizer.from_pretrained(CAMINHO_MODELO)
    mdl = XLNetForSequenceClassification.from_pretrained(CAMINHO_MODELO)
    mdl.eval()
    return tok, mdl


def classificar(texto, tokenizer, model):
    inputs = tokenizer(texto, truncation=True, padding="max_length",
                       max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        probs = F.softmax(model(**inputs).logits, dim=-1)[0]
    idx = int(torch.argmax(probs))
    return ("Positivo" if idx == 1 else "Negativo"), float(probs[idx])


def salvar_critica(filme, texto, rotulo, confianca):
    novo = (not os.path.isfile(ARQUIVO_CSV)) or os.path.getsize(ARQUIVO_CSV) == 0
    with open(ARQUIVO_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(["filme", "critica", "sentimento", "confianca", "data"])
        w.writerow([filme, texto, rotulo, f"{confianca:.4f}",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")])


def carregar_criticas(filme):
    if not os.path.isfile(ARQUIVO_CSV):
        return []
    linhas = []
    with open(ARQUIVO_CSV, newline="", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            if l.get("filme") == filme:
                linhas.append(l)
    return linhas


def img_base64(caminho):
    if not os.path.isfile(caminho):
        return None
    with open(caminho, "rb") as f:
        return base64.b64encode(f.read()).decode()


# Seleção via clique no cartaz (parâmetro de URL)
if "filme_selecionado" not in st.session_state:
    st.session_state.filme_selecionado = None
if "filme" in st.query_params:
    try:
        i = int(st.query_params["filme"])
        if 0 <= i < len(FILMES):
            st.session_state.filme_selecionado = FILMES[i]["titulo"]
    except (ValueError, TypeError):
        pass
    st.query_params.clear()


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700&display=swap');
:root {
    --bg:#0B0B0F; --panel:#16161C; --panel-2:#1E1E26; --cream:#F5F0E6; --muted:#A8A399;
    --gold:#E0A82E; --gold-dim:#8a6a1e; --pos:#4CAF7D; --neg:#D8503C; --line:#2E2E38;
}
.stApp {
    background: radial-gradient(circle at 50% -10%, #1a1712 0%, transparent 45%),
                radial-gradient(circle at 50% 120%, #14100c 0%, transparent 50%), var(--bg);
    color: var(--cream);
}
.block-container { max-width:100% !important; padding:1.8rem 2.5rem 3rem 1.8rem; }

.info-card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:18px; position:sticky; top:1rem; }
.info-card .ic-eyebrow { font-family:'Inter'; font-weight:700; font-size:0.8rem; letter-spacing:2px; text-transform:uppercase; color:var(--gold); margin-bottom:10px; }
.info-card .ic-block { margin:12px 0; }
.info-card .ic-label { font-family:'Inter'; font-size:0.72rem; letter-spacing:1.2px; text-transform:uppercase; color:var(--muted); margin-bottom:3px; }
.info-card .ic-value { font-family:'Inter'; font-size:0.95rem; color:var(--cream); line-height:1.35; }
.info-card .ic-divider { height:1px; background:var(--line); margin:12px 0; }
.metric-box { background:var(--panel-2); border:1px solid var(--line); border-radius:8px; padding:12px; text-align:center; margin-top:6px; }
.metric-box .m-val { font-family:'Bebas Neue'; font-size:2.4rem; color:var(--gold); line-height:1; }
.metric-box .m-key { font-family:'Inter'; font-size:0.75rem; letter-spacing:1px; text-transform:uppercase; color:var(--muted); margin-top:3px; }

.sr-title { font-family:'Bebas Neue'; font-size:3.4rem; line-height:0.95; letter-spacing:2px; color:var(--cream); margin:0; text-shadow:0 0 24px rgba(224,168,46,0.22); }
.sr-title .dot { color:var(--gold); }
.sr-tagline { font-family:'Inter'; font-weight:500; font-size:1.1rem; color:var(--gold); margin-top:0.3rem; }
.sr-rule { height:2px; margin:1.1rem 0 0.4rem; background:linear-gradient(90deg, var(--gold), transparent 80%); }
.sr-eyebrow { font-family:'Inter'; font-weight:600; font-size:0.9rem; letter-spacing:3px; text-transform:uppercase; color:var(--muted); margin:1.6rem 0 0.9rem; }

.poster-grid { max-width:640px; margin:0.4rem auto 0; display:grid; grid-template-columns:repeat(3, 1fr); gap:22px; }
@media (max-width:1100px){ .poster-grid { grid-template-columns:repeat(2, 1fr); max-width:440px; } }
.cell { text-decoration:none; display:block; }
.poster { position:relative; border-radius:10px; overflow:hidden; aspect-ratio:2/3; border:2px solid var(--line);
    transition:transform .28s cubic-bezier(.2,.7,.3,1), box-shadow .28s, border-color .28s; background:var(--panel-2); cursor:pointer; }
.poster img { width:100%; height:100%; object-fit:cover; display:block; }
.poster .hint { position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
    background:linear-gradient(180deg, rgba(0,0,0,0.1), rgba(0,0,0,0.55)); opacity:0; transition:opacity .28s;
    font-family:'Bebas Neue'; font-size:1.4rem; letter-spacing:2px; color:var(--gold); }
.poster:hover { transform:translateY(-6px); box-shadow:0 16px 36px rgba(0,0,0,0.55); border-color:var(--gold); }
.poster:hover .hint { opacity:1; }
.poster.selected { border-color:var(--gold); box-shadow:0 0 0 3px var(--gold), 0 14px 34px rgba(224,168,46,0.25); }
.poster.placeholder { display:flex; align-items:center; justify-content:center;
    background:repeating-linear-gradient(45deg,#17171d,#17171d 12px,#1b1b22 12px,#1b1b22 24px); }
.poster.placeholder .film { font-family:'Bebas Neue'; font-size:1.4rem; color:var(--gold); text-align:center; padding:8px; }
.cap { font-family:'Inter'; font-weight:600; font-size:0.98rem; color:var(--cream); margin:8px 2px 0; }
.cap.sel { color:var(--gold); }
.cap .yr { color:var(--muted); font-weight:400; font-size:0.85rem; }

.now-reviewing { background:linear-gradient(90deg, var(--panel), transparent); border-left:4px solid var(--gold); border-radius:8px; padding:14px 18px; margin:0.3rem 0 1rem; }
.now-reviewing .nr-title { font-family:'Bebas Neue'; font-size:2.1rem; letter-spacing:1px; color:var(--cream); line-height:1; }
.now-reviewing .nr-dir { font-family:'Inter'; font-size:0.95rem; color:var(--gold); margin-top:2px; }
.now-reviewing .nr-syn { font-family:'Inter'; font-size:1rem; color:var(--muted); margin-top:8px; line-height:1.4; }

.stTextArea textarea { background:var(--panel) !important; color:var(--cream) !important; border:1px solid var(--line) !important;
    border-radius:10px !important; font-family:'Inter' !important; font-size:1.1rem !important; line-height:1.5 !important; }
.stTextArea textarea:focus { border-color:var(--gold) !important; box-shadow:0 0 0 3px rgba(224,168,46,0.15) !important; }
.stTextArea textarea::placeholder { color:#6f6a60 !important; }
.stButton > button { border-radius:8px; font-family:'Inter'; font-weight:600; font-size:1rem; letter-spacing:0.5px; text-transform:uppercase;
    background:var(--gold); color:#1a1205; border:none; padding:0.6rem 1.4rem; transition:all .2s ease; }
.stButton > button:hover { transform:translateY(-1px); box-shadow:0 8px 20px rgba(224,168,46,0.3); }

.result-inline { border-radius:10px; padding:16px 18px; margin:0.4rem 0 0.2rem; border:1px solid var(--line); background:var(--panel); border-left:4px solid var(--line); animation:rise .4s ease; }
@keyframes rise { from { opacity:0; transform:translateY(8px);} to { opacity:1; transform:none;} }
.result-inline.pos { border-left-color:var(--pos); }
.result-inline.neg { border-left-color:var(--neg); }
.result-inline .ri-head { font-family:'Inter'; font-weight:700; font-size:1.15rem; letter-spacing:0.5px; }
.result-inline.pos .ri-head { color:var(--pos); }
.result-inline.neg .ri-head { color:var(--neg); }
.result-inline .ri-conf { font-family:'Inter'; font-size:0.9rem; color:var(--muted); margin-top:3px; }

.reg-head { display:flex; justify-content:space-between; align-items:baseline; margin:2rem 0 0.9rem; }
.reg-head .lbl { font-family:'Inter'; font-weight:600; font-size:0.9rem; letter-spacing:3px; text-transform:uppercase; color:var(--muted); }
.reg-head .cnt { font-family:'Inter'; font-size:0.9rem; color:var(--muted); }
.reg-head .cnt .p { color:var(--pos); font-weight:600; }
.reg-head .cnt .n { color:var(--neg); font-weight:600; }
.review-card { background:var(--panel); border-radius:10px; padding:15px 18px; margin-bottom:11px; border-left:4px solid var(--line); transition:transform .2s; }
.review-card:hover { transform:translateX(4px); }
.review-card.pos { border-left-color:var(--pos); }
.review-card.neg { border-left-color:var(--neg); }
.review-card .rc-head { font-family:'Inter'; font-size:0.82rem; font-weight:600; letter-spacing:1px; text-transform:uppercase; margin-bottom:6px; }
.review-card.pos .rc-head { color:var(--pos); }
.review-card.neg .rc-head { color:var(--neg); }
.review-card .rc-head .date { color:var(--muted); float:right; font-weight:400; }
.review-card .rc-body { font-family:'Inter'; font-size:1.12rem; color:var(--cream); line-height:1.45; }
.empty { font-family:'Inter'; font-style:italic; font-size:1rem; color:var(--muted); padding:18px; text-align:center; border:1px dashed var(--line); border-radius:10px; }
#MainMenu, footer, header { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


tokenizer, model = carregar_modelo()
if model is None:
    st.error(f"Pasta do modelo '{CAMINHO_MODELO}' nao encontrada. "
             "Descompacte o 'modelo_xlnet.zip' e coloque a pasta ao lado do app.py.")
    st.stop()


col_info, col_main, _ = st.columns([1, 2.6, 0.5], gap="large")

with col_info:
    st.markdown(clean_html(f"""
    <div class="info-card">
        <div class="ic-eyebrow">Sobre o projeto</div>
        <div class="ic-block">
            <div class="ic-label">Tema</div>
            <div class="ic-value">PLN — análise de sentimento (positivo / negativo).</div>
        </div>
        <div class="ic-divider"></div>
        <div class="ic-block">
            <div class="ic-label">Modelo</div>
            <div class="ic-value">XLNet (fine-tuning).</div>
        </div>
        <div class="ic-block">
            <div class="ic-label">Base de dados</div>
            <div class="ic-value">IMDb — 50 mil críticas de filmes.</div>
        </div>
        <div class="ic-divider"></div>
        <div class="ic-label">Acurácia no teste</div>
        <div class="metric-box"><div class="m-val">{ACCURACY:.0%}</div><div class="m-key">Accuracy</div></div>
    </div>
    """), unsafe_allow_html=True)

with col_main:
    st.markdown(clean_html("""
    <div>
        <div class="sr-title">CRÍTICAS DE FILMES<span class="dot">.</span></div>
        <div class="sr-tagline">Escreva uma crítica e veja o que o modelo sente.</div>
        <div class="sr-rule"></div>
    </div>
    """), unsafe_allow_html=True)

    st.markdown('<div class="sr-eyebrow">Escolha um filme (clique no cartaz)</div>', unsafe_allow_html=True)

    celulas = ""
    for i, filme in enumerate(FILMES):
        sel = st.session_state.filme_selecionado == filme["titulo"]
        cls = " selected" if sel else ""
        capcls = " sel" if sel else ""
        marc = "\u25CF " if sel else ""
        b64 = img_base64(os.path.join(PASTA_POSTERS, filme["poster"]))
        if b64:
            interno = f'<img src="data:image/jpeg;base64,{b64}" alt="{filme["titulo"]}"><div class="hint">Selecionar</div>'
            phcls = ""
        else:
            interno = f'<div class="film">{filme["titulo"]}</div>'
            phcls = " placeholder"
        celulas += (
            f'<a class="cell" href="?filme={i}" target="_self">'
            f'<div class="poster{cls}{phcls}">{interno}</div>'
            f'<div class="cap{capcls}">{marc}{filme["titulo"]} <span class="yr">{filme["ano"]}</span></div>'
            f'</a>'
        )
    st.markdown(clean_html(f'<div class="poster-grid">{celulas}</div>'), unsafe_allow_html=True)

    filme_atual = st.session_state.filme_selecionado
    if filme_atual:
        dados = next(f for f in FILMES if f["titulo"] == filme_atual)

        st.markdown('<div class="sr-eyebrow">Sua crítica</div>', unsafe_allow_html=True)
        st.markdown(clean_html(f"""
        <div class="now-reviewing">
            <div class="nr-title">{dados['titulo']}</div>
            <div class="nr-dir">dir. {dados['diretor']} &middot; {dados['ano']}</div>
        </div>
        """), unsafe_allow_html=True)

        if st.session_state.get("limpar_campo"):
            st.session_state["campo_critica"] = ""
            st.session_state["limpar_campo"] = False

        texto = st.text_area("critica", label_visibility="collapsed", height=140,
                             placeholder="Write your review in English...", key="campo_critica")

        # Lógica igual à versão que funcionava: sem rerun, mostra o resultado na hora
        if st.button("Analisar crítica", type="primary"):
            if texto.strip() == "":
                st.warning("Escreva uma crítica antes de analisar.")
            else:
                with st.spinner("Analisando..."):
                    rotulo, confianca = classificar(texto, tokenizer, model)
                    salvar_critica(filme_atual, texto, rotulo, confianca)
                st.session_state["limpar_campo"] = True
                st.rerun()

        # Lista de críticas (recarrega do CSV a cada execução)
        criticas = carregar_criticas(filme_atual)
        n_pos = sum(1 for c in criticas if c.get("sentimento") == "Positivo")
        n_neg = len(criticas) - n_pos
        st.markdown(clean_html(f"""
        <div class="reg-head">
            <span class="lbl">Críticas registradas</span>
            <span class="cnt"><span class="p">{n_pos} positiva(s)</span> &nbsp;|&nbsp; <span class="n">{n_neg} negativa(s)</span></span>
        </div>
        """), unsafe_allow_html=True)

        if not criticas:
            st.markdown('<div class="empty">Ainda não há críticas para este filme. Seja o primeiro a opinar.</div>',
                        unsafe_allow_html=True)
        else:
            for c in reversed(criticas):
                classe = "pos" if c.get("sentimento") == "Positivo" else "neg"
                rot_en = "POSITIVE" if c.get("sentimento") == "Positivo" else "NEGATIVE"
                conf = float(c.get("confianca", 0))
                st.markdown(clean_html(f"""
                <div class="review-card {classe}">
                    <div class="rc-head">{rot_en} &middot; {conf:.1%} confiança<span class="date">{c.get('data','')}</span></div>
                    <div class="rc-body">{c.get('critica','')}</div>
                </div>
                """), unsafe_allow_html=True)
    else:
        st.markdown('<div class="empty">Selecione um filme acima para começar a avaliar.</div>',
                    unsafe_allow_html=True)