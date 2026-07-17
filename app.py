import os
import json
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ==========================================================
# CONFIGURAÇÃO DA PÁGINA
# ==========================================================

st.set_page_config(
    page_title="PneumoAI — Diagnóstico Inteligente",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# CAMINHOS DE MODELO / CONFIG
# ==========================================================

LATENT_DIM_PADRAO = 16

CAMINHOS_CONFIG = ["models/config.json", "config.json"]
CAMINHOS_PESOS = [
    "models/vae_pneumonia.weights.h5",
    "models/vae_pneumonia_weights.h5",
    "vae_pneumonia.weights.h5",
    "vae_pneumonia_weights.h5",
]


def _primeiro_existente(caminhos):
    for c in caminhos:
        if os.path.exists(c):
            return c
    return None


def carregar_config():
    """Lê o config.json gerado no treino. Se não existir, usa valores padrão."""
    caminho = _primeiro_existente(CAMINHOS_CONFIG)
    padrao = {
        "latent_dim": LATENT_DIM_PADRAO,
        "limiar_sugerido": 0.0453,
        "mse_normal_medio": 0.0274,
        "mse_pneum_medio": 0.0632,
    }
    if caminho is None:
        return padrao
    try:
        with open(caminho, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for k, v in padrao.items():
            cfg.setdefault(k, v)
        return cfg
    except Exception:
        return padrao


@st.cache_resource(show_spinner="Carregando modelo VAE...")
def carregar_modelo(latent_dim, caminho_pesos):
    """
    Reconstrói encoder/decoder (mesma arquitetura do treino) e carrega os pesos
    treinados, camada por camada, a partir do arquivo .weights.h5 (Keras 3).
    Retorna (encoder, decoder, erro). Em caso de falha, erro traz a mensagem.
    """
    try:
        import tensorflow as tf  # import tardio: só quando o modelo é usado
    except Exception as e:
        return None, None, (
            "TensorFlow não está instalado ou não pôde ser importado.\n"
            f"Detalhe: {e}\n\n"
            "Instale com:  pip install tensorflow-cpu\n"
            "Atenção: o TensorFlow exige Python 3.10 a 3.13 (não funciona no 3.14)."
        )

    def build_encoder():
        inp = tf.keras.Input((28, 28, 1))
        x = tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inp)
        x = tf.keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        z_mean = tf.keras.layers.Dense(latent_dim, name="z_mean")(x)
        z_log_var = tf.keras.layers.Dense(latent_dim, name="z_log_var")(x)
        # Para o diagnóstico usamos z_mean (parte determinística) — sem amostragem,
        # garantindo que a MESMA imagem gere SEMPRE o mesmo resultado.
        return tf.keras.Model(inp, [z_mean, z_log_var], name="encoder")

    def build_decoder():
        inp = tf.keras.Input((latent_dim,))
        x = tf.keras.layers.Dense(7 * 7 * 64, activation="relu")(inp)
        x = tf.keras.layers.Reshape((7, 7, 64))(x)
        x = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
        x = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
        out = tf.keras.layers.Conv2DTranspose(1, 3, padding="same", activation="sigmoid")(x)
        return tf.keras.Model(inp, out, name="decoder")

    try:
        import h5py

        encoder = build_encoder()
        decoder = build_decoder()

        with h5py.File(caminho_pesos, "r") as f:
            def carregar_pesos_submodelo(nome_grupo, modelo):
                grupo = f[nome_grupo]["layers"]
                for nome_camada in grupo:
                    vars_grp = grupo[nome_camada].get("vars", None)
                    if vars_grp is None or len(vars_grp.keys()) == 0:
                        continue
                    pesos = [vars_grp[k][()] for k in sorted(vars_grp.keys(), key=int)]
                    for camada in modelo.layers:
                        if camada.name == nome_camada and len(camada.get_weights()) == len(pesos):
                            camada.set_weights(pesos)
                            break

            carregar_pesos_submodelo("encoder", encoder)
            carregar_pesos_submodelo("decoder", decoder)

        return encoder, decoder, None

    except Exception as e:
        return None, None, f"Falha ao carregar os pesos do modelo.\nDetalhe: {e}"


def preprocessar(imagem_pil):
    """Converte a imagem enviada em tensor 28x28x1 normalizado (0-1), como no treino."""
    img = imagem_pil.convert("L").resize((28, 28))
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr


def analisar(encoder, decoder, arr):
    """
    Passa a imagem pelo VAE e devolve (mse, reconstrucao, mapa_erro).
    Usa z_mean (determinístico) → mesma imagem = mesmo MSE.
    """
    x = arr[np.newaxis, ..., np.newaxis]
    z_mean, _ = encoder(x, training=False)
    rec = decoder(z_mean, training=False).numpy()
    mapa_erro = (x[0, ..., 0] - rec[0, ..., 0]) ** 2
    mse = float(np.mean(mapa_erro))
    return mse, rec[0, ..., 0], mapa_erro


def mse_para_prob(mse, m_norm, m_pneu):
    """
    Converte o erro de reconstrução em probabilidade de anomalia (0 a 1),
    interpolando entre o MSE médio dos normais e o MSE médio das pneumonias.
    """
    denom = (m_pneu - m_norm)
    if denom <= 0:
        return 0.0
    return float(np.clip((mse - m_norm) / denom, 0.0, 1.0))


# ==========================================================
# CSS CUSTOMIZADO
# ==========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a1628 100%);
        color: #e8f0fe;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1f3c 0%, #091629 100%);
        border-right: 1px solid rgba(99, 179, 237, 0.15);
    }
    .main-header {
        text-align: center; padding: 2.5rem 0 1.5rem 0;
        border-bottom: 1px solid rgba(99, 179, 237, 0.2); margin-bottom: 2rem;
    }
    .main-header h1 {
        font-family: 'DM Serif Display', serif; font-size: 3rem;
        background: linear-gradient(90deg, #63b3ed, #90cdf4, #bee3f8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .main-header p { color: #90adc8; font-size: 1rem; font-weight: 300; letter-spacing: 0.05em; }
    .info-card {
        background: rgba(255,255,255,0.04); border: 1px solid rgba(99, 179, 237, 0.2);
        border-radius: 16px; padding: 1.5rem; margin-bottom: 1rem; transition: border-color 0.3s;
    }
    .info-card:hover { border-color: rgba(99, 179, 237, 0.5); }
    .info-card h3 { font-family: 'DM Serif Display', serif; color: #63b3ed; margin-bottom: 0.7rem; font-size: 1.2rem; }
    .info-card p, .info-card li { color: #a8c4db; font-size: 0.92rem; line-height: 1.7; }
    .info-card ul { padding-left: 1.2rem; }
    .link-card {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(99, 179, 237, 0.15);
        border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.7rem; transition: all 0.2s;
    }
    .link-card:hover { border-color: rgba(99, 179, 237, 0.45); background: rgba(99, 179, 237, 0.06); }
    .link-card a { color: #63b3ed; text-decoration: none; font-weight: 600; font-size: 0.95rem; }
    .link-card a:hover { text-decoration: underline; }
    .link-card p { color: #7a9ab8; font-size: 0.82rem; margin: 0.2rem 0 0 0; }
    .link-tag { display: inline-block; font-size: 0.7rem; font-weight: 600; border-radius: 6px; padding: 0.1rem 0.5rem; margin-right: 0.4rem; margin-bottom: 0.4rem; }
    .tag-estudo { background: rgba(118,74,188,0.2); color: #b794f4; border: 1px solid rgba(118,74,188,0.3); }
    .tag-oficial { background: rgba(72,199,142,0.15); color: #48c78e; border: 1px solid rgba(72,199,142,0.3); }
    .tag-dataset { background: rgba(237,137,54,0.15); color: #f6ad55; border: 1px solid rgba(237,137,54,0.3); }
    .tag-referencia { background: rgba(99,179,237,0.15); color: #63b3ed; border: 1px solid rgba(99,179,237,0.3); }
    .alert-badge { display: inline-block; background: rgba(252, 129, 74, 0.15); border: 1px solid rgba(252, 129, 74, 0.4); color: #fc814a; border-radius: 8px; padding: 0.2rem 0.7rem; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.5rem; }
    .success-badge { display: inline-block; background: rgba(72, 199, 142, 0.15); border: 1px solid rgba(72, 199, 142, 0.4); color: #48c78e; border-radius: 8px; padding: 0.2rem 0.7rem; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.5rem; }
    .result-box { background: rgba(99, 179, 237, 0.07); border: 1px solid rgba(99, 179, 237, 0.3); border-radius: 16px; padding: 1.5rem; margin-top: 1rem; }
    .paciente-box { background: rgba(99, 179, 237, 0.05); border: 1px solid rgba(99, 179, 237, 0.2); border-radius: 10px; padding: 0.8rem 1rem; margin-bottom: 1rem; font-size: 0.88rem; color: #90adc8; }
    .stTabs [data-baseweb="tab-list"] { background: rgba(255,255,255,0.03); border-radius: 12px; padding: 4px; gap: 4px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; color: #90adc8; font-weight: 500; }
    .stTabs [aria-selected="true"] { background: rgba(99, 179, 237, 0.2) !important; color: #63b3ed !important; }
    .stButton > button { background: linear-gradient(135deg, #1a4a7a, #1e5799); color: #e8f0fe; border: 1px solid rgba(99, 179, 237, 0.3); border-radius: 10px; font-weight: 500; transition: all 0.2s; }
    .stButton > button:hover { background: linear-gradient(135deg, #1e5799, #2563a8); border-color: rgba(99, 179, 237, 0.6); transform: translateY(-1px); }
    [data-testid="metric-container"] { background: rgba(255,255,255,0.04); border: 1px solid rgba(99, 179, 237, 0.15); border-radius: 12px; padding: 1rem; }
    [data-testid="stFileUploader"] { background: rgba(255,255,255,0.03); border: 2px dashed rgba(99, 179, 237, 0.3); border-radius: 16px; padding: 1rem; }
    hr { border-color: rgba(99, 179, 237, 0.15); }
    [data-testid="stDataFrame"] { border: 1px solid rgba(99, 179, 237, 0.15); border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="main-header">
    <h1>🫁 PneumoAI</h1>
    <p>Sistema experimental de diagnóstico assistido por Inteligência Artificial · Variational Autoencoder (VAE)</p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# CARREGA CONFIG + MODELO
# ==========================================================

config = carregar_config()
caminho_pesos = _primeiro_existente(CAMINHOS_PESOS)

if caminho_pesos is None:
    encoder = decoder = None
    erro_modelo = (
        "Arquivo de pesos não encontrado.\n"
        "Esperado em: models/vae_pneumonia.weights.h5 (ou vae_pneumonia_weights.h5 na raiz)."
    )
else:
    encoder, decoder, erro_modelo = carregar_modelo(int(config["latent_dim"]), caminho_pesos)

# ==========================================================
# SESSION STATE
# ==========================================================

if "history" not in st.session_state:
    st.session_state.history = []
if "analise_realizada" not in st.session_state:
    st.session_state.analise_realizada = False

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:
    st.markdown("### 👤 Dados do Paciente")

    nome_paciente = st.text_input("Nome completo", placeholder="Ex: João da Silva",
                                  help="Nome do paciente para registro no histórico")
    idade_paciente = st.number_input("Idade", min_value=0, max_value=120, value=0, step=1,
                                     help="Idade do paciente em anos")
    sexo_paciente = st.selectbox("Sexo biológico", ["Não informado", "Masculino", "Feminino"])

    st.divider()
    st.markdown("### ⚙️ Configurações")

    limiar_padrao = float(config["limiar_sugerido"])
    limiar_mse = st.slider(
        "Limiar de decisão (MSE)",
        0.0, 0.15, limiar_padrao, step=0.001, format="%.3f",
        help="Erro de reconstrução acima deste valor indica possível anomalia (pneumonia). "
             f"Sugerido pelo treino: {limiar_padrao:.4f}",
    )

    st.divider()
    run_analysis = st.button("🔍 Executar Análise", use_container_width=True)

    st.divider()

    # Status do modelo — honesto sobre o que está rodando
    if erro_modelo is None and encoder is not None:
        st.markdown(f"""
        <div style="color:#6a8aa8; font-size:0.78rem; line-height:1.6;">
            <span class="success-badge">🟢 Modelo VAE carregado</span><br>
            Limiar (MSE): <strong>{config['limiar_sugerido']:.4f}</strong><br>
            MSE normal médio: {config['mse_normal_medio']:.4f}<br>
            MSE pneumonia médio: {config['mse_pneum_medio']:.4f}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error(f"⚠️ Modelo não carregado:\n\n{erro_modelo}")

    st.markdown("""
    <div style="color: #6a8aa8; font-size: 0.8rem; line-height: 1.6; margin-top:0.8rem;">
        <strong style="color: #90adc8;">⚠️ Aviso importante</strong><br>
        Sistema experimental e educacional. <strong>Não substitui</strong> o diagnóstico de um médico.
        Sempre consulte um profissional de saúde.
    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# TABS
# ==========================================================

tab1, tab2, tab3 = st.tabs(["🔬 Análise", "📚 Sobre a Pneumonia", "📊 Histórico"])

# ---------- TAB 1 — ANÁLISE ----------
with tab1:
    st.markdown("### Upload de Imagem de Raio-X")

    if nome_paciente.strip():
        info_sexo = f" · {sexo_paciente}" if sexo_paciente != "Não informado" else ""
        info_idade = f" · {idade_paciente} anos" if idade_paciente > 0 else ""
        st.markdown(f"""
        <div class="paciente-box">
            👤 <strong style="color:#bee3f8">{nome_paciente}</strong>{info_idade}{info_sexo}
        </div>
        """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Arraste ou selecione uma imagem de raio-X torácico",
                                     type=["png", "jpg", "jpeg"], help="Formatos aceitos: PNG, JPG, JPEG")

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("#### 🩻 Imagem carregada")
            st.image(image, caption="Raio-X torácico", use_container_width=True)

        with col2:
            if run_analysis:
                if encoder is None or decoder is None:
                    st.error(f"Não é possível analisar: o modelo não foi carregado.\n\n{erro_modelo}")
                else:
                    with st.spinner("Analisando imagem com o modelo VAE..."):
                        progress = st.progress(0)
                        status = st.empty()
                        etapas = [
                            "Pré-processando imagem...",
                            "Codificando no espaço latente...",
                            "Reconstruindo a imagem...",
                            "Calculando erro de reconstrução...",
                            "Gerando diagnóstico...",
                        ]
                        for i in range(100):
                            time.sleep(0.005)
                            progress.progress(i + 1)
                            idx = min(i // 20, len(etapas) - 1)
                            status.markdown(
                                f"<span style='color:#63b3ed; font-size:0.85rem'>⚡ {etapas[idx]}</span>",
                                unsafe_allow_html=True,
                            )
                        status.empty()

                        # ---- INFERÊNCIA REAL ----
                        arr = preprocessar(image)
                        mse, rec, mapa_erro = analisar(encoder, decoder, arr)
                        prob = mse_para_prob(mse, config["mse_normal_medio"], config["mse_pneum_medio"])
                        tem_pneumonia = mse > limiar_mse

                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.markdown("#### 📋 Resultado da Análise")

                    col_m1, col_m2, col_m3 = st.columns(3)
                    col_m1.metric("Erro de reconstrução (MSE)", f"{mse:.4f}")
                    col_m2.metric("Limiar", f"{limiar_mse:.4f}")
                    col_m3.metric("Prob. de anomalia", f"{prob*100:.0f}%")

                    st.progress(prob)

                    if tem_pneumonia:
                        if prob > 0.66:
                            st.markdown('<span class="alert-badge">🔴 Erro de reconstrução alto</span>', unsafe_allow_html=True)
                            st.error("### 🫁 Possível Pneumonia Detectada\nO padrão da imagem difere bastante de um pulmão saudável. Recomenda-se avaliação médica.")
                        else:
                            st.markdown('<span class="alert-badge">🟡 Erro de reconstrução moderado</span>', unsafe_allow_html=True)
                            st.warning("### 🫁 Possível Pneumonia Detectada\nO padrão foge do esperado para um pulmão saudável. Consulte um médico para avaliação complementar.")
                    else:
                        st.markdown('<span class="success-badge">🟢 Dentro do padrão saudável</span>', unsafe_allow_html=True)
                        st.success("### ✅ Sem Indícios de Pneumonia\nA imagem foi reconstruída com erro baixo, compatível com um pulmão saudável.")

                    st.markdown('</div>', unsafe_allow_html=True)

                    record = {
                        "paciente": nome_paciente if nome_paciente.strip() else "Não informado",
                        "idade": idade_paciente if idade_paciente > 0 else "-",
                        "sexo": sexo_paciente,
                        "resultado": "Possível Pneumonia" if tem_pneumonia else "Sem Indícios",
                        "mse": mse,
                        "prob": prob,
                        "limiar": limiar_mse,
                    }
                    st.session_state.history.append(record)
                    st.session_state.analise_realizada = True
                    st.session_state.ultima_rec = rec
                    st.session_state.ultimo_mapa = mapa_erro
                    st.session_state.ultima_original = arr

            if not st.session_state.analise_realizada:
                st.info("👈 Clique em **Executar Análise** na barra lateral para iniciar.")

        # Visualização da reconstrução (largura total)
        if st.session_state.get("analise_realizada") and "ultima_rec" in st.session_state:
            st.markdown("#### 🔍 Como o modelo 'enxergou' a imagem")
            v1, v2, v3 = st.columns(3)
            with v1:
                st.image(st.session_state.ultima_original, caption="Original (28×28)", use_container_width=True, clamp=True)
            with v2:
                st.image(st.session_state.ultima_rec, caption="Reconstrução do VAE", use_container_width=True, clamp=True)
            with v3:
                mapa = st.session_state.ultimo_mapa
                mapa_norm = mapa / (mapa.max() + 1e-8)
                st.image(mapa_norm, caption="Mapa de erro (quanto mais claro, maior o erro)", use_container_width=True, clamp=True)
            st.caption("Quanto pior a reconstrução, maior o erro — e mais provável a anomalia. Este é o princípio da detecção por VAE.")
    else:
        st.info("📂 Faça o upload de uma imagem de raio-X para iniciar a análise.")

# ---------- TAB 2 — SOBRE A PNEUMONIA ----------
with tab2:
    st.markdown("### 📚 Informações sobre Pneumonia")
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown("""
        <div class="info-card">
            <h3>🦠 O que é Pneumonia?</h3>
            <p>A pneumonia é uma infecção que inflama os sacos aéreos (alvéolos) de um ou ambos os pulmões.
            Os alvéolos podem se encher de líquido ou pus, causando tosse com catarro, febre, calafrios e dificuldade para respirar.</p>
            <p>Pode ser causada por <strong>bactérias</strong> (como o <em>Streptococcus pneumoniae</em>),
            <strong>vírus</strong> (influenza, COVID-19) ou <strong>fungos</strong>.
            É uma das principais causas de mortalidade no mundo, especialmente em crianças e idosos.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>⚠️ Sintomas e Causas</h3>
            <ul>
                <li>🌡️ Febre alta, calafrios e suores</li>
                <li>😮‍💨 Dificuldade para respirar ou falta de ar</li>
                <li>🤧 Tosse persistente com muco ou sangue</li>
                <li>💢 Dor no peito ao respirar ou tossir</li>
                <li>😴 Fadiga e fraqueza intensa</li>
                <li>🤢 Náusea, vômito ou diarreia (em alguns casos)</li>
                <li>🧠 Confusão mental (especialmente em idosos)</li>
            </ul>
            <p style="margin-top:0.8rem"><strong>Fatores de risco:</strong> idade avançada, imunidade comprometida,
            tabagismo, doenças crônicas (diabetes, asma, doenças cardíacas) e hospitalização prolongada.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>🤖 Como o VAE Funciona no Diagnóstico?</h3>
            <p>Um <strong>Variational Autoencoder (VAE)</strong> é uma rede neural treinada apenas com
            raios-X saudáveis. Ela aprende a <em>comprimir</em> e <em>reconstruir</em> imagens normais.</p>
            <ul>
                <li><strong>1. Encoder:</strong> comprime o raio-X em um espaço latente compacto</li>
                <li><strong>2. Espaço latente:</strong> representação matemática dos padrões visuais</li>
                <li><strong>3. Decoder:</strong> reconstrói a imagem a partir do espaço latente</li>
                <li><strong>4. Erro de reconstrução:</strong> imagens anômalas geram maior diferença
                (MSE) entre original e reconstruída — o sinal usado no diagnóstico</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="info-card">
            <h3>🚨 Quando Buscar Ajuda Médica?</h3>
            <p>Procure atendimento <strong>imediatamente</strong> se apresentar:</p>
            <ul>
                <li>Dificuldade intensa para respirar</li>
                <li>Dor no peito forte e persistente</li>
                <li>Confusão mental ou desorientação</li>
                <li>Lábios ou pontas dos dedos azulados (cianose)</li>
                <li>Febre acima de 39°C que não cede</li>
                <li>Tosse com sangue</li>
            </ul>
            <p style="margin-top:0.8rem"><strong>Grupos de risco:</strong> crianças menores de 5 anos,
            adultos acima de 65 anos, gestantes e pessoas imunossuprimidas.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 🔗 Sites e Estudos para Consulta")
        links = [
            {"tag": "oficial", "tag_label": "Oficial", "titulo": "OMS — Pneumonia (World Health Organization)",
             "url": "https://www.who.int/news-room/fact-sheets/detail/pneumonia",
             "desc": "Página oficial da OMS com dados globais, causas, prevenção e tratamento."},
            {"tag": "oficial", "tag_label": "Oficial", "titulo": "Ministério da Saúde — Pneumonia",
             "url": "https://www.gov.br/saude/pt-br/assuntos/saude-de-a-a-z/p/pneumonia",
             "desc": "Informações em português do Ministério da Saúde do Brasil."},
            {"tag": "referencia", "tag_label": "Referência", "titulo": "Mayo Clinic — Pneumonia",
             "url": "https://www.mayoclinic.org/diseases-conditions/pneumonia/symptoms-causes/syc-20354204",
             "desc": "Referência médica detalhada sobre sintomas, diagnóstico e tratamento."},
            {"tag": "estudo", "tag_label": "Estudo", "titulo": "PubMed — Pesquisas científicas sobre Pneumonia",
             "url": "https://pubmed.ncbi.nlm.nih.gov/?term=pneumonia",
             "desc": "Base de dados da NCBI com milhares de artigos científicos publicados."},
            {"tag": "estudo", "tag_label": "Estudo IA", "titulo": "CheXNet — Deep Learning para Diagnóstico Pulmonar (Stanford)",
             "url": "https://arxiv.org/abs/1711.05225",
             "desc": "Artigo da Stanford sobre IA para detecção de pneumonia em raios-X."},
            {"tag": "dataset", "tag_label": "Dataset", "titulo": "Kaggle — Chest X-Ray Images (Pneumonia)",
             "url": "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
             "desc": "Dataset público com +5.800 imagens de raio-X para treino de modelos de IA."},
        ]
        for link in links:
            st.markdown(f"""
            <div class="link-card">
                <span class="link-tag tag-{link['tag']}">{link['tag_label']}</span><br>
                <a href="{link['url']}" target="_blank">{link['titulo']}</a>
                <p>{link['desc']}</p>
            </div>
            """, unsafe_allow_html=True)

# ---------- TAB 3 — HISTÓRICO ----------
with tab3:
    st.markdown("### 📊 Histórico de Análises")

    if len(st.session_state.history) == 0:
        st.info("Nenhuma análise realizada ainda. Vá para a aba **🔬 Análise** para começar.")
    else:
        df = pd.DataFrame(st.session_state.history)
        df.index = df.index + 1
        df.index.name = "Análise #"
        df["MSE"] = df["mse"].round(4)
        df["Prob. (%)"] = (df["prob"] * 100).round(0).astype(int)
        df["Limiar"] = df["limiar"].round(4)
        df = df.drop(columns=["mse", "prob", "limiar"])
        df.columns = ["Paciente", "Idade", "Sexo", "Resultado", "MSE", "Prob. (%)", "Limiar"]
        st.dataframe(df, use_container_width=True)

        total = len(df)
        pneumonias = df[df["Resultado"] == "Possível Pneumonia"].shape[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total de Análises", total)
        c2.metric("Possível Pneumonia", pneumonias)
        c3.metric("Sem Indícios", total - pneumonias)