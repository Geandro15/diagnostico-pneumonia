# 🫁 PneumoAI — Detecção de Pneumonia em Raios-X com Deep Learning

> Sistema de detecção de anomalias em radiografias de tórax usando **Variational Autoencoder (VAE)**, com dashboard interativo em Streamlit que mostra a reconstrução do modelo, o mapa de erro e o diagnóstico.

**🔗 Demo online:** [adicione aqui o link do Streamlit Cloud, se publicar]
**👤 Autor:** [Geandro Dezordi](https://www.linkedin.com/in/geandro-dezordi-899ba418b) · [GitHub](https://github.com/Geandro15)

⚠️ **Aviso:** Projeto educacional/experimental. **Não** deve ser usado para diagnóstico médico real.

---

## 📋 O Problema de Negócio

A pneumonia é uma das principais causas de internação e mortalidade no mundo, e seu diagnóstico depende da análise de radiografias por especialistas — um recurso escasso, especialmente em regiões remotas.

O desafio técnico: **casos anômalos são raros e difíceis de rotular em volume**. É o mesmo tipo de problema que enfrentei por 20 anos no setor financeiro — detecção de fraude, onde há poucos exemplos da classe "problema" e muitos da classe "normal".

## 💡 A Solução: Detecção de Anomalias com VAE

Em vez de um classificador tradicional (que exigiria milhares de exemplos rotulados de pneumonia), o modelo aprende **apenas o padrão de pulmões saudáveis**:

1. O VAE é treinado exclusivamente com radiografias **normais**;
2. Ao receber uma imagem nova, o modelo tenta **reconstruí-la**;
3. Pulmões saudáveis → reconstrução fiel → **erro (MSE) baixo**;
4. Pulmões com pneumonia → reconstrução ruim → **erro (MSE) alto** → anomalia detectada.

A mesma abordagem usada em detecção de fraudes, falhas industriais e monitoramento de risco.

### Arquitetura

```
Encoder:  Conv2D(32) → Conv2D(64) → Dense(128) → espaço latente (dim=16)
Decoder:  Dense(7×7×64) → Conv2DTranspose(64) → Conv2DTranspose(32) → imagem 28×28
Loss:     Binary Cross-Entropy (reconstrução) + Divergência KL
Decisão:  MSE de reconstrução comparado a um limiar calibrado no treino
```

Técnicas aplicadas:
- **Data augmentation** (espelhamento, ruído, brilho) para compensar dataset pequeno — cada imagem normal gera 5 variações;
- **Cálculo automático do limiar** de decisão a partir dos MSEs médios das duas classes;
- **Inferência determinística** (usa `z_mean`, sem amostragem) — a mesma imagem gera sempre o mesmo resultado.

## 📊 Resultados

| Métrica | Valor |
|---|---|
| MSE médio — imagens normais | **0.0274** |
| MSE médio — imagens com pneumonia | **0.0632** |
| Separação entre classes | **2.3×** |
| Limiar de decisão calibrado | **0.0453** |

O modelo reconstrói pulmões saudáveis com erro médio **2.3× menor** do que imagens com pneumonia, permitindo separar as classes por um limiar de MSE.

## 🖥️ Dashboard (Streamlit)

Três abas:

| Aba | Função |
|---|---|
| 🔬 **Análise** | Upload da radiografia, reconstrução pelo VAE, mapa de erro e diagnóstico com o MSE real |
| 📚 **Sobre a Pneumonia** | Conteúdo educacional, sintomas, grupos de risco e links de referência (OMS, Kaggle, artigos) |
| 📊 **Histórico** | Tabela com todas as análises da sessão e resumo por classe |

Um diferencial do app: além do veredito, ele mostra lado a lado a **imagem original**, a **reconstrução do VAE** e o **mapa de erro** — tornando visível *por que* o modelo chegou àquela conclusão.

### Screenshots

<!-- Tire prints do app rodando e salve na pasta docs/ -->
![Tela de análise](docs/screenshot_analise.png)
![Reconstrução e mapa de erro](docs/screenshot_reconstrucao.png)

## 🚀 Como Rodar

### Pré-requisitos
- **Python 3.10 a 3.13** (o TensorFlow **não** funciona no 3.14)

### Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/Geandro15/pneumoai.git
cd pneumoai

# 2. Crie e ative um ambiente virtual
py -3.12 -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Rode o app
streamlit run app.py
```

O app abre em `http://localhost:8501`. Confira na barra lateral a indicação **🟢 Modelo VAE carregado**.

### Retreinar o modelo (opcional)

```bash
# Coloque as imagens em:
#   imagens/normal/      → radiografias saudáveis
#   imagens/pneumonia/   → radiografias com pneumonia
python treinar_modelo.py
```

O script treina o VAE, calcula o limiar automaticamente e salva os pesos em `models/`.

## 📁 Estrutura do Projeto

```
pneumoai/
├── app.py                          # Dashboard Streamlit (inferência real do VAE)
├── treinar_modelo.py               # Pipeline de treino: carga, augmentation, VAE, limiar
├── requirements.txt                # Dependências
├── README.md
├── .gitignore
├── models/
│   ├── vae_pneumonia.weights.h5    # Pesos treinados
│   └── config.json                 # Limiar e métricas do treino
└── docs/                           # Screenshots do dashboard
```

## 🛣️ Próximos Passos

- [ ] Treinar com o dataset [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) do Kaggle (+5.800 imagens);
- [ ] Avaliar com **AUC-ROC** e **F1-Score** em conjunto de teste separado;
- [ ] Aumentar a resolução de entrada (28×28 → 128×128) para capturar mais detalhes clínicos;
- [ ] Publicar a demo no Streamlit Cloud.

## 🧰 Tecnologias

`Python` · `TensorFlow/Keras` · `NumPy` · `Pandas` · `Pillow` · `Streamlit` · `h5py`

---

*Projeto desenvolvido durante a graduação em Inteligência Artificial (FIAP), aplicando detecção de anomalias com paralelo direto à minha experiência de 20 anos em análise de risco no setor financeiro.*
