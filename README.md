# Críticas de Filmes — Análise de Sentimento com XLNet

Este é um projeto de aplicação de Machine Learning / IA cujo objetivo é colocar em prática
os conceitos de PLN (Processamento de Linguagem Natural). A ideia é simples: 
a pessoa escolhe um filme, escreve uma crítica em inglês, e um modelo de IA lê o texto
e diz se o sentimento da crítica é **positivo** ou **negativo**, junto com o quão confiante
está naquela resposta. 

## O modelo

É usado o **XLNet** (`xlnet-base-cased`), um modelo transformer pré-treinado, com
*fine-tuning*, para a tarefa de classificação de sentimento. Os parâmetros base do treino
foram:

- **Modelo base:** xlnet-base-cased
- **max_length:** 128 tokens por crítica
- **learning_rate:** 2e-5
- **batch_size:** 8
- **épocas:** 3 (com *early stopping*)
- **weight_decay:** 0.01
- **warmup_ratio:** 0.1

O treino foi feito no Google Colab, em Python (precisa adicionar a base de dados em .csv nos arquivos do Colab). O modelo é salvo em
disco. Não precisa ser re-treinado toda vez, a aplicação apenas carrega o modelo
pronto e usa.

## A base de dados

Treinamos com o **IMDB Dataset of 50K Movie Reviews**, uma base pública com 50 mil críticas de
filmes rotuladas como positivas ou negativas, de forma balanceada.

- Base de dados: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Como a base está em inglês, as críticas na aplicação também precisam ser escritas em inglês.

## Inspiração

O projeto foi inspirado no artigo abaixo, que aplica modelos transformer (BERT, RoBERTa e XLNet)
para análise de sentimento nessa mesma base do IMDB:

- Artigo: https://www.researchgate.net/publication/373950636_Sentiment_Analysis_of_IMDB_Movie_Reviews_Using_Deep_Learning_Techniques

## Tecnologias usadas

- **Python** — linguagem de tudo, do treino à aplicação.
- **Google Colab** — onde o modelo foi treinado (com GPU).
- **VS Code** — IDE onde desenvolvemos e rodamos a aplicação localmente.
- **Streamlit** — biblioteca que monta a interface web em Python puro (sem precisar escrever
  HTML/JS do zero). É ela que roda a aplicação no navegador.
- **PyTorch + Hugging Face Transformers** — para carregar o XLNet e fazer as previsões.

## Como o código funciona (visão geral)

O arquivo `app.py` é onde tudo acontece:

1. **Carrega o modelo XLNet** salvo na pasta `modelo_xlnet/`.
2. **Mostra os cartazes** dos filmes lidos da pasta `posters/` para serem selecionados.
3. Quando você escreve uma crítica e clica em **"Analisar crítica"**, o texto é passado pelo
   modelo, que devolve o sentimento (positivo/negativo) e a confiança daquela previsão específica
   (calculada via *softmax*).
4. A crítica é **salva no arquivo `criticas.csv`** e aparece na lista abaixo, com a cor
   correspondente. O campo de texto é limpo automaticamente para a próxima.

## Estrutura de pastas e arquivos

```
projeto/
├── app.py                 ← a aplicação (interface + uso do modelo)
├── requirements.txt       ← lista de dependências
├── modelo_xlnet/          ← o modelo treinado (descompactado do Colab)
│   ├── config.json
│   ├── model.safetensors
│   ├── spiece.model
│   └── ...
├── posters/           
│     // aqui vão as imagens (.jpg)
└── criticas.csv           ← criado automaticamente na primeira crítica
```

## Como rodar

1. **Ter o modelo:** descompacte o `modelo_xlnet.zip` (baixado do Colab) e coloque a pasta
   `modelo_xlnet` ao lado do `app.py`.

2. **Instalar as dependências** (dentro da pasta do projeto):

   ```bash
   pip install -r requirements.txt
   ```

3. **Rodar a aplicação:**

   ```bash
   streamlit run app.py
   ```
