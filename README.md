# Detecção de Fraude em Cartão de Crédito

Projeto prático de Machine Learning voltado à detecção de fraudes em transações reais de cartão de crédito, desenvolvido durante o bootcamp **Santander - Dados com Python e IA** (DIO).

O foco central do projeto é lidar com um problema **extremamente desbalanceado**, escolhendo as métricas corretas de avaliação, ajustando o limiar de decisão e explicando o comportamento do modelo com **SHAP**.

---

## 1. O Problema e o Desbalanceamento

A base de dados utilizada contém transações de cartão de crédito identificadas pela coluna `Class` (`0` = normal, `1` = fraude), além das variáveis `Time`, `Amount` e `V1` a `V28` (transformadas por PCA para proteção de privacidade).

* **Link da base (lida diretamente no notebook, sem upload para o repositório):**  
  `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
* **Proporção de classes:** cerca de **99,83%** de transações normais e apenas **0,17%** de fraudes.

### Por que a acurácia engana?
Se um modelo simplesmente responder "não é fraude" para todas as transações, ele atingirá **99,83% de acurácia**, mas não cumprirá seu objetivo principal. Por isso, a avaliação sai da acurácia e foca nas métricas da **classe de fraude (`1`)**:
* **Recall (Revocação):** proporção de fraudes reais que o modelo conseguiu capturar (prioridade neste problema).
* **Precisão:** das transações marcadas como fraude, quantas eram realmente fraude.
* **F1-score:** equilíbrio harmônico entre Precisão e Recall.
* **Curva de Precisão-Recall (AP):** mais informativa que a curva ROC em cenários altamente desbalanceados.

---

## 2. Preparação dos Dados

1. **Carregamento remoto:** leitura direta da URL via `pandas.read_csv()` (evitando ultrapassar o limite de 100 MB do GitHub).
2. **Transformação de escala em `Amount`:** aplicação de `np.log1p` para reduzir a assimetria dos valores e criação da coluna `Amount_log` (com remoção da coluna original `Amount`).
3. **Separação estratificada:** divisão de 80% treino e 20% teste com `train_test_split(..., stratify=y, random_state=42)` para manter a mesma proporção de 0,17% de fraudes em ambos os conjuntos.
4. **Padronização sem vazamento de dados:** aplicação de `StandardScaler` ajustado (`fit`) apenas nos dados de treino e posteriormente encapsulado em um `Pipeline`.

---

## 3. Comparação entre os Modelos

Foram treinados e comparados três algoritmos com foco na classe **Fraude (`1`)**:

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-score (Fraude) | AP (PR Curve) |
| :--- | :---: | :---: | :---: | :---: |
| **Regressão Logística** (baseline) | [0.83] | [0.65] | [0.73] | [0.959] |
| **Random Forest** (`class_weight='balanced'`) | [0.91] | [0.79] | [0.84] | [0.957] |
| **XGBoost** (`scale_pos_weight`) | [0.87] | [0.83] | [0.85] | [0.973] |

*(Substitua os valores `[0.XX]` pelos resultados obtidos nas saídas das Células 4 e 5 do seu notebook.)*

---

## 4. Ajuste de Limiar, GridSearchCV e Explicabilidade (SHAP)

* **Pipeline e ajuste de limiar:** a padronização e o modelo foram unidos em um `Pipeline`. Ao reduzir o limiar de decisão de **0,5 para 0,3**, o modelo passou a ser mais sensível às fraudes, elevando o **Recall** da classe positiva (com queda controlada na Precisão).
* **Otimização com `GridSearchCV`:** busca de hiperparâmetros otimizando diretamente para `scoring='recall'` com validação cruzada (`cv=3`).
* **O que o SHAP mostrou:** utilizando o `TreeExplainer` no modelo XGBoost, as variáveis com maior impacto nas decisões de fraude foram **[ex.: V14, V4, V10, V12]**. *(Cite aqui as 3 ou 4 primeiras variáveis que apareceram no topo do seu `summary_plot` e comente rapidamente o gráfico `waterfall` de uma transação fraudulenta.)*

---

## 5. Diferenças em relação ao projeto da Expert

* Desenvolvimento e execução local no **VS Code** usando ambiente virtual (`.venv`) e Jupyter Notebook (`.ipynb`) em vez do Google Colab.
* Uso de `scale_pos_weight` no **XGBoost** para lidar diretamente com a razão entre classes normais e fraudes no conjunto de treino.
* Aplicação do **SHAP** com visão global (`summary_plot`) em amostra estratificada de teste e explicação local (`waterfall`) para uma fraude real.

---

## Como Executar

1. Clone o repositório e acesse a pasta do projeto:
   ```bash
   git clone [https://github.com/SEU-USUARIO/deteccao-fraude-cartao-credito.git](https://github.com/Everton68/deteccao-fraude-cartao-credito.git)
   cd deteccao-fraude-cartao-credito
