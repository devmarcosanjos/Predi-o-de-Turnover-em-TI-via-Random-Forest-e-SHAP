# Predição de Turnover de Talentos em Tecnologia via Random Forest

Pipeline completo de **HR Analytics preditivo** para predição de *turnover* (churn)
de colaboradores, aplicado ao **IBM HR Analytics Employee Attrition & Performance Dataset**.

O trabalho replica e estende a metodologia de Sharma et al. (2025), com as
contribuições de Manoharan et al. (2025) em tratamento de desbalanceamento e
interpretabilidade, e de Angulakshmi et al. (2024) em Predictive HR Analytics.

> **Questão de pesquisa:** seriam as remunerações e os novos desafios profissionais
> os únicos motivadores reais para a evasão de colaboradores em organizações de
> tecnologia? A análise SHAP responde empiricamente que **não** — `OverTime`,
> `JobSatisfaction` e `YearsSinceLastPromotion` superam `MonthlyIncome` no peso preditivo.

## Estrutura do pipeline

O script `hr_attrition_random_forest.py` está organizado em seis etapas, alinhadas
às seções do artigo:

| Etapa | Descrição |
| --- | --- |
| **1 — EDA** | Análise exploratória: desbalanceamento, valores ausentes, estatísticas descritivas, boxplots, matriz de correlação e testes qui-quadrado |
| **2 — Pré-processamento** | Target binária, `StandardScaler`, `OneHotEncoder` via `ColumnTransformer`, divisão 80/20 estratificada sem *data leakage* |
| **3 — Comparação Baseline** | Logistic Regression vs Decision Tree vs Random Forest (`class_weight='balanced'`) |
| **4 — Otimização** | `GridSearchCV` com `StratifiedKFold` (k=5), `scoring='recall'`, 81 combinações |
| **5 — Avaliação** | Múltiplas métricas, curvas ROC, matrizes de confusão, calibração de *threshold* (0,5 → 0,3) e sumário comparativo com a literatura |
| **6 — SHAP** | Interpretabilidade com `TreeExplainer`: bar plot, beeswarm, waterfall e decision plot |

## Resultados principais

- **Random Forest** supera LR e DT em AUC-ROC (0,875 vs 0,868 vs 0,588)
- AUC-ROC convergente com Angulakshmi et al. (2024) e próximo a Sharma et al. (2025, 0,923)
- Top fatores de attrition (SHAP): `OverTime`, `JobSatisfaction`, `YearsSinceLastPromotion`
- `MonthlyIncome` em 4º lugar — fatores não-financeiros dominam a hierarquia preditiva

## Instalação

```bash
pip install pandas numpy scipy scikit-learn shap plotly matplotlib kagglehub
```

## Execução

### Opção 1 — Google Colab (recomendado)

Abra o notebook **`IBM_HR_Attrition_RF_Colab.ipynb`** no Colab (*File → Upload notebook*,
ou suba o arquivo para o GitHub e use o badge *Open in Colab*) e execute as células em
ordem. A primeira célula já instala `shap` e `kagglehub`; as figuras Plotly e SHAP
renderizam inline na saída de cada célula.

### Opção 2 — Script local

```bash
python hr_attrition_random_forest.py
```

O script salva os artefatos (figuras `.html`/`.png` e tabelas `.csv`) no diretório `./outputs/`.

### Autenticação no Kaggle

O dataset é baixado automaticamente via `kagglehub`. Configure suas credenciais Kaggle
(`~/.kaggle/kaggle.json`) ou as variáveis `KAGGLE_USERNAME` e `KAGGLE_KEY`. No Colab,
o próprio notebook traz uma célula com as duas formas (upload do `kaggle.json` ou *Secrets*).

## Dataset

[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
— 1470 registros, 35 atributos, desbalanceamento 5,2:1 (16,1% attrition).

## Referências

- [5] Angulakshmi et al., *Predictive HR Analytics*, IC3I, 2024.
- [6] Sharma et al., *Data-Driven Insights: HR Analytics*, IJRASET, 2025.
- [7] Manoharan et al., *HR Analytics: Predicting Employee Turnover*, ICDISS, 2025.
- [9] Lundberg et al., *From local explanations to global understanding*, Nature Machine Intelligence, 2020.

## Autor

Marcos Alexandre dos Anjos — PPGI-CP/DV, UTFPR
