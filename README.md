# Previsão da chance de evasão na graduação

**Análise de fatores influentes e utilização de árvores de decisão para a classificação e predição**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)

Pesquisa de Iniciação Científica que desenvolve modelos de Aprendizado de Máquina baseados em árvores de decisão para prever a situação acadêmica de estudantes de graduação (evasão, matrícula ativa ou conclusão). Os modelos foram treinados e comparados em duas bases de dados: uma pública e outra de uma universidade do interior do estado de São Paulo.

---

## Sumário

- [1. Sobre o projeto](#1-sobre-o-projeto)
- [2. Estrutura do repositório](#2-estrutura-do-repositório)
- [3. Como o projeto foi elaborado](#3-como-o-projeto-foi-elaborado)
- [4. Como executar](#4-como-executar)
- [5. Principais resultados](#5-principais-resultados)
- [6. Relatório completo](#6-relatório-completo)
- [7. Referências e autoria](#7-referências-e-autoria)

---

## 1. Sobre o projeto

### Contexto e problema

A evasão é um dos principais problemas das Instituições de Ensino Superior (IES), públicas e privadas. Quando um aluno desiste antes da titulação, há desperdício de recursos sociais, acadêmicos e econômicos: as instituições públicas não têm retorno sobre o investimento feito, e as privadas perdem uma fonte importante de receita. A falta de modelos ajustados para prever a evasão torna mais difíceis a alocação de recursos e a tomada de decisão dos gestores.

### Proposta

Treinar e comparar modelos de Inteligência Artificial que estimem a chance de um estudante evadir da graduação. Foram usados quatro algoritmos supervisionados baseados em árvores de decisão:

- Árvore de Decisão (*Decision Tree*)
- Floresta Aleatória (*Random Forest*)
- Reforço Adaptativo (*AdaBoost*)
- Reforço de Gradiente (*Gradient Boosting*)

### Objetivos

- **Geral:** obter o melhor modelo de Aprendizado de Máquina para cada base de dados, segundo a métrica de acurácia.
- **Específicos:**
  - mapear e analisar as variáveis preditoras das duas bases;
  - treinar e avaliar os modelos com a métrica definida;
  - comparar os resultados e escolher o melhor modelo para cada base.

### Bases de dados

| Base | Origem | Descrição |
|---|---|---|
| *Predict Students' Dropout and Academic Success* | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (pública) | 4.424 estudantes de graduação de uma instituição de ensino superior de Portugal, 36 variáveis preditoras e a variável alvo `Target` (*Dropout*, *Enrolled*, *Graduate*). |
| Universidade do interior do estado de São Paulo | Cedida pela instituição (confidencial) | Dados anonimizados de estudantes. **Não são distribuídos neste repositório.** |

### Aplicações esperadas

- **Acompanhamento de coortes:** identificar quais estudantes de um grupo estão mais suscetíveis à evasão, à retenção ou ao sucesso acadêmico.
- **Projeção da taxa de evasão total:** apoiar a IES na alocação de recursos e em decisões mais assertivas.

O estudo não tem como foco discutir as causas da evasão.

---

## 2. Estrutura do repositório

```
previsao-da-chance-de-evasao/
├── data/
│   └── public/
│       ├── raw/          # base pública original (UCI), separada por ";"
│       └── processed/    # base pública convertida para CSV separado por ","
├── notebooks/
│   ├── 01_analysis_predict_students_dropout_and_academic_success.ipynb   # análise e modelos da base pública
│   └── 02_analysis_university_in_the_interior_sao_paulo_state.ipynb      # análise e modelos da base universitária
├── reports/
│   └── 01_final_report_scientific_research.pdf   # relatório final da pesquisa
├── requirements.txt      # pacotes e versões utilizados
└── README.md
```

---

## 3. Como o projeto foi elaborado

### Metodologia: KDD

O trabalho segue o processo de **Descoberta de Conhecimento em Bancos de Dados** (*Knowledge Discovery in Databases*, KDD) de Fayyad, Piatetsky-Shapiro e Smyth (1996), na versão simplificada de cinco etapas. Os dois notebooks estão organizados de acordo com essas etapas.

| Etapa | Base pública (notebook 01) | Base universitária (notebook 02) |
|---|---|---|
| **1. Seleção** | Obtenção da base no UCI Machine Learning Repository. | Uso dos dados anonimizados cedidos pela universidade: uma base cadastral e outra acadêmica. |
| **2. Pré-processamento** | Verificação de tipos, valores ausentes e duplicados. Correção de escala das notas médias do 1º e do 2º semestre, que tinham valores fora do intervalo de 0 a 20 previsto no dicionário de dados. | Remoção de atributos irrelevantes para o estudo (datas e campos de texto livre) e tratamento dos valores ausentes de notas. |
| **3. Transformação** | Conversão da variável alvo em números: *Dropout* = 0, *Enrolled* = 1, *Graduate* = 2. | Junção das bases cadastral e acadêmica, criação do atributo `trabalha` (engenharia de atributos) e conversão das variáveis categóricas em números. |
| **4. Mineração de dados** | Separação entre variáveis preditoras e alvo e treinamento dos quatro algoritmos. | Separação entre variáveis preditoras e alvo e treinamento dos quatro algoritmos. |
| **5. Interpretação e avaliação** | Cálculo da acurácia no conjunto de teste e comparação dos modelos. | Cálculo da acurácia no conjunto de teste e comparação dos modelos. |

### Configuração do treinamento (igual nas duas bases)

- Divisão em treino e teste com `train_test_split`: **80% treino / 20% teste**, **estratificada** pela variável alvo para reduzir o efeito do desbalanceamento das classes.
- Semente fixa `random_state = 42` para garantir reprodutibilidade.
- Algoritmos com os **hiperparâmetros padrão** do scikit-learn (sem otimização).
- Avaliação pela **acurácia**, com o método `.score()` do scikit-learn no conjunto de teste: **Acurácia = (TP + TN) / (TP + TN + FP + FN)**.

### Ferramentas

- **Linguagem:** Python 3.13.5 (Anaconda 2025.06)
- **Manipulação de dados:** NumPy, pandas, openpyxl
- **Visualização:** Matplotlib, seaborn
- **Aprendizado de máquina:** scikit-learn
- **Ambiente:** Jupyter (JupyterLab/Notebook) e Google Colab. O `watermark` registra a autoria e as versões das bibliotecas.

---

## 4. Como executar

> **Atenção:** só o **notebook 01** (base pública) pode ser reproduzido. A base da universidade é confidencial, não é distribuída e não faz parte deste repositório. O notebook 02 está disponível apenas para leitura, com as saídas da execução original já salvas.

### 4.1 Jupyter local com Anaconda

**Pré-requisitos:** [Anaconda](https://www.anaconda.com/download) (ou Miniconda) e [Git](https://git-scm.com/) instalados.

1. Clone o repositório e entre na pasta:

   ```bash
   git clone https://github.com/Davi-VM/previsao-da-chance-de-evasao.git
   cd previsao-da-chance-de-evasao
   ```

2. Crie e ative um ambiente conda com a mesma versão do Python usada no projeto:

   ```bash
   conda create -n evasao python=3.13.5 -y
   conda activate evasao
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

4. Registre o ambiente como kernel do Jupyter:

   ```bash
   python -m ipykernel install --user --name evasao --display-name "Python (evasao)"
   ```

5. Inicie o Jupyter a partir da raiz do repositório:

   ```bash
   jupyter lab
   ```

6. No navegador, abra `notebooks/01_analysis_predict_students_dropout_and_academic_success.ipynb`, selecione o kernel **Python (evasao)** e execute todas as células (*Run → Run All Cells*).

> **Dica:** os notebooks leem os dados por caminhos relativos à pasta `notebooks/` (por exemplo, `../data/public/processed/...`). Por isso, abra-os pelo Jupyter sem movê-los de pasta.
>
> **Alternativa sem criar ambiente:** o ambiente `base` do Anaconda 2025.06 já traz versões compatíveis da maioria das bibliotecas. Nesse caso, basta rodar `pip install watermark` e seguir a partir do passo 5.

### 4.2 Google Colab

1. Acesse o [Google Colab](https://colab.research.google.com/) e abra o notebook 01 de uma destas formas:
   - **Pelo GitHub:** *Arquivo → Abrir notebook → GitHub*, cole a URL `https://github.com/Davi-VM/previsao-da-chance-de-evasao` e escolha o arquivo `notebooks/01_analysis_predict_students_dropout_and_academic_success.ipynb`;
   - **Por upload:** baixe o notebook do repositório e envie-o pela aba *Upload*.

2. Como o Colab abre só o notebook, sem os dados, insira uma **nova célula no topo** e execute-a. Ela clona o repositório e muda a pasta de trabalho para que os caminhos relativos funcionem:

   ```python
   !git clone https://github.com/Davi-VM/previsao-da-chance-de-evasao.git
   %cd /content/previsao-da-chance-de-evasao/notebooks
   ```

3. *(Opcional)* Para reproduzir exatamente as acurácias publicadas, instale a mesma versão do scikit-learn usada no projeto:

   ```python
   !pip install -q scikit-learn==1.6.1
   ```

4. Execute todas as células: *Ambiente de execução → Executar tudo*.

> **Observações:**
> - A máquina virtual do Colab é temporária. A cada nova sessão, execute de novo a célula de clonagem.
> - Abrir o notebook pelo GitHub e clonar o repositório só funcionam se ele estiver público.

---

## 5. Principais resultados

Acurácia de cada modelo no conjunto de teste (20% dos dados):

**Base pública: *Predict Students' Dropout and Academic Success***

| Modelo | Acurácia |
|---|---:|
| Árvore de Decisão | 69,04% |
| **Floresta Aleatória** | **77,51%** |
| Reforço Adaptativo (AdaBoost) | 74,58% |
| Reforço de Gradiente (Gradient Boosting) | 75,93% |

**Base da universidade do interior do estado de São Paulo**

| Modelo | Acurácia |
|---|---:|
| Árvore de Decisão | 96,42% |
| **Floresta Aleatória** | **96,84%** |
| Reforço Adaptativo (AdaBoost) | 92,79% |
| Reforço de Gradiente (Gradient Boosting) | 96,55% |

### Leitura dos resultados

- **A Floresta Aleatória teve o melhor desempenho nas duas bases.**
- Na base pública, a diferença entre os modelos é grande (de 69,04% a 77,51%). O pior resultado foi o da árvore de decisão simples, e os métodos de *ensemble* ficaram todos acima dela.
- Na base universitária, os resultados ficaram muito próximos (de 92,79% a 96,84%, uma diferença de cerca de 4 pontos percentuais). O pior resultado foi o do AdaBoost.

### Limitações e trabalhos futuros

- Os modelos usaram os **hiperparâmetros padrão** do scikit-learn. Com otimização de hiperparâmetros, outros algoritmos podem superar a Floresta Aleatória.
- A avaliação usou **somente a acurácia**. Estudos futuros podem incluir validação cruzada, *recall* e *F1-Score*, que são mais adequados a bases desbalanceadas.
- O **Processamento de Linguagem Natural** pode ser aplicado às justificativas de evasão, por exemplo para análise de sentimentos e classificação dos comentários dos alunos.
- Um próximo passo é apresentar os modelos aos gestores da universidade que cedeu os dados, para testá-los no uso cotidiano e fechar o ciclo do KDD com o usuário final.

---

## 6. Relatório completo

O relatório final da pesquisa traz o referencial teórico, a metodologia detalhada e a discussão dos resultados: [reports/01_final_report_scientific_research.pdf](reports/01_final_report_scientific_research.pdf).

---

## 7. Referências e autoria

### Principais referências

- REALINHO, V., MARTINS, M. V.; MACHADO, J; BAPTISTA, L. **Predict Students' Dropout and Academic Success** [Dataset]. 2021. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. 2021. Disponível em: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success. Acesso em: 22 fev. 2026.
- MARTINS, M. V.; TOLLEDO, D.; MACHADO, J.; BAPTISTA, L. M. T.; REALINHO, V. Early prediction of student’s performance in higher education: a case study. _In_: ROCHA, Á.; ADELI, H.; DZEMYDA, G.; MOREIRA, F.; RAMALHO CORREIA, A. M. (ed.). **Trends and Applications in Information Systems and Technologies: WorldCIST 2021**. Cham: Springer, 2021. (Advances in Intelligent Systems and Computing, v. 1365). p. 166-175. Disponível em: https://link.springer.com/chapter/10.1007/978-3-030-72657-7_16. Acesso em: 10 fev. 2026.
- FAYYAD, Usama; PIATETSKY-SHAPIRO, Gregory; SMYTH, Padhraic. From Data Mining to Knowledge Discovery in Databases. **AI Magazine**, [s. l.], v. 17, n. 3, p. 37-54, 1996.

As demais referências estão no [relatório final](reports/01_final_report_scientific_research.pdf).

### Autoria

- **Autor:** Davi Vieira Muniz
- **Orientadora:** Profa. Dra. Jaqueline Brigladori Pugliesi
- **Instituição:** Uni-FACEF – Centro Universitário Municipal de Franca, Programa de Iniciação Científica (2025–2026)
