<div align="center">

  <h1>영수증 상품명 복원 · Receipt Product Name Restoration</h1>

  <p><strong>코드가 없던 5년을, 상품명 원문만으로 되살리기.</strong><br>2026 농촌진흥청 농산물 소득조사·농식품 소비정보 데이터 활용 아이디어 경진대회 출품작 · 방법론 코드</p>

  <p>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?labelColor=003764&logo=python&logoColor=white">
    <img alt="pandas" src="https://img.shields.io/badge/pandas-NumPy%20·%20SciPy-150458?labelColor=003764">
    <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-embeddings-005CED?labelColor=003764">
    <img alt="데이터 미포함" src="https://img.shields.io/badge/data-not%20included-E4032E?labelColor=003764">
  </p>

  <p>
    <a href="#problem"><strong>문제 정의</strong></a> ·
    <a href="#pipeline"><strong>파이프라인</strong></a> ·
    <a href="#methods">4가지 복원 방법</a> ·
    <a href="#ideas">핵심 아이디어</a> ·
    <a href="#files">파일 구성</a> ·
    <a href="#env">실행 환경</a>
  </p>

</div>

![RPNR 프로젝트 소개 일러스트](docs/images/rpnr-hero.svg)

<p align="center"><sub>프로젝트 소개용 일러스트입니다. 실제 데이터나 분석 결과를 담고 있지 않습니다.</sub></p>

> **이 저장소에는 데이터가 없습니다. 순수 알고리즘·파이프라인 코드만 공개합니다.**
>
> 농촌진흥청으로부터 데이터를 제공받을 때 제출한 데이터 반출신청서에 따라, 원본 데이터(원시자료)는 제3자에게 양도할 수 없고 경진대회 참여 목적 외로 사용할 수 없습니다. 이에 따라 **원본 데이터, 원본 데이터에서 파생된 중간 산출물(parquet/xlsx/csv), 분석 결과 수치는 포함하지 않았습니다.** 코드 내 모든 데이터 경로는 자리표시자(`./data/...`)로 치환되어 있어 그대로 실행되지 않습니다.

<a id="problem"></a>

## 문제 정의 · 같은 품목, 다른 이름

영수증 상품명 원문은 표기가 제각각이라, 같은 품목이 서로 다른 텍스트로 기록됩니다. 산지·인증 표시, 중량·수량 단위, 괄호 안 규격, 띄어쓰기와 특수문자가 매장과 시기마다 다르게 붙기 때문입니다.

여기에 더해 **세부 품목코드(`product_code`)가 시기에 따라 있다가 없습니다.**

| 구간 | `product_code` | 역할 |
| :--- | :--- | :--- |
| **2016 ~ 2020** | 전부 비어 있음 | 복원 대상 |
| **2021 ~ 2025** | 채워져 있음 | "교과서" — 학습·평가 기준 |

목표는 2021년 이후 코드가 있는 구간을 교과서로 삼아, **코드가 없는 2016~2020년 구간의 상품명 원문만 보고 세부 품목코드를 복원**하는 것입니다. 복원이 끝나면 2016~2025년을 하나의 연속된 시계열로 분석할 수 있습니다.

<a id="pipeline"></a>

## 파이프라인 · 원본에서 분석까지

<p align="center">
  <img src="docs/images/rpnr-pipeline.svg" width="900" alt="원본 엑셀을 parquet로 변환하고, 상품명을 정규화하고, 4가지 방법을 비교평가한 뒤, 규칙기반과 문자열 유사도로 최종 복원해 2016~2025년 연속 시계열로 분석하는 흐름">
</p>

<details>
<summary>파일 단위 흐름 보기 · Mermaid flowchart</summary>

```mermaid
flowchart LR
    A["원본 엑셀<br/>(대분류별)"] --> B["parquet 변환<br/>convert_to_parquet.py"]
    B --> C["상품명 정규화<br/>lib_text_normalize.py"]
    C --> D{"4가지 방법<br/>비교평가<br/>eval_harness.py"}
    D --> E["규칙기반 + 유사도<br/>최종 복원<br/>finalize_restoration.py"]
    E --> F["코드 신설 시점 탐지<br/>lib_code_timeline.py"]
    E --> G["시도·재구매 분리<br/>누적 침투율<br/>lib_trial_repeat.py"]

    classDef data fill:#0a2f55,stroke:#7fa8d1,color:#eff6fc
    classDef step fill:#003764,stroke:#3f6e9e,color:#eff6fc
    classDef pick fill:#e4032e,stroke:#e4032e,color:#ffffff
    class A,B data
    class C,D,F,G step
    class E pick
```

</details>

<details>
<summary>평가 방식 상세 보기 · 정답 없이 정확도를 재는 법</summary>

2016~2020년 구간에는 정답 코드가 없으므로, 직접 정확도를 잴 수 없습니다. 대신 **코드가 있는 2021년 이후 구간에서 일부를 떼어 코드를 가리고**, 나머지를 레퍼런스로 삼아 각 방법이 가려진 코드를 맞히는지 채점합니다.

```mermaid
flowchart TB
    P["2021~2025 · 코드 있음"] --> S["세부 품목(detail)별 층화 추출"]
    S --> T["테스트 · 코드 가림"]
    S --> R["레퍼런스 · 학습 허용"]
    R --> O["OOV 플래그<br/>레퍼런스에 없는 상품명"]
    T --> O
    R --> M["각 방법의 예측"]
    T --> M
    M --> E["커버리지 · 정확도<br/>OOV / non-OOV 별도 집계"]
    O --> E
```

모든 방법은 같은 인터페이스를 구현합니다.

```python
predict_batch(test: pd.DataFrame, reference: pd.DataFrame) -> list  # 코드 또는 None
evaluate(predict_batch, reference, test)
```

</details>

<a id="methods"></a>

## 4가지 복원 방법

![정답 없이 정확도를 재는 벤치마크 구조와, 규칙기반·문자열 유사도·문장 임베딩·로지스틱 회귀 4가지 방법의 채택 여부를 보여주는 일러스트](docs/images/rpnr-methods.svg)

| 방법 | 방식 | 결정 규칙 | 최종 채택 |
| :--- | :--- | :--- | :---: |
| **① 규칙기반** | 정규화한 상품명 완전 일치 | 같은 (세부 품목, 정규화 상품명)에서 가장 많이 쓰인 코드 | ✅ 1순위 |
| **② 문자열 유사도** | RapidFuzz 편집거리 | 같은 세부 품목 안에서 최근접 후보 (score cutoff 적용) | ✅ ①이 못 찾은 행 보완 |
| **③ 문장 임베딩** | ONNX Runtime 문장 임베딩 | 같은 세부 품목 안에서 코사인 유사도 최근접 | 참고용 |
| **④ 분류기** | ③과 같은 임베딩 입력 | NumPy/SciPy로 직접 구현한 다항 로지스틱 회귀 (L-BFGS-B) | 비교용 |

<details>
<summary>벤치마크한 임베딩 모델</summary>

모델 선택 자체를 실험 변수로 두고, Hugging Face Hub에 ONNX가 이미 공개된 모델을 비교했습니다.

| 모델 | 비고 |
| :--- | :--- |
| `jhgan/ko-sroberta-multitask` | 한국어 특화 SBERT |
| `intfloat/multilingual-e5-small` | `query: ` 접두어 적용 |
| `intfloat/multilingual-e5-base` | `query: ` 접두어 적용 |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 경량 다국어 |
| `sentence-transformers/distiluse-base-multilingual-cased-v2` | 다국어 |
| `BAAI/bge-m3` | 대형 다국어 · 외부 가중치 파일(`model.onnx_data`) |

</details>

<a id="ideas"></a>

## 핵심 아이디어

| 아이디어 | 내용 |
| :--- | :--- |
| **OOV 정의를 방법의 출력과 분리** | 어떤 방법을 쓰든, 테스트 상품명이 레퍼런스에 한 번도 등장하지 않았으면 OOV로 **미리** 정의합니다 (`eval_harness.compute_oov_flags`). 이렇게 하면 "복원이 어려운 건 특정 방법의 성능 문제가 아니라 데이터 자체의 구조적 한계"라는 걸 방법과 무관하게 보일 수 있습니다. |
| **같은 표현에서 결정규칙만 비교** | 최근접 탐색(③)과 학습된 분류기(④)에 **동일한 임베딩 벡터**를 넣어, "표현의 차이"가 아니라 "결정규칙의 차이"만 분리해서 봅니다. |
| **벤치마크와 실제 적용의 괴리** | 같은 시기 데이터로 잰 정확도는 시간이 떨어진 데이터에 적용했을 때의 정확도를 과대평가할 수 있습니다. 가능하면 외삽 대신 직접 측정을 우선합니다. |
| **보수적인 정규화** | 더 느슨한 정규화 규칙은 벤치마크에서 커버리지는 조금 늘리지만 충돌을 더 크게 늘렸습니다. 남은 커버리지 격차는 정규화가 아니라 ②·③의 몫으로 둡니다. |

<a id="files"></a>

## 파일 구성

| 파일 | 단계 | 역할 |
| :--- | :--- | :--- |
| [`convert_to_parquet.py`](convert_to_parquet.py) | 준비 | 원본 엑셀 → parquet 변환, 연도별 dtype 불일치 정리 |
| [`lib_text_normalize.py`](lib_text_normalize.py) | 준비 | 영수증 상품명 정규화 (특수문자·수량단위·괄호 제거, 선택적 MeCab 형태소 분리) |
| [`eval_harness.py`](eval_harness.py) | 평가 | 4가지 복원 방법 공통 비교평가 프레임워크, OOV 플래그 정의 |
| [`restore_precode_products.py`](restore_precode_products.py) | 복원 | 규칙기반 방법 단독 적용 |
| [`finalize_restoration.py`](finalize_restoration.py) | 복원 | 규칙기반 + 유사도 조합 최종 복원 파이프라인 |
| [`lib_code_timeline.py`](lib_code_timeline.py) | 분석 | 코드 신설 이전/이후 구간 탐지, 날짜 파싱 (문자열·엑셀 일련번호 혼재 처리) |
| [`lib_trial_repeat.py`](lib_trial_repeat.py) | 분석 | 가구 단위 시도구매/재구매 분리, 정착곡선(누적 침투율), 패널 이탈 보정 |

<a id="env"></a>

## 실행 환경

| 구분 | 사용 |
| :--- | :--- |
| **데이터** | pandas, NumPy, parquet, Excel(`calamine` 엔진) |
| **텍스트** | `re`·`unicodedata` 기반 정규화, MeCab(선택), RapidFuzz |
| **임베딩** | Hugging Face `transformers`(토크나이저), `huggingface_hub`, ONNX Runtime |
| **분류기** | SciPy `optimize.minimize`(L-BFGS-B)로 직접 구현한 소프트맥스 회귀 |

> **왜 PyTorch·scikit-learn이 없나요?**
>
> `sklearn.linear_model.LogisticRegression`과 `torch` 기반 라이브러리는 개발 환경의 보안 정책에서 로드가 차단되어, 분류기는 `scipy.optimize`로 소프트맥스 회귀를 직접 구현했고 임베딩은 ONNX Runtime으로 실행합니다. 일반적인 환경에서는 `sentence-transformers`/`scikit-learn`을 그대로 사용해도 무방합니다.

---

<div align="center">
  <p><strong>표기가 제각각인 영수증에서, 이어지는 10년의 시계열로.</strong></p>
  <sub>원본 데이터·파생 산출물·분석 결과 수치는 데이터 반출 조건에 따라 포함하지 않습니다.</sub>
</div>
