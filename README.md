# GT Framework: LLM 기반 근거이론 자동 분석 도구

텍스트 데이터를 입력하면 **Strauss & Corbin의 근거이론 방법론**에 따라
질적 분석을 자동으로 수행하는 Python 프레임워크입니다.
**두 가지 분석 모드**를 제공합니다.

```
모드 A (iterative): 문서 하나씩 → 코딩+차원갱신 반복 → 포화 판단 → 패러다임 → 과정분석
모드 B (full):      전체 일괄코딩 → 축코딩 → 선택코딩 → 패러다임 → 과정분석
```

---

## 누가, 언제 쓰나?

- **질적 연구자**: 인터뷰, 설문 응답, 현장 노트 등을 체계적으로 분석할 때
- **사회과학 연구**: 근거이론 방법론으로 논문을 작성할 때
- **대규모 텍스트**: 수십~수천 건의 텍스트를 일일이 수작업 코딩하기 어려울 때
- **탐색적 연구**: 사전 가설 없이 데이터에서 이론을 도출하고 싶을 때

---

## 1. 설치 (1분)

### 필수 조건
- Python 3.10 이상
- Google Gemini API 키 (무료 발급: https://aistudio.google.com/apikey)

### 패키지 설치

```bash
pip install google-genai
```

> OpenAI나 Ollama 등 다른 LLM을 사용하려면: `pip install openai`

### API 키 설정

```bash
# Linux/Mac
export GEMINI_API_KEY="AIzaSy..."

# Windows PowerShell
$env:GEMINI_API_KEY="AIzaSy..."
```

> 프로젝트 상위 디렉토리에 `.env` 파일이 있으면 자동으로 로딩됩니다.

---

## 2. 데이터 준비

분석할 텍스트 데이터를 **CSV, JSON, 또는 JSONL** 형식으로 준비합니다.

### CSV 예시 (`interviews.csv`)

```csv
id,respondent,answer
P01,김OO,"처음에는 막막했어요. 월세도 못 낼 것 같았고..."
P02,이OO,"부모님 도움 없이는 서울에서 살 수 없었어요..."
P03,박OO,"회사를 그만두고 나서야 내가 뭘 좋아하는지 알게 됐어요..."
```

### JSON 예시 (`documents.json`)

```json
[
  {"id": "D01", "title": "사례1", "content": "인터뷰 전문 텍스트..."},
  {"id": "D02", "title": "사례2", "content": "인터뷰 전문 텍스트..."}
]
```

### JSONL 예시 (`data.jsonl`)

```
{"id": "1", "text": "응답 텍스트...", "group": "20대"}
{"id": "2", "text": "응답 텍스트...", "group": "30대"}
```

여러 필드를 합쳐서 분석할 수 있습니다: `"text_fields": ["question", "answer", "followup"]`

---

## 3. 설정 파일 만들기

### 방법 1: 자동 생성

```bash
cd gt_framework
python run.py init
# → gt_config.json 파일이 생성됩니다
```

### 방법 2: 직접 작성

`gt_config.json`:

```json
{
  "input_file": "interviews.csv",
  "text_fields": ["answer"],
  "id_field": "id",
  "metadata_fields": ["respondent"],
  "group_field": null,
  "api_key": "",
  "model": "gemini-2.5-flash",
  "output_dir": "./gt_output",
  "categories": [],
  "min_frequency": 2,
  "temperature": 0.2,
  "batch_sleep": 0.5
}
```

### 설정 항목 설명

| 항목 | 필수 | 기본값 | 설명 |
|---|:---:|---|---|
| `input_file` | O | - | 분석할 데이터 파일 경로 |
| `text_fields` | O | `["text"]` | 분석할 텍스트가 담긴 필드명. 여러 개 가능 |
| `id_field` | | `"id"` | 각 문서의 고유 ID 필드. 없으면 자동 번호 부여 |
| `metadata_fields` | | `[]` | 결과에 함께 보존할 필드 (예: 응답자명, 날짜) |
| `group_field` | | `null` | 집단별 교차분석용 필드 (예: "연령대", "지역") |
| `api_key` | O | 환경변수 | Gemini API 키. 비워두면 `GEMINI_API_KEY` 환경변수 사용 |
| `model` | | `"gemini-2.5-flash"` | 사용할 모델명 |
| `output_dir` | | `"./gt_output"` | 결과 저장 폴더 |
| `categories` | | `[]` | 사전 정의 카테고리. **비워두면 순수 귀납적** 분석 |
| `min_frequency` | | `2` | 이 빈도 미만 코드는 3단계 입력에서 제외 (배치 모드) |
| `temperature` | | `0.2` | LLM 생성 온도. 낮을수록 일관된 결과 |
| `batch_sleep` | | `0.5` | API 호출 간 대기 시간(초). 429 에러 시 늘리기 |
| `min_text_length` | | `50` | 이보다 짧은 문서는 건너뜀 |
| `max_evidences_per_code` | | `5` | 코드당 보존할 원문 인용 수 |

### `categories` 사전 정의 vs 비움

```json
// 순수 귀납적 (권장) — LLM이 자유롭게 분류
"categories": []

// 연역적-귀납적 혼합 — 미리 정한 틀 안에서 코딩
"categories": ["인지적 요인", "정서적 요인", "행동적 요인", "환경적 요인"]
```

---

## 4. 분석 실행 — 두 가지 모드

이 프레임워크는 **두 가지 분석 모드**를 제공합니다.
연구 설계와 데이터 규모에 맞게 선택하세요.

---

### 모드 A: 반복적 비교 분석 (`iterative`) — 정통 근거이론

```bash
python run.py --config gt_config.json iterative
```

**Glaser & Strauss(1967)의 지속적 비교법(constant comparative method)** 을 구현합니다.
문서를 **하나씩** 코딩하면서 잠정적 차원을 **점진적으로 생성·수정**하고,
새로운 개념이 더 이상 나오지 않으면 **이론적 포화(theoretical saturation)** 로 판단하여 종료합니다.
포화 판단 후 **패러다임 모형**과 **과정 분석**까지 자동으로 이어집니다.

```
문서1 코딩 → 차원 6개 생성 (NEW=6)
문서2 코딩 → 기존 흡수 4개, 신규 2개, 수정 1개 (차원 6→8)
문서3 코딩 → 기존 흡수 5개, 신규 1개 (차원 8→9)
...
문서N 코딩 → 흡수만 발생, 3회 연속 신규 없음 → 이론적 포화 → 종료
     ↓
패러다임 모형 구성 (6요소 구조화)
     ↓
과정 분석 (단계/전환점/피드백 루프)
```

**실행 흐름 (3단계)**:
1. **반복적 비교 코딩**: 문서 1건씩 코딩 → 기존 차원과 비교 → 차원 갱신 (ABSORB/NEW/MODIFY) → 포화 판단
2. **패러다임 모형**: 최종 차원을 6요소(인과적 조건, 중심 현상, 맥락, 중재적 조건, 전략, 결과)로 구조화
3. **과정 분석**: 현상의 시간적 전개를 단계/전환점/피드백으로 분석

| 항목 | 설명 |
|---|---|
| **적합한 경우** | 인터뷰 20~50건, 학위논문·학술논문용 정통 근거이론 |
| **방법론적 강점** | 이론적 포화 판단, 범주의 점진적 정교화, 분석 과정 자체가 논문에 기술 가능 |
| **LLM 호출** | 문서당 2회 (코드 추출 + 차원 비교·갱신) + 패러다임·과정 각 1회 |
| **출력** | `iterative_coding/` + `04_paradigm_model/` + `05_process_analysis/` |

---

### 모드 B: 배치 분석 (`full`) — 대규모 탐색적 분석

```bash
python run.py --config gt_config.json full
```

전체 코퍼스를 **일괄 처리**합니다. 5단계를 순차적으로 실행합니다.

```
전체 문서 1건씩 코딩 → 빈도 집계 + 유사코드 통합 → 차원 도출 → 패러다임 → 과정분석
```

**실행 흐름 (5단계)**:
1. **개방 코딩**: 전체 문서를 1건씩 LLM에 보내 코드 추출. `progress.json`으로 중단/재개 가능
2. **축 코딩**: 전체 코드의 빈도 집계 (Python) + LLM으로 유사 코드 통합
3. **선택 코딩**: LLM으로 유사 코드를 상위 차원으로 클러스터링
4. **패러다임 모형**: 차원을 6요소로 구조화
5. **과정 분석**: 시간적 흐름 분석

> **대규모 데이터 처리 방식**: 배치 모드에서도 개방 코딩은 문서를 **1건씩 개별 API 호출**합니다.
> 여러 문서를 하나의 프롬프트에 묶으면 코드 품질이 떨어지고 JSON 파싱이 복잡해지기 때문입니다.
> 대신 `progress.json`으로 진행 상황이 추적되므로, 프로그램을 중단했다가 다시 실행하면
> **이미 처리된 문서는 건너뛰고** 이어서 진행합니다. 이 방식으로 1,473건도 완주한 바 있습니다.
> `batch_sleep`으로 API 호출 간격을 조절할 수 있습니다 (기본 0.5초, 대규모 시 1.0 이상 권장).

| 항목 | 설명 |
|---|---|
| **적합한 경우** | 수백~수천 건 대규모 코퍼스, 탐색적 분석, 패턴 발견 |
| **방법론적 강점** | 전체 데이터의 조감도, 빈도 기반 패턴, 유사코드 통합, 패러다임·과정 분석 |
| **LLM 호출** | 문서당 1회 (코드 추출) + 축코딩·선택코딩·패러다임·과정 각 1회 |
| **출력** | `01_open_coding/` ~ `05_process_analysis/` 5개 폴더 |

---

### 두 모드 비교

| | 모드 A: `iterative` | 모드 B: `full` |
|---|---|---|
| **적합 규모** | 20~50건 (논문용) | 100~수천건 (대규모) |
| **코딩 방식** | 문서 1건씩 코딩 + 차원 비교·갱신 | 전체 1건씩 코딩 (일괄) |
| **차원 생성 시점** | 매 문서 후 점진적 | 3단계(선택 코딩)에서 한 번에 |
| **이론적 포화** | 자동 판단 + 조기 종료 | 없음 |
| **유사코드 통합** | 차원 비교 시 자동 흡수 | 2단계(축 코딩)에서 LLM 통합 |
| **패러다임 모형** | O (자동 실행) | O (자동 실행) |
| **과정 분석** | O (자동 실행) | O (자동 실행) |
| **LLM 호출 수** | 문서당 2회 | 문서당 1회 |
| **중단/재개** | O (progress.json) | O (progress.json) |

### 어떤 모드를 선택할까?

```
인터뷰 20~50건, 논문 작성     →  iterative  (정통 방법론, 포화 판단 가능)
설문 응답 500건, 탐색적 분석  →  full       (효율적 조감, 빈도 분석)
대규모 후 검증                →  full 먼저 → iterative로 포화 확인
```

### 배치 모드: 단계별 실행

```bash
python run.py --config gt_config.json open       # 1단계: 개방 코딩
python run.py --config gt_config.json axial      # 2단계: 축 코딩
python run.py --config gt_config.json selective   # 3단계: 선택 코딩
python run.py --config gt_config.json paradigm    # 4단계: 패러다임 모형
python run.py --config gt_config.json process     # 5단계: 과정 분석
python run.py --config gt_config.json all         # 1~3단계
python run.py --config gt_config.json full        # 1~5단계 전체
```

### 설정 파일 없이 CLI로 실행

```bash
# 반복적 비교 (소규모 인터뷰)
python run.py --input interviews.csv --text-fields "answer" iterative

# 배치 전체 (대규모 데이터)
python run.py --input survey.csv --text-fields "response" full
```

---

## 5. 분석 과정 상세 설명

### 배치 모드의 5단계

#### Stage 1: 개방 코딩 (Open Coding)

> **하는 일**: 각 문서에서 개념/주제를 귀납적으로 추출합니다.
> **사용**: LLM (Gemini)
> **처리 방식**: 문서 1건씩 개별 API 호출. 10건마다 진행 상황 저장.

LLM이 각 텍스트를 읽고 "이 텍스트가 말하는 것"을 코드로 추출합니다.
**사전에 정해진 틀 없이** 텍스트 자체에서 개념이 나옵니다 (귀납적 접근).
모든 코드에 **원문 인용(evidence)** 이 붙어 환각을 방지합니다.

**출력 예시** (`01_open_coding/open_codes.jsonl`):
```json
{
  "id": "P01",
  "coding_result": {
    "codes": [
      {"code": "경제적 불안", "evidence": "처음에는 막막했어요. 월세도 못 낼 것 같았고", "category": "생활"},
      {"code": "미래 불확실성", "evidence": "앞으로 어떻게 될지 전혀 모르겠다는...", "category": "심리"}
    ],
    "summary": "경제적 어려움으로 인한 심리적 불안을 경험하는 청년"
  }
}
```

**중단 후 이어서 실행**: `progress.json`에 완료 목록이 저장되므로, 프로그램을 중단했다가 다시 실행하면 이미 처리된 문서는 건너뜁니다. 수천 건 분석도 여러 세션에 걸쳐 안전하게 수행 가능합니다.

---

#### Stage 2: 축 코딩 (Axial Coding)

> **하는 일**: 전체 코드를 집계하고, 의미적으로 유사한 코드를 통합합니다.
> **사용**: Python (빈도 집계) + LLM (유사 코드 통합)

**Step A — 빈도 집계** (Python, LLM 불필요):
- 전체 코드 인스턴스를 빈도순 정렬
- 카테고리별, 그룹별 분포 계산

**Step B — 유사 코드 통합** (LLM):
개방 코딩에서 같은 개념이 다른 표현으로 추출되는 문제를 해결합니다.

```
통합 전:                              통합 후:
  현장 밀착 취재 (56회)
  현장 밀착형 심층 취재 (23회)    →    현장 밀착 취재 (92회)
  현장 중심의 심층 취재 (13회)
```

통합 매핑은 `merge_mapping.json`에 저장되어 연구자가 추후 검증·수정할 수 있습니다.

> API 키가 없으면 Step B를 건너뛰고 원시 집계만 수행합니다.

---

#### Stage 3: 선택 코딩 (Selective Coding)

> **하는 일**: 유사한 코드를 상위 차원(theme/dimension)으로 통합합니다.
> **사용**: LLM (Gemini)

축 코딩에서 정리된 코드들을 의미적으로 클러스터링하여
**"이 데이터가 말하는 핵심 차원은 무엇인가?"** 에 답합니다.

---

#### Stage 4: 패러다임 모형 (Paradigm Model)

> **하는 일**: Strauss & Corbin(1990, 1998)의 패러다임 모형을 구성합니다.
> **사용**: LLM (Gemini)
> **입력**: 3단계 결과 (또는 iterative 결과)

도출된 차원/코드를 **6가지 구조적 요소**로 분류하여 범주 간 관계를 밝힙니다.

```
  [인과적 조건]
        |
        v
  [맥락] ──→ [중심 현상] ←── [중재적 조건]
                  |
                  v
       [작용/상호작용 전략]
                  |
                  v
              [결과]
```

---

#### Stage 5: 과정 분석 (Process Analysis)

> **하는 일**: 현상이 시간/조건 변화에 따라 어떻게 변화하는지 분석합니다.
> **사용**: LLM (Gemini)
> **입력**: 3단계 결과 + 4단계 결과 (있으면 자동 활용)

패러다임 모형이 **정적 구조**라면, 과정 분석은 **동적 흐름**을 포착합니다.

```
  [위기 인식] ──→ [적응 시도] ──→ [안정화/재위기]
       ↑                                    |
       └────── 피드백 루프 ──────────────────┘
```

---

### 반복적 비교 모드의 흐름

`iterative` 모드에서는 1~3단계가 **하나의 반복 루프 안에서 통합 수행**됩니다.

```python
for doc in corpus:                          # 문서 하나씩
    codes = LLM(doc)                        # ← 개방 코딩
    for code in codes:                      # ← 축 코딩 (비교)
        if code in existing_dims: ABSORB    #    기존 차원 → 빈도 +1
        elif new_concept: NEW               #    새 개념 → 차원 추가
        elif refine_needed: MODIFY          #    기존 차원 정의 수정
    if 3회 연속 NEW=0: break                # ← 이론적 포화 → 종료 (선택 코딩 완료)

paradigm_model(final_dims)                  # ← 패러다임 모형
process_analysis(final_dims + paradigm)     # ← 과정 분석
```

매 문서 후 차원 스냅샷이 `dimensions_evolution.jsonl`에 저장되어, 논문에서 "몇 번째 인터뷰에서 핵심 범주가 형성되었고, 몇 번째부터 이론적 포화에 도달했는지"를 기술할 수 있습니다.

---

## 6. 결과 폴더 구조

### 배치 모드 (`full`)

```
gt_output/
├── 01_open_coding/
│   ├── open_codes.jsonl            ← 문서별 코딩 결과
│   └── progress.json               ← 진행 상황 (중단 시 재개용)
├── 02_axial_coding/
│   ├── raw_aggregation_report.md   ← 통합 전 빈도표
│   ├── merge_mapping.json          ← 유사코드 통합 매핑 (검증용)
│   ├── aggregation_report.md       ← 통합 후 최종 빈도표
│   └── codes_for_clustering.json   ← 3단계 입력 데이터
├── 03_selective_coding/
│   ├── derived_dimensions.json     ← 도출된 차원/테마
│   ├── dimension_report.md         ← 차원 분석 리포트
│   └── raw_response.json           ← LLM 원본 응답 (디버깅용)
├── 04_paradigm_model/
│   ├── paradigm_model.json         ← 6요소 구조 모형
│   ├── paradigm_model_report.md    ← 리포트 + 다이어그램
│   └── raw_input.txt               ← LLM 입력 텍스트 (재현용)
└── 05_process_analysis/
    ├── process_analysis.json       ← 단계/전환점/피드백 루프
    ├── process_analysis_report.md  ← 리포트 + 흐름도
    └── raw_input.txt               ← LLM 입력 텍스트 (재현용)
```

### 반복적 비교 모드 (`iterative`)

```
gt_output/
├── iterative_coding/
│   ├── open_codes.jsonl            ← 문서별 코딩 결과
│   ├── dimensions_evolution.jsonl  ← 매 문서 후 차원 스냅샷 (진화 로그)
│   ├── final_dimensions.json       ← 최종 차원
│   ├── iteration_report.md         ← 반복 과정 리포트 (NEW/ABSORB/MODIFY 표)
│   └── progress.json               ← 진행 상황
├── 04_paradigm_model/
│   ├── paradigm_model.json         ← 6요소 구조 모형
│   └── paradigm_model_report.md
└── 05_process_analysis/
    ├── process_analysis.json       ← 단계/전환점/피드백
    └── process_analysis_report.md
```

---

## 7. LLM 설정

### Google Gemini (기본, 권장)

```bash
pip install google-genai
export GEMINI_API_KEY="AIzaSy..."
```

```json
{
  "model": "gemini-2.5-flash"
}
```

> model에 "gemini"가 포함되면 자동으로 Gemini 클라이언트를 사용합니다.

### OpenAI

```bash
pip install openai
export GT_API_KEY="sk-..."
```

```json
{
  "api_base_url": "https://api.openai.com/v1",
  "api_key": "sk-...",
  "model": "gpt-4o-mini"
}
```

### Ollama (로컬, 무료)

```bash
pip install openai
ollama serve
```

```json
{
  "api_base_url": "http://localhost:11434/v1",
  "api_key": "ollama",
  "model": "llama3.1"
}
```

---

## 8. 커스텀 프롬프트

연구 목적에 맞게 LLM 시스템 프롬프트를 교체할 수 있습니다.

```json
{
  "open_coding_prompt": "당신은 교육학 질적 연구 전문가입니다.\n\n주어진 인터뷰에서 교사의 교수 신념과 관련된 개념을 모두 추출하세요.\n...",
  "selective_coding_prompt": "..."
}
```

> 설정하면 기본 프롬프트를 완전히 대체합니다.

---

## 9. 자주 묻는 질문

### Q: 중간에 프로그램이 멈추면?
**A**: 그대로 다시 실행하세요. 두 모드 모두 `progress.json`으로 완료 목록을 추적하므로 이미 처리된 문서는 건너뜁니다.

### Q: 대규모 데이터(1,000건+)에서 배치 처리를 하나?
**A**: 아닙니다. 문서를 **1건씩 개별 API 호출**합니다. 여러 문서를 하나의 프롬프트에 묶으면 코드 품질이 떨어지고 JSON 파싱이 복잡해지기 때문입니다. 대신 `progress.json`으로 중단/재개가 되므로 수천 건도 여러 세션에 걸쳐 안전하게 수행할 수 있습니다. 이 방식으로 1,473건을 완주한 바 있습니다.

### Q: API 비용이 얼마나 드나?
**A**: Gemini Flash는 무료 할당량이 넉넉합니다. 문서 100건 기준 약 $0.01~0.05 수준입니다.
대규모 분석 시 `batch_sleep`을 1.0 이상으로 설정하면 할당량 소진을 늦출 수 있습니다.

### Q: 한국어 데이터도 되나?
**A**: 네. Gemini는 한국어를 잘 처리하며, 코드명과 분석 결과도 한국어로 출력됩니다.

### Q: categories를 비워야 하나, 채워야 하나?
**A**: 순수 귀납적 분석이면 비우세요 (`[]`). 특정 이론 틀이 있으면 채우세요.

### Q: 2단계 유사 코드 통합이 부정확하면?
**A**: `merge_mapping.json`에서 확인하고 수정한 후 3단계를 재실행하면 됩니다.

### Q: 패러다임 모형이나 과정 분석 없이 논문을 쓸 수 있나?
**A**: 배치 모드에서 `all` (1~3단계)만 실행하면 됩니다. 4~5단계는 Strauss & Corbin 정통 방법론의 심화 분석입니다.

### Q: iterative 모드에서도 패러다임 모형과 과정 분석이 나오나?
**A**: 네. 반복적 비교 코딩 → 패러다임 모형 → 과정 분석 순으로 자동 실행됩니다.

---

## 10. 근거이론 방법론 용어 해설 (Strauss & Corbin 버전)

이 프레임워크는 **Strauss & Corbin(1990, 1998)의 체계적 근거이론(Systematic Grounded Theory)** 을 따릅니다.

---

### 10.1 코딩의 3단계

#### 개방 코딩 (Open Coding)

데이터를 줄 단위로 읽으며 **개념(concept)** 을 명명하고, 유사한 개념을 묶어 **범주(category)** 를 형성하는 첫 단계입니다. 연구자의 사전 가설이 아니라 데이터 자체에서 개념이 도출됩니다(귀납적 접근).

| 용어 | 정의 | 본 도구에서의 구현 |
|---|---|---|
| **개념(concept)** | 데이터에서 추출된 개별 아이디어 | 각 `code` |
| **범주(category)** | 유사 개념의 상위 그룹 | 각 코드의 `category` |
| **속성(property)** | 범주의 특성 | 코드의 `evidence`로 포착 |
| **차원(dimension)** | 속성이 변이하는 연속선 | 선택 코딩에서 도출하는 차원 |

**본 도구**: `open_coding.py` (배치) / `iterative_coding.py` Step 1

#### 축 코딩 (Axial Coding)

개방 코딩에서 해체된 범주들을 다시 **관계(axis)로 연결**하는 단계입니다. 하나의 범주를 중심에 놓고 그 주변의 조건, 전략, 결과를 연결합니다. 이 단계에서 **패러다임 모형**이 활용됩니다.

| 용어 | 정의 | 본 도구에서의 구현 |
|---|---|---|
| **하위 범주** | 범주를 구성하는 하위 개념 | `axial_coding.py`의 빈도 집계 |
| **유사 코드 통합** | 같은 개념의 다른 표현 병합 | `axial_coding.py` Step B (LLM) |
| **관계 진술** | "A는 B의 조건이다" | `paradigm_model.py`의 relationships |

**본 도구**: `axial_coding.py` + `paradigm_model.py` (배치) / `iterative_coding.py` Step 2의 ABSORB/NEW/MODIFY

#### 선택 코딩 (Selective Coding)

**핵심 범주(core category)** 를 선택하고, 모든 다른 범주를 이 핵심 범주를 중심으로 통합하여 **이론적 설명(storyline)** 을 완성하는 최종 단계입니다.

**본 도구**: `selective_coding.py` (배치) / `iterative_coding.py`의 최종 차원

---

### 10.2 패러다임 모형 (Paradigm Model)

Strauss & Corbin(1990, 1998)이 축 코딩에서 범주 간 관계를 구조적으로 연결하기 위해 제시한 6요소 분석 틀입니다.

| 요소 | 정의 | 예시 |
|---|---|---|
| **인과적 조건** (causal conditions) | 중심 현상을 유발하는 사건/상황 | 청년 실업률 증가 |
| **중심 현상** (phenomenon) | 연구의 핵심 문제 | 청년의 주거 불안 |
| **맥락적 조건** (context) | 현상 발현의 직접적 배경 | 수도권 집중 |
| **중재적 조건** (intervening conditions) | 전략에 영향을 미치는 거시적 조건 | 부동산 정책 |
| **작용/상호작용 전략** (action/interaction) | 현상에 대응하는 행동 | 공유주거, 투잡 |
| **결과** (consequences) | 전략의 산물 | 사회적 고립, 새 공동체 |

이 6요소는 범주 간의 **축(axis)을 형성하는 구조적 연결 장치**입니다. 범주들이 이 구조로 긴밀하게 연결될 때 이론에 설명력이 부여됩니다.

**본 도구**: `paradigm_model.py`의 `run_paradigm_model()` — 두 모드 모두에서 실행

---

### 10.3 과정 분석 (Process Analysis)

현상이 시간의 흐름 또는 조건의 변화에 따라 어떻게 변화하는지 분석합니다. 패러다임 모형이 **정적 구조**라면, 과정 분석은 **동적 흐름**을 포착합니다.

Corbin & Strauss(1990)는 과정의 두 가지 의미를 구분합니다:
1. **순차적 단계**: 현상을 단계(stages), 국면(phases)으로 분해
2. **우발적 행위**: 조건 변화에 대응하여 비순차적으로 변화하는 행동

| 용어 | 정의 | 본 도구에서의 구현 |
|---|---|---|
| **단계/국면** (phases) | 현상의 시간적 전개 단위 | `phases` |
| **전환점** (turning points) | 단계 간 이동 촉발 계기 | `turning_points` |
| **피드백 루프** | 결과가 조건으로 환류 | `feedback_loops` |
| **우발적 적응** | 비순차적 대응 | `contingent_adaptations` |

**본 도구**: `paradigm_model.py`의 `run_process_analysis()` — 두 모드 모두에서 실행

---

### 10.4 지속적 비교법 (Constant Comparative Method)

Glaser & Strauss(1967)가 근거이론의 핵심 분석 절차로 제시한 방법입니다. 데이터를 수집하면서 **동시에** 분석하고, 새로 수집된 데이터를 기존 데이터·개념·범주와 끊임없이 비교합니다.

비교의 수준:
1. **사건 대 사건**: 새 데이터를 이전 데이터와 비교
2. **사건 대 개념**: 새 데이터를 기존 코드/범주와 비교
3. **개념 대 개념**: 범주 간 관계를 비교·정교화

| 비교 작업 | 본 도구에서의 구현 |
|---|---|
| 새 문서 → 기존 차원과 비교 | `iterative_coding.py`의 ABSORB/NEW/MODIFY 판정 |
| 개념 간 비교 → 범주 병합/분리 | `iterative_coding.py`의 MERGE 판정 |
| 더 이상 새 개념 없음 → 포화 | `saturation_counter` 추적 |

> **중요**: 엄밀한 지속적 비교법은 `iterative` 모드에서만 구현됩니다. `full` 모드는 사후 분석 방식입니다.

---

### 10.5 이론적 포화 (Theoretical Saturation)

새로운 데이터를 분석해도 **더 이상 새로운 개념이나 범주가 나오지 않는 상태**입니다. 범주의 속성과 차원이 충분히 개발되어 추가 데이터가 이론에 새로운 것을 더하지 않는 상태를 의미합니다.

| 판단 기준 | 본 도구에서의 구현 |
|---|---|
| 연속 N건에서 NEW/MODIFY = 0 | `saturation_counter >= 3` (기본값) |
| LLM의 자체 포화 판단 | `saturation_signal` 응답 필드 |
| 포화 시 분석 조기 종료 | 반복 중단 후 패러다임·과정 분석으로 진행 |

**본 도구**: `iterative_coding.py`에서만 구현. `full` 모드에는 없음.

---

### 10.6 이론적 표집 (Theoretical Sampling)

분석 과정에서 떠오르는 질문에 따라 **다음에 수집할 데이터를 선택**하는 전략입니다.

본 도구는 데이터 수집 자체를 자동화하지 않으므로, 연구자가 중간 결과(`dimensions_evolution.jsonl`)를 검토하고 추가 데이터를 코퍼스에 추가한 후 재실행하는 방식으로 수행합니다.

---

### 10.7 이론적 민감성 (Theoretical Sensitivity)

연구자가 데이터의 미묘한 의미와 잠재적 관계를 인식하는 능력입니다. 선행연구, 전문적 경험, 분석 과정을 통해 발달시킵니다.

| 민감성의 원천 | 본 도구에서의 반영 |
|---|---|
| 선행연구 지식 | `categories` 사전 정의, 커스텀 프롬프트 |
| 전문적 경험 | 시스템 프롬프트에 연구 맥락 기술 |
| 분석 과정 | `iterative` 모드에서 차원 진화 추적 |
| 연구자의 판단 | 모든 결과의 수동 검토·수정 |

> **주의**: LLM은 통계적 패턴을 잘 포착하지만, 연구자의 맥락적 민감성을 대체할 수 없습니다.

---

### 10.8 개념적 밀도 (Conceptual Density)

이론의 범주들이 얼마나 **풍부한 속성과 차원으로 개발**되었으며, 범주 간 관계가 얼마나 **긴밀하게 연결**되었는지를 가리킵니다.

| 밀도의 측면 | 본 도구에서의 확인 |
|---|---|
| 범주당 하위 코드 수 | `sub_codes` 배열 크기 |
| 범주 간 관계의 풍부함 | `paradigm_model.json`의 `relationships` |
| 속성의 변이 포착 | 다양한 evidence가 다른 양태를 보여주는지 |

---

### 10.9 메모 작성 (Memoing)

분석 과정에서 떠오르는 아이디어, 통찰, 의문을 기록하는 것입니다.

| 메모 유형 | 본 도구에서의 대응물 |
|---|---|
| **코드 노트** | 각 코드의 `evidence` 필드 |
| **이론적 노트** | 각 단계의 `summary`, 패러다임의 `relationships` |
| **분석 과정 노트** | `dimensions_evolution.jsonl` (차원 변화 이력) |

> 본 도구가 생성하는 요약은 메모의 **초안** 역할입니다. 연구자는 이를 바탕으로 자신의 해석을 추가해야 합니다.

---

### 10.10 조건/결과 매트릭스 (Conditional/Consequential Matrix)

미시적 수준(개인 행위)부터 거시적 수준(국가 정책)까지의 조건과 결과를 동심원 형태로 배치하여 현상의 다층적 맥락을 조망하는 틀입니다.

**본 도구에서의 반영**: 패러다임 모형의 중재적 조건 = 거시적 층위, 맥락적 조건 = 중범위, 작용/상호작용 전략 = 미시적 층위.

---

### 10.11 용어-도구 대응표 (종합)

| 근거이론 용어 | 정의 (한 줄) | 구현 파일 | iterative | full |
|---|---|---|:---:|:---:|
| 개방 코딩 | 데이터에서 개념 추출 | `open_coding.py` / `iterative_coding.py` | O | O |
| 축 코딩 | 범주 간 관계 연결 | `axial_coding.py` / `iterative_coding.py` | O | O |
| 선택 코딩 | 핵심 범주 도출 | `selective_coding.py` / `iterative_coding.py` | O | O |
| 패러다임 모형 | 6요소 구조 분석 | `paradigm_model.py` | O | O |
| 과정 분석 | 시간적 흐름 분석 | `paradigm_model.py` | O | O |
| 지속적 비교 | 새 데이터 ↔ 기존 범주 비교 | `iterative_coding.py` | **O** | X |
| 이론적 포화 | 새 개념 미출현 판단 | `iterative_coding.py` | **O** | X |
| 이론적 표집 | 의도적 데이터 선택 | 중간 결과 검토 후 수동 | O | O |
| 이론적 민감성 | 데이터 미묘한 의미 인식 | 커스텀 프롬프트 + 수동 검토 | O | O |
| 개념적 밀도 | 범주 풍부함 | 하위 코드 수, 관계 기술 | O | O |
| 메모 작성 | 분석 과정 기록 | summary, evolution log | O | O |
| 조건/결과 매트릭스 | 미시-거시 다층 맥락 | 패러다임 6요소 층위 | O | O |

---

### 환각 방지 전략

- 모든 코드에 **원문 인용(evidence)** 부착 의무화
- 2단계 유사코드 통합 시 매핑 기록 보존 (`merge_mapping.json`)
- 각 단계의 LLM 원본 응답 저장 (`raw_response`, `raw_input`)
- **연구자의 최종 검토가 필수** — LLM은 보조 도구이지 분석의 주체가 아님

### 참고문헌

- Glaser, B. G., & Strauss, A. L. (1967). *The Discovery of Grounded Theory*. Aldine.
- Strauss, A., & Corbin, J. (1990). *Basics of Qualitative Research*. Sage.
- Strauss, A., & Corbin, J. (1998). *Basics of Qualitative Research* (2nd ed.). Sage.
- Corbin, J., & Strauss, A. (1990). Grounded theory research: Procedures, canons, and evaluative criteria. *Qualitative Sociology*, 13(1), 3-21.
- Charmaz, K. (2006). *Constructing Grounded Theory*. Sage.

---

## 11. 파일 구조

```
gt_framework/
├── README.md               ← 이 문서
├── run.py                  ← CLI 진입점
├── config.py               ← 설정 관리 + .env 자동 로딩
├── data_io.py              ← 데이터 입출력 (JSON/JSONL/CSV)
├── llm_client.py           ← Gemini (기본) + OpenAI 호환 API 클라이언트
├── iterative_coding.py     ← 모드 A: 반복적 비교 분석 (정통 근거이론)
├── open_coding.py          ← 모드 B-1단계: 개방 코딩
├── axial_coding.py         ← 모드 B-2단계: 축 코딩 (집계 + LLM 유사코드 통합)
├── selective_coding.py     ← 모드 B-3단계: 선택 코딩
└── paradigm_model.py       ← 4단계: 패러다임 모형 + 5단계: 과정 분석 (양 모드 공통)
```

## 라이선스

연구 목적 자유 사용. 논문 인용 시 본 프레임워크 출처 명시 권장.
