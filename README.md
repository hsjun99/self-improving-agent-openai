# Self-Evolving Summarization Agent

**자가 진화 요약 에이전트**는 OpenAI Evals와 메타 프롬프팅을 활용하여 스스로 성능을 개선하는 AI 에이전트 시스템입니다. OpenAI의 "Self-Evolving Agents" 쿡북을 기반으로 하여, FastAPI 서비스로 구현되었습니다.

## 주요 기능

- **자동 요약**: 규제/과학 문서를 분석하고 요약합니다.
- **자가 진화 루프**:
  - 생성된 요약을 평가(Chemical coverage, Length, Similarity, LLM Judge)합니다.
  - 평가 기준을 충족하지 못하면 메타 프롬프트 에이전트가 시스템 프롬프트를 자동으로 수정합니다.
  - 최적의 프롬프트 버전을 추적하고 관리합니다.
- **다양한 최적화 방식**:
  - **Standard**: 기본 메타 프롬프팅 루프
  - **Model Comparison**: 여러 모델(예: gpt-5 vs gpt-5-mini)을 비교하여 최적의 모델 선택
  - **GEPA**: Genetic-Pareto 최적화 알고리즘 적용 (선택 사항)

## 시작하기

### 1. 사전 요구사항

- Python 3.12 이상 (3.14 미만)
- Poetry (의존성 관리 도구)
- OpenAI API 키

### 2. 설치

```bash
# 프로젝트 클론 및 디렉토리 이동
git clone https://github.com/yourusername/self-improving-agent.git
cd self-improving-agent

# 의존성 설치
poetry install
```

### 3. 환경 설정

`.env` 파일을 생성하고 API 키를 설정하세요:

```bash
cp .env.example .env
```

`.env` 파일 내용:

```bash
OPENAI_API_KEY=sk-your-api-key-here
# 선택사항: 모델 및 기타 설정
OPENAI_MODEL=gpt-5
```

### 4. 실행

개발 서버 실행:

```bash
poetry run uvicorn app.api:app --reload
```

API 문서 확인: http://localhost:8000/docs

## 프로젝트 구조

- `app/`: 핵심 소스 코드
  - `api.py`: FastAPI 애플리케이션 진입점
  - `core/`: 에이전트, 설정, OpenAI 클라이언트 등 핵심 로직
  - `services/`: 최적화 루프, 평가 서비스, GEPA 어댑터 등 비즈니스 로직
  - `web/`: API 라우터 및 의존성 주입
- `data/`: 평가용 데이터셋 (`dataset.csv`)

## 사용 방법

API를 통해 요약 요청, 평가 생성, 최적화 루프 실행 등을 수행할 수 있습니다. 자세한 내용은 `RUNNING_GUIDE_KR.md`를 참조하세요.
