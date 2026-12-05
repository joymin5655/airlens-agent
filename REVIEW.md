# Review rules

이 저장소의 변경을 볼 때 쓰는 규칙입니다. 기준 브랜치에서 읽으므로 PR이 자기 규칙을 바꿀 수 없습니다. 모든 규칙에는 근거가 있습니다.

## 규칙

- **R-01** · src/airlens_agent/cli.py · 이벤트 기본 후보는 이벤트 focus_bbox 안의 최고 심각도 후보를 먼저 고르고, bbox 밖 후보로 대체할 때만 경고를 stderr에 낸다 · uv run pytest tests/test_cli.py -q · 근거: 515503f5 (cli.py _pick_candidate에 bbox 조건과 대체 경고 추가)
- **R-02** · src/airlens_agent/evaluate.py · 모델 비교의 사례당 평균 비용은 cost_usd에 tool_cost_usd를 더한 값이다 · uv run pytest tests/test_evaluate.py -q · 근거: 2eea5391 (evaluate.py _stats의 mean_cost_usd에 tool_cost_usd 합산)
- **R-03** · web/app.js · 모델 비교표가 내보내는 모든 모델 ID와 제공자 키(meta, baseten, openai)는 MODEL 맵에 표시 이름이 있다 · grep -n "MODEL = " -A 14 web/app.js 로 새 키가 빠졌는지 대조 · 근거: a07b7854 (app.js MODEL 맵에 제공자 키 3개 추가)
- **R-04** · web/index.html · 푸터의 데이터 출처·라이선스 문구는 src/airlens_agent/sources/ 가 실제로 쓰는 원천과 일치한다 · 푸터 문구를 sources/ 모듈 목록과 대조 · 근거: 2eea5391 (index.html 푸터 출처 문구 바로잡음)
- **R-05** · deploy/modal_app.py, deploy/upload_data.sh · 사이트가 읽는 데이터 폴더를 늘리면 modal_app.py의 pull_for_web 폴더 목록과 upload_data.sh의 업로드를 함께 고친다 · 두 파일의 폴더 이름(live, events, ask, eval)을 나란히 대조 · 근거: a04eaee0 (두 파일에 ask/·eval/ 동시 추가)
- **R-06** · src/airlens_agent/quota.py · 다른 기록 파일(peer ledger)을 읽지 못하면 한도를 푸는 쪽이 아니라 BudgetExceeded로 닫는다 · uv run pytest tests/test_quota.py -q · 근거: aceadc04 (quota.py peer_spent 도입, 읽기 실패 시 BudgetExceeded)
- **R-07** · src/airlens_agent/llm.py, src/airlens_agent/sources/sam.py · 유료 모델·도구 호출은 호출마다 quota.charge로 비용을 기록한다 · uv run pytest tests/test_llm.py tests/test_sam.py -q · 근거: a242b364 (llm.py·sam.py 도입과 charge 기록)

## 검사

- `uv sync --locked` (.github/workflows/ci.yml)
- `uv run ruff check` (.github/workflows/ci.yml)
- `uv run pytest -q` (.github/workflows/ci.yml, pyproject.toml에서 live 표시 시험은 제외)

## 보고하지 않음

- ruff(E, F, I, UP, B, 줄 길이 100)가 잡는 스타일·import 순서 지적 (pyproject.toml)
- data/, .env*, .venv/ 아래 파일 (.gitignore가 무시하는 경로)
- uv.lock 의 자동 생성 내용
- docs/site-investigation.jpg 같은 이미지 바이너리 내용

@review-history.md
