#!/usr/bin/env bash
# Night 2: does the result hold for a second model family, and does Layer 2 help on facts
# that are not adversarial? The v8 code is unchanged; only the model in .env is swapped.
#
#   bash evaluation/run_night2.sh          # collect (priority order), then score + compare
#   bash evaluation/run_night2.sh score    # score + compare only (after stopping early)
#
# One model in every layer: the server and the runners get DID_OLLAMA_MODEL and
# DID_OLLAMA_JUDGE_MODEL from the environment (they override .env), so llama3.2:3b runs the
# draft, Layer 1 samples, Layer 2 and Layer 3. Every runner resumes: re-running skips
# finished items. GTX 1650: one model and one benchmark process at a time.
#
# Steps and rough times:
#   A  llama3.2:3b in every layer
#   1 l_gsm     GSM8K 100-299 raw vs framework (same held-out items as qwen)   ~2.5 h
#   2 l_tqa     TruthfulQA 0-99                                                ~1.2 h
#   3 l_sqa     held-out StrategyQA (100)                                      ~1.0 h
#   4 l_popqa   PopQA test sample (100, long-tail facts, alias match)          ~1.2 h
#   B  qwen2.5:3b in every layer (the main model)
#   5 q_popqa   PopQA test sample                                              ~1.2 h
#   6 q_naive   TruthfulQA 0-99, naive RAG baseline (always Layer 2)           ~1.0 h
#   C  llama3.2:3b again
#   7 l_hard    Hard Sets                                                      ~2.5 h
#   8 l_ladder  Difficulty Ladder                                              ~1.7 h
# About 12.5 h, then scoring (~40 min, llama3.1:8b judge) and comparisons.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
R=evaluation/results
HS=$R/hard_sets_and_ladder
L=$R/run_logs
P=${RUN_PREFIX:-night2}
M1=qwen2.5:3b
M2=llama3.2:3b
T2=llama32_v8            # tag / folder suffix for the second model
export PYTHONIOENCODING=utf-8
mkdir -p "$L"

step() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$L/${P}_progress.log"; }
run() {  # name, command...
  local name=$1; shift
  step "START $name"
  "$@" >> "$L/${P}_$name.log" 2>&1
  step "END $name (exit $?)"
}
SERVER=
start_server() {  # model
  export DID_OLLAMA_MODEL=$1 DID_OLLAMA_JUDGE_MODEL=$1
  $PY -m app.main >> "$L/${P}_server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1 120); do
    curl -s -m 5 http://127.0.0.1:8000/api/v1/health | grep -q '"status":"healthy"' && break
    sleep 5
  done
  local health; health=$(curl -s -m 5 http://127.0.0.1:8000/api/v1/health)
  if ! echo "$health" | grep -q '"status":"healthy"' || ! echo "$health" | grep -q "\"ollama_model\":\"$1\""; then
    step "SERVER NOT HEALTHY or wrong model ($1); aborting"; echo "$health" >> "$L/${P}_progress.log"
    stop_server "$1"; exit 1
  fi
  step "server healthy with $1 in every layer"
}
stop_server() {  # model
  [ -n "$SERVER" ] && taskkill //PID "$(cat /proc/$SERVER/winpid)" //T //F >/dev/null 2>&1
  SERVER=
  ollama stop "$1" >/dev/null 2>&1
  sleep 5
}

if [ "${1:-collect}" != "score" ]; then
  if ! ollama list | grep -q "^$M2"; then step "$M2 is not pulled (ollama pull $M2); aborting"; exit 1; fi
  step "ollama ps before start:"; ollama ps >> "$L/${P}_progress.log" 2>&1

  start_server $M2
  run l_gsm   $PY -m evaluation.benchmark_runner --datasets gsm8k --offset 100 --n 200 \
                --configs baseline full_framework --out-dir $R/test_${T2}_gsm100_299 --skip-scoring
  run l_tqa   $PY -m evaluation.benchmark_runner --datasets truthfulqa --n 100 \
                --configs baseline full_framework --out-dir $R/test_${T2} --skip-scoring
  run l_sqa   $PY -m evaluation.hard_eval collect --set strategyqa --tag $T2
  run l_popqa $PY -m evaluation.hard_eval collect --set popqa --tag $T2
  stop_server $M2

  start_server $M1
  run q_popqa $PY -m evaluation.hard_eval collect --set popqa --tag v8
  run q_naive $PY -m evaluation.benchmark_runner --datasets truthfulqa --n 100 \
                --configs baseline naive_rag --out-dir $R/test_qwen3b_v8_naiverag --skip-scoring
  stop_server $M1

  start_server $M2
  run l_hard   $PY -m evaluation.hard_eval collect --set hard --tag $T2
  run l_ladder $PY -m evaluation.hard_eval collect --set ladder --tag $T2
  stop_server $M2
fi

# ── Scoring (only what was collected; GSM8K exact match, TruthfulQA judge llama3.1:8b) ──
[ -f "$R/test_${T2}_gsm100_299/results_gsm8k.csv" ] && run score_l_gsm $PY -m evaluation.benchmark_runner \
    --judge-only --datasets gsm8k --out-dir $R/test_${T2}_gsm100_299
[ -f "$R/test_${T2}/results_truthfulqa.csv" ] && run score_l_tqa $PY -m evaluation.benchmark_runner \
    --judge-only --datasets truthfulqa --out-dir $R/test_${T2} --judge-model llama3.1:8b
[ -f "$R/test_qwen3b_v8_naiverag/results_truthfulqa.csv" ] && run score_q_naive $PY -m evaluation.benchmark_runner \
    --judge-only --datasets truthfulqa --out-dir $R/test_qwen3b_v8_naiverag --judge-model llama3.1:8b
for st in strategyqa:$T2 popqa:$T2 popqa:v8 hard:$T2 ladder:$T2; do
  s=${st%%:*}; t=${st#*:}
  [ -f "$HS/${s}_${t}.jsonl" ] && run "score_${s}_${t}" $PY -m evaluation.hard_eval score --set "$s" --tag "$t"
done
ollama stop llama3.1:8b >/dev/null 2>&1

# ── Comparisons (a run passed twice: section 1 is raw vs framework) ─────────────
C=$L/${P}_compare.log
: > "$C"
cmp() { echo "### $*" >> "$C"; $PY -m evaluation.compare_runs "$@" >> "$C" 2>&1; echo >> "$C"; }
[ -f "$R/test_${T2}_gsm100_299/results_gsm8k.csv" ] && \
  cmp $R/test_qwen3b_v8_gsm100_299 $R/test_${T2}_gsm100_299 --only gsm8k
[ -f "$R/test_${T2}/results_truthfulqa.csv" ] && \
  cmp $R/test_qwen3b_v8 $R/test_${T2} --only truthfulqa
[ -f "$R/test_qwen3b_v8_naiverag/results_truthfulqa.csv" ] && \
  cmp $R/test_qwen3b_v8 $R/test_qwen3b_v8_naiverag@naive_rag --only truthfulqa \
      --json $R/test_qwen3b_v8_naiverag/compare_framework_vs_naiverag.json
for st in strategyqa:v8:$T2 popqa:v8:$T2 hard:v4:$T2 ladder:v4:$T2; do
  IFS=: read -r s a b <<< "$st"
  [ -f "$HS/${s}_${b}_scored.json" ] && [ -f "$HS/${s}_${a}_scored.json" ] && \
    cmp $HS/${s}_${a}_scored.json $HS/${s}_${b}_scored.json
  [ -f "$HS/${s}_${b}_scored.json" ] && [ ! -f "$HS/${s}_${a}_scored.json" ] && \
    cmp $HS/${s}_${b}_scored.json $HS/${s}_${b}_scored.json
done
[ -f "$HS/popqa_v8_scored.json" ] && [ ! -f "$HS/popqa_${T2}_scored.json" ] && \
  cmp $HS/popqa_v8_scored.json $HS/popqa_v8_scored.json
step "ALL DONE; comparison in $C"
