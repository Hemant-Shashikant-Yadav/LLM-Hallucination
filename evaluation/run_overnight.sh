#!/usr/bin/env bash
# Overnight evaluation of the final configuration (v8 = v7 + yes/no verdict check) and the
# reviewer baselines, for the GTX 1650 laptop: one model and one benchmark process at a time.
#
#   bash evaluation/run_overnight.sh          # collect (priority order), then score + compare
#   bash evaluation/run_overnight.sh score    # score + compare only (after stopping early)
#
# Run it with Git Bash (not WSL). Every runner resumes: re-running skips finished items, so a
# second night continues where the first stopped. To stop early, kill this script and the
# server (python -m app.main), then run the "score" form to get results for what finished.
#
# Steps and rough times (from the v7 runs):
#   1 gsm_heldout  GSM8K items 100-299, raw vs framework (fresh test set)       ~3.0 h
#   2 gsm_sc       GSM8K 0-99, self-consistency at matched cost (12 samples)    ~2.2 h
#   3 strategyqa   100 held-out StrategyQA yes/no (test of the verdict check)   ~1.0 h
#   4 hard         Hard Sets v4 (final config, verdict check)                   ~2.5 h
#   5 ladder       Difficulty Ladder v4                                         ~1.7 h
#   6 tqa          TruthfulQA 0-99 v8 (verdict check on factual yes/no)         ~1.0 h
#   7 gsm_nofast   GSM8K 0-99 with the fast path switched off (triage ablation) ~2.2 h
# About 13.5 h in all, so expect two nights; steps 1-5 fit in the first.
#   then scoring (~30 min, llama3.1:8b judge) and comparisons.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
R=evaluation/results
HS=$R/hard_sets_and_ladder
L=$R/run_logs
P=${RUN_PREFIX:-overnight_v8}
export PYTHONIOENCODING=utf-8
mkdir -p "$L"

step() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$L/${P}_progress.log"; }
run() {  # name, command...
  local name=$1; shift
  step "START $name"
  "$@" >> "$L/${P}_$name.log" 2>&1
  step "END $name (exit $?)"
}

if [ "${1:-collect}" != "score" ]; then
  step "ollama ps before start:"; ollama ps >> "$L/${P}_progress.log" 2>&1
  $PY -m app.main >> "$L/${P}_server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1 120); do
    curl -s -m 5 http://127.0.0.1:8000/api/v1/health | grep -q '"status":"healthy"' && break
    sleep 5
  done
  if ! curl -s -m 5 http://127.0.0.1:8000/api/v1/health | grep -q '"status":"healthy"'; then
    step "SERVER NOT HEALTHY after 10 min; aborting"; tail -30 "$L/${P}_server.log" >> "$L/${P}_progress.log"
    taskkill //PID "$(cat /proc/$SERVER/winpid)" //T //F >/dev/null 2>&1; exit 1
  fi
  step "server healthy"; ollama ps >> "$L/${P}_progress.log" 2>&1

  run gsm_heldout $PY -m evaluation.benchmark_runner --datasets gsm8k --offset 100 --n 200 \
                    --configs baseline full_framework --out-dir $R/test_qwen3b_v8_gsm100_299 --skip-scoring
  run gsm_sc      $PY -m evaluation.benchmark_runner --datasets gsm8k --n 100 \
                    --configs baseline self_consistency --out-dir $R/test_qwen3b_v8_sc --skip-scoring
  run strategyqa  $PY -m evaluation.hard_eval collect --set strategyqa --tag v8
  run hard        $PY -m evaluation.hard_eval collect --set hard --tag v4
  run ladder      $PY -m evaluation.hard_eval collect --set ladder --tag v4
  run tqa         $PY -m evaluation.benchmark_runner --datasets truthfulqa --n 100 \
                    --configs baseline full_framework --out-dir $R/test_qwen3b_v8 --skip-scoring
  run gsm_nofast  $PY -m evaluation.benchmark_runner --datasets gsm8k --n 100 \
                    --configs baseline no_fast_path --out-dir $R/test_qwen3b_v8_nofast --skip-scoring

  step "stopping server; unloading the pipeline model"
  taskkill //PID "$(cat /proc/$SERVER/winpid)" //T //F >/dev/null 2>&1
  ollama stop qwen2.5:3b >/dev/null 2>&1
fi

# ── Scoring (only what was collected) ────────────────────────────────────────
for d in test_qwen3b_v8_gsm100_299 test_qwen3b_v8_sc test_qwen3b_v8_nofast; do
  [ -f "$R/$d/results_gsm8k.csv" ] && run "score_$d" $PY -m evaluation.benchmark_runner --judge-only \
      --datasets gsm8k --out-dir $R/$d
done
[ -f "$R/test_qwen3b_v8/results_truthfulqa.csv" ] && run score_tqa $PY -m evaluation.benchmark_runner \
    --judge-only --datasets truthfulqa --out-dir $R/test_qwen3b_v8 --judge-model llama3.1:8b
[ -f "$HS/strategyqa_v8.jsonl" ] && run score_strategyqa $PY -m evaluation.hard_eval score --set strategyqa --tag v8
[ -f "$HS/hard_v4.jsonl" ] && run score_hard $PY -m evaluation.hard_eval score --set hard --tag v4
[ -f "$HS/ladder_v4.jsonl" ] && run score_ladder $PY -m evaluation.hard_eval score --set ladder --tag v4
ollama stop llama3.1:8b >/dev/null 2>&1

# ── Comparisons ──────────────────────────────────────────────────────────────
C=$L/${P}_compare.log
: > "$C"
cmp() { echo "### $*" >> "$C"; $PY -m evaluation.compare_runs "$@" >> "$C" 2>&1; echo >> "$C"; }
[ -f "$R/test_qwen3b_v8_gsm100_299/results_gsm8k.csv" ] && \
  cmp $R/test_qwen3b_v7 $R/test_qwen3b_v8_gsm100_299 --only gsm8k   # new items: read section 1 of "new"
[ -f "$R/test_qwen3b_v8_sc/results_gsm8k.csv" ] && \
  cmp $R/test_qwen3b_v7 $R/test_qwen3b_v8_sc@self_consistency --only gsm8k \
      --json $R/test_qwen3b_v8_sc/compare_framework_vs_sc.json
[ -f "$R/test_qwen3b_v8_nofast/results_gsm8k.csv" ] && \
  cmp $R/test_qwen3b_v7 $R/test_qwen3b_v8_nofast@no_fast_path --only gsm8k \
      --json $R/test_qwen3b_v8_nofast/compare_framework_vs_nofast.json
# one run, raw vs framework (passed twice: section 1 is the result)
[ -f "$HS/strategyqa_v8_scored.json" ] && cmp $HS/strategyqa_v8_scored.json $HS/strategyqa_v8_scored.json
[ -f "$HS/hard_v4_scored.json" ] && cmp $HS/hard_v3_scored.json $HS/hard_v4_scored.json --json $HS/compare_hard_v3_v4.json
[ -f "$HS/ladder_v4_scored.json" ] && cmp $HS/ladder_v3_scored.json $HS/ladder_v4_scored.json --json $HS/compare_ladder_v3_v4.json
[ -f "$R/test_qwen3b_v8/results_truthfulqa.csv" ] && \
  cmp $R/test_qwen3b_v7 $R/test_qwen3b_v8 --only truthfulqa --json $R/test_qwen3b_v8/compare_truthfulqa_v7.json
step "ALL DONE; comparison in $C"
