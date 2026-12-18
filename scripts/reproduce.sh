#!/usr/bin/env bash
# Every command used for the paper, in the order we ran them.
# Run from the repository root. Steps 2-7 need a GPU (we used an NVIDIA A100 for training and an
# NVIDIA L4 for the LLM baselines). Each fold writes its own file and a rerun skips finished folds,
# so any step can be interrupted and restarted.
set -euo pipefail
cd src

DATA=../data/prepared
RES=../work/results_e5          # splits, support sets, similarity baselines, embedding cache
RUNS=../work/model_runs         # trained-model predictions
E5=intfloat/multilingual-e5-large
DSETS="ar_asag arascore asasg dataset4"

scheme () {
  case $1 in
    ar_asag)  echo "--scheme kfold --n-folds 6" ;;   # stratified by question type
    arascore) echo "--scheme loqo" ;;                # 5 questions: leave one question out
    *)        echo "--scheme kfold --n-folds 5" ;;
  esac
}
# all questions of the other three datasets, added to training only
extra () {
  local tgt=$1 res=$2 out=""
  for d in $DSETS; do if [ "$d" != "$tgt" ]; then out="$out $d,$DATA/$d.csv,$res/$d"; fi; done
  echo $out
}
FINAL="--backbone $E5 --max-train-per-q 100 --no-prior"

# 1. Support selection (diversity, random, stratified oracle), splits, similarity baselines ----------
for ds in $DSETS; do
  python run_experiments.py --data $DATA/$ds.csv $(scheme $ds) --k 7 \
      --strategies random diversity stratified --seeds 0 1 2 3 4 --draws 5 \
      --embedder hf:$E5 --n-boot 2000 --out $RES/$ds
done

# 2. Final model (three seeds on AR-ASAG, seed 0 elsewhere) ------------------------------------------
for ds in $DSETS; do
  seeds=0; if [ $ds = ar_asag ]; then seeds="0 1 2"; fi
  python train_model.py --data $DATA/$ds.csv --results $RES/$ds --strategy diversity --seeds $seeds \
      $FINAL --extra-train $(extra $ds $RES) --name final --out $RUNS/$ds
done

# 3. Random supports (seed 0) -------------------------------------------------------------------------
for ds in $DSETS; do
  python train_model.py --data $DATA/$ds.csv --results $RES/$ds --strategy random --seeds 0 \
      $FINAL --extra-train $(extra $ds $RES) --name final --out $RUNS/$ds
done

# 4. Query-only model, K = 0 (seed 0; same query sets as K = 7) ----------------------------------------
for ds in ar_asag asasg; do
  python train_model.py --data $DATA/$ds.csv --results $RES/$ds --strategy diversity --seeds 0 --k 0 \
      --backbone $E5 --max-train-per-q 100 --extra-train $(extra $ds $RES) --name k0_ms --out $RUNS/$ds
done

# 5. Ablation on AR-ASAG (seed 0): each run removes ONE component of the final model -------------------
A="--data $DATA/ar_asag.csv --results $RES/ar_asag --strategy diversity --seeds 0 --out $RUNS/ar_asag"
X="--max-train-per-q 100 --no-prior --extra-train $(extra ar_asag $RES)"
python train_model.py $A --backbone $E5 --max-train-per-q 100 --no-prior --name abl2_single   # no multi-dataset training
python train_model.py $A --backbone $E5 $X --no-xattn       --name abl2_noxattn
python train_model.py $A --backbone $E5 $X --no-fuse-query  --name abl2_oldEq10
python train_model.py $A --backbone $E5 $X --no-ema         --name abl2_noema
python train_model.py $A --backbone xlm-roberta-large $X    --name abl2_xlmr
python train_model.py $A --backbone aubmindlab/bert-large-arabertv02 $X --name abl2_arabert
python train_model.py $A --backbone UBC-NLP/MARBERTv2 $X --n-trainable 4 --name abl2_marbert   # base model, 12 layers

# 6. Number of teacher-graded answers, K = 1, 3, 5, 10 (AR-ASAG, seed 0) --------------------------------
for K in 1 3 5 10; do
  for ds in $DSETS; do   # supports for every dataset (the other three are used for training)
    python run_experiments.py --data $DATA/$ds.csv $(scheme $ds) --k $K --strategies diversity --seeds 0 \
        --baselines knn --embedder hf:$E5 --n-boot 200 --out ${RES}_k$K/$ds
  done
  python train_model.py --data $DATA/ar_asag.csv --results ${RES}_k$K/ar_asag --strategy diversity --seeds 0 \
      --k $K $FINAL --extra-train $(extra ar_asag ${RES}_k$K) --name final_k$K --out $RUNS/ar_asag
done

# 7. Leave-one-dataset-out transfer (seed 0): train on three datasets, test on every question of the fourth
for tgt in $DSETS; do
  src=(); for d in $DSETS; do if [ $d != $tgt ]; then src+=($d); fi; done
  ex="${src[1]},$DATA/${src[1]}.csv,$RES/${src[1]} ${src[2]},$DATA/${src[2]}.csv,$RES/${src[2]}"
  for K in 7 0; do
    nm=lodo; if [ $K = 0 ]; then nm=lodo_k0; fi
    python train_model.py --data $DATA/${src[0]}.csv --results $RES/${src[0]} --extra-train $ex \
        --target-data $DATA/$tgt.csv --target-results $RES/$tgt --strategy diversity --seeds 0 --k $K \
        $FINAL --name $nm --out $RUNS/lodo_$tgt
  done
done

# 8. LLM baselines: zero-shot, few-shot (the same seven supports), retrieval (3 most similar supports) ---
#    Start an OpenAI-compatible server first, in its own session so that it survives interrupts:
#    setsid nohup python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-14B-Instruct-AWQ \
#        --quantization awq --max-model-len 2048 --gpu-memory-utilization 0.92 > vllm.log 2>&1 &
python llm_run.py embed --data-dir $DATA --res $RES
python llm_run.py grade --data-dir $DATA --res $RES --model Qwen/Qwen2.5-14B-Instruct-AWQ --workers 24
