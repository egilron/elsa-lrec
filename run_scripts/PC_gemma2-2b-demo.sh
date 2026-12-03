#!/bin/bash



# Set environment variables
# Original setup on our machine, kept for reference:
# wandb_key=$(</tokens/wandb)
# hf_token=$(</tokens/hf)
# export WANDB_API_KEY="$wandb_key"
# export HF_TOKEN="$hf_token"
# export HF_HOME="/hf/myhfhome"

# Tokens. google/gemma-2-2b is gated: you need a Hugging Face token from an account that has accepted the gemma licence.
# Either set HF_TOKEN (and WANDB_API_KEY, only needed with --report_to wandb) in your environment,
# log in once with `hf auth login` (older versions: `huggingface-cli login`), or keep the tokens in files named hf and wandb in a folder given by TOKEN_DIR.
if [ -n "${TOKEN_DIR:-}" ]; then
    if [ -f "$TOKEN_DIR/hf" ]; then export HF_TOKEN=$(<"$TOKEN_DIR/hf"); fi
    if [ -f "$TOKEN_DIR/wandb" ]; then export WANDB_API_KEY=$(<"$TOKEN_DIR/wandb"); fi
fi
# Models are downloaded to HF_HOME (default ~/.cache/huggingface). Set it in your environment to use another folder.
export TRANSFORMERS_VERBOSITY="error"
# export HIP_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES # Original line. Without SLURM it set an empty value, which can hide AMD GPUs
# AMD GPUs under SLURM: let HIP use the GPUs that SLURM assigned
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES; fi
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

# Model and dataset configuration
MODEL="google/gemma-2-2b"
DATASET="datasets/elsa_4splits/elsa_4splits_04_ent2ent.dataset"
OUTPUT_DIR="DEMO_1127_11"
SCRIPT="src/pairwise.py"

echo "Running experiment:"
echo "  Model: $MODEL"
echo "  Seed: 202"
echo "  Output directory: $OUTPUT_DIR"
echo "  Dataset: $DATASET"

# Run the training
time python $SCRIPT \
    --model_name_or_path "$MODEL" \
    --dataset_name "local/$DATASET" \
    --dataset_test_split "dev" \
    --output_dir "finetuned/$OUTPUT_DIR" \
    --run_name "$OUTPUT_DIR" \
    --per_device_train_batch_size 2 \
    --num_train_epochs 2 \
    --gradient_checkpointing True \
    --trust_remote_code True \
    --learning_rate 1.0e-4 \
    --logging_steps 100 \
    --save_strategy epoch \
    --eval_strategy epoch \
    --max_length 4096 \
    --load_in_4bit True \
    --use_peft \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_task_type SEQ_CLS \
    --report_to none \
    --attn_implementation sdpa \
    --seed 202

echo "Branch: $(git branch --show-current), Commit: $(git rev-parse --short HEAD)"
cp "$0" "finetuned/$OUTPUT_DIR"
