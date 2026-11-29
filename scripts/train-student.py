# QLoRA fine-tune of a small student judge from fine-tune/train.jsonl.
# Tuned for an 8 GB GPU (RTX 3060 Ti): 1.7B at seq 8192 fits; 4B needs
# --seq-len 6144. Unsloth currently wants Python 3.11/3.12 in a venv.
#
#   pip install unsloth
#   python train-student.py --data fine-tune/train.jsonl --out student-out
#
# Output: LoRA adapters + merged GGUF (q8_0), then on the ollama box:
#   ollama create student -f Modelfile  (paths printed at the end)

import argparse
import json
import os
import subprocess
import sys

DEFAULT_MODEL = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
RESTART_AFTER_EVAL = 99


def load_examples(path: str) -> list[list[dict]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line)["messages"])
    return rows


def train(args: argparse.Namespace) -> int:
    # unsloth first: it patches torch and transformers on import
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class RestartAfterEval(TrainerCallback):
        # On an 8 GB card an eval fills VRAM and every later step runs ~10x slower;
        # a fresh process resumes from the checkpoint the Trainer saves right after the eval.
        # The last step is left alone: the Trainer evaluates and saves there by itself.
        def on_evaluate(self, args, state, control, **kwargs):
            if state.global_step < state.max_steps:
                control.should_training_stop = True

    rows = load_examples(args.data)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.seq_len, load_in_4bit=True)
    tpl = tokenizer.apply_chat_template

    def fmt(r):
        return {"text": tpl(r["messages"], tokenize=False)}

    ds = Dataset.from_list([{"messages": r} for r in rows]).map(fmt)
    if args.val and os.path.exists(args.val):
        val = Dataset.from_list([{"messages": r} for r in load_examples(args.val)]).map(fmt)
    else:
        val = None

    # skip-long must run against the templated length, not the raw text
    def fit(ex):
        return len(tokenizer(ex["text"])["input_ids"]) <= args.seq_len

    before = len(ds)
    ds = ds.filter(fit)
    skipped = before - len(ds)
    if val is not None:
        before_v = len(val)
        val = val.filter(fit)
        print(f"skipped over-length examples: train {skipped}, val {before_v - len(val)}")

    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407)

    trainer = SFTTrainer(
        model=model, train_dataset=ds, eval_dataset=val,
        processing_class=tokenizer, callbacks=[RestartAfterEval()],
        args=SFTConfig(
            per_device_train_batch_size=1, gradient_accumulation_steps=16,
            num_train_epochs=args.epochs, learning_rate=args.lr,
            lr_scheduler_type="cosine", warmup_steps=30, logging_steps=10,
            eval_strategy="steps" if val else "no", eval_steps=100 if val else None,
            per_device_eval_batch_size=1,  # the default of 8 needs 8x a train step's logits
            save_strategy="steps", save_steps=100, save_total_limit=2, bf16=True, seed=3407,
            optim="paged_adamw_8bit", output_dir=args.out, report_to="none",
            max_length=args.seq_len, dataset_text_field="text"))
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n")
    # resume needs the checkpoint SUBDIR: passing the out root makes Trainer
    # look for trainer_state.json there and crash with FileNotFoundError
    ckpt = None
    if os.path.isdir(args.out):
        ckpts = [d for d in os.listdir(args.out) if d.startswith("checkpoint-")]
        if ckpts:
            ckpt = os.path.join(args.out, max(ckpts, key=lambda d: int(d.split("-")[1])))
    trainer.train(resume_from_checkpoint=ckpt)
    # progress, not the stop flag: the Trainer sets that itself on the last step
    if trainer.state.global_step < trainer.state.max_steps:
        if not os.path.isdir(os.path.join(args.out, f"checkpoint-{trainer.state.global_step}")):
            raise RuntimeError(
                f"training stopped at step {trainer.state.global_step} without a checkpoint: "
                "save_steps must match eval_steps")
        print(f"VRAM after eval: {torch.cuda.memory_allocated() >> 30} GB live, "
              f"{torch.cuda.memory_reserved() >> 30} GB reserved")
        return RESTART_AFTER_EVAL

    model.save_pretrained(os.path.join(args.out, "adapter"))
    tokenizer.save_pretrained(os.path.join(args.out, "adapter"))
    if args.gguf:
        try:
            model.save_pretrained_gguf(args.out, tokenizer, quantization_method=args.gguf)
            gguf = os.path.join(args.out, f"{args.model.split('/')[-1]}.{args.gguf}.gguf")
            print("next: ollama create student -f Modelfile with")
            print(f"  FROM {gguf}\n  PARAMETER num_ctx 16384")
        except Exception as e:  # Windows llama.cpp builds are flaky; convert manually
            print(f"GGUF export failed ({e}); convert the merged model with "
                  "llama.cpp convert_hf_to_gguf.py instead")
    if val and not any(e.get("step") == trainer.state.global_step and "eval_loss" in e
                       for e in trainer.state.log_history):
        trainer.evaluate()  # newer transformers already evaluated on the last step
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="unsloth 4-bit base (Qwen3-1.7B default, Qwen3-4B for --seq-len 6144)")
    ap.add_argument("--data", default="fine-tune/train.jsonl")
    ap.add_argument("--val", default="fine-tune/val.jsonl")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="student-out")
    ap.add_argument("--gguf", default="q8_0", help="GGUF quant, empty string to skip")
    # --no-restart is the spelling a supervisor started from an older file still passes
    ap.add_argument("--worker", "--no-restart", dest="worker", action="store_true",
                    help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not args.worker:
        # supervisor: imports nothing heavy, so it holds no GPU memory between launches
        while (rc := subprocess.call(
                [sys.executable, __file__, "--worker", *sys.argv[1:]])) == RESTART_AFTER_EVAL:
            pass
        return rc
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
