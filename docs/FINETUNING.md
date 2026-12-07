# Fine-Tuning Savory Scout on the 42,963-Venue Catalog

## Why Retrieval Holds Facts and SFT Only Teaches Grounding & Style

The `42,963`-venue OpenStreetMap + Overture Maps catalog replaces the legacy `1,000`-row synthetic dataset. **Do not fine-tune the local LLM to memorize 42,963 restaurant rows:**

1. **OSM data changes continuously:** Keeping restaurant names, streets, and coordinates inside `MLRanker` (plus `etl/pipeline.py`) updates in seconds with zero GPU re-training.
2. **Legacy `train.jsonl` causes rating hallucinations on OSM rows:** The old v1 training split taught the model `"rated 3.0/5 with 502 reviews"`, whereas real OSM/Overture rows have `rating: None`.
3. **Targeted SFT (`~2,400–2,700` examples, 2–3 epochs):** Fine-tune only so the small local model masters:
   - The exact runtime output contract (`Recommended Restaurant: [Name]\n[Explanation]`)
   - English, Egyptian Arabic, and Franco-Arab phrasing (`كشري` / `koshari` / `wust el balad`)
   - **Strict candidate grounding** — omitting ratings/reviews whenever `Candidates` omit them

---

## 1. Generate Fresh Grounded SFT Data

```bash
uv run python scripts/build_sft_dataset.py --train-size 2400 --val-size 300 --seed 42
```

This creates gitignored ChatML JSONL files:
- `data/sft/sft_train.jsonl` (`2,400` examples: `~65%` nationwide English, `~20%` Arabic/Franco-Arab, `~15%` partial-match honesty caveats)
- `data/sft/sft_val.jsonl` (`300` validation examples)

Every target cites only a verbatim candidate from the prompt's `Candidate Restaurants to Choose From:` list and emits **zero fabricated ratings**.

---

## 2. QLoRA Recipe (Unsloth + `Qwen2.5-1.5B-Instruct`)

Run in Google Colab / Kaggle T4 or a local CUDA GPU environment (`pip install unsloth trl datasets`):

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # or Qwen/Qwen2-1.5B-Instruct

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=1024,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

dataset = load_dataset(
    "json",
    data_files={"train": "data/sft/sft_train.jsonl", "validation": "data/sft/sft_val.jsonl"},
)


def format_chat(batch):
    return {
        "text": [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
    }


dataset = dataset.map(format_chat, batched=True)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    dataset_text_field="text",
    max_seq_length=1024,
    args=SFTConfig(
        output_dir="outputs/savory-scout-lora",
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        bf16=True,
    ),
)
trainer.train()

# Export merged Transformers safetensors for Savory Scout (`LOCAL_MODEL_PATH`)
model.save_pretrained_merged("models/savory-scout-qwen2.5", tokenizer, save_method="merged_16bit")
```

---

## 3. Serve the Checkpoint Locally

Point `.env` directly to the merged Hugging Face directory exported above (`src/llm.py` loads `AutoModelForCausalLM` safetensors):

```bash
uv sync --extra local-llm --group dev
# In .env:
# LOCAL_MODEL_PATH=./models/savory-scout-qwen2.5
uv run uvicorn api:app --port 8000
```
