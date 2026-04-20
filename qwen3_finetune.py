import torch
import locale
locale.getpreferredencoding = lambda: "UTF-8"

# Verify GPU
print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# Step 1: Load Qwen3-4B in 4-bit QLoRA
print("Loading Qwen3-4B in 4-bit QLoRA...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-unsloth-bnb-4bit",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
print("Model loaded successfully")

# Step 2: Apply LoRA adapters
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
print("LoRA adapters applied")

# Step 3: Load dataset using Qwen3 chat format
# Qwen3 uses <|im_start|> template -- NOT alpaca format
dataset = load_dataset("yahma/alpaca-cleaned", split="train[:500]")

def format_prompt(example):
    instruction = example["instruction"]
    input_text = example.get("input", "")
    output = example["output"]
    if input_text:
        user_msg = f"{instruction}\n\n{input_text}"
    else:
        user_msg = instruction
    # Non-thinking mode format (faster, general purpose)
    text = (
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"<think>\n\n</think>\n\n"
        f"{output}<|im_end|>"
    )
    return {"text": text}

dataset = dataset.map(format_prompt)
print(f"Dataset loaded: {len(dataset)} samples")

# Step 4: Train for 20 steps (test run)
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=20,
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="./qwen3_output",
        report_to="none",
        packing=True,
        max_seq_length=2048,
    ),
)

print("Starting Qwen3-4B training...")
trainer_stats = trainer.train()
print("Training complete!")
print(f"Training loss: {trainer_stats.training_loss:.4f}")
print(f"Runtime: {trainer_stats.metrics['train_runtime']:.2f}s")

# Step 5: Inference test -- non-thinking mode
FastLanguageModel.for_inference(model)
inputs = tokenizer(
    "<|im_start|>user\nExplain LoRA fine-tuning in one sentence.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    return_tensors="pt"
).to("cuda")
outputs = model.generate(
    **inputs,
    max_new_tokens=64,
    use_cache=True,
    temperature=0.7,
    top_p=0.8,
    top_k=20,
)
print("\nModel output (non-thinking mode):")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# Step 6: Save LoRA adapter
model.save_pretrained("./qwen3_output/lora_adapter")
tokenizer.save_pretrained("./qwen3_output/lora_adapter")
print("\nLoRA adapter saved to ./qwen3_output/lora_adapter")
