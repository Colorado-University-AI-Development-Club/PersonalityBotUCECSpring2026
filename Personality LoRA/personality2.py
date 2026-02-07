# falcon_personality_finetune.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
import os

# ---------------- Settings ----------------
model_name = "tiiuae/falcon-7b"        # Base Falcon-7B
data_file = "persona_data.jsonl"       # Your JSONL personality dataset
output_dir = "falcon_lora_personality" # Save directory
max_length = 512
num_train_epochs = 3
batch_size = 1
gradient_accumulation_steps = 8
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Debug Prints ----------------
print("Step 1: Checking CUDA availability...")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))

# ---------------- Load Model ----------------
print("Step 2: Loading tokenizer and base model...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# Falcon tokenizer does not have a pad token by default
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.bfloat16,  # Use BF16 for A100
    trust_remote_code=True
)
print("Base model loaded successfully!")

# ---------------- Load Dataset ----------------
print(f"Step 3: Loading dataset from {data_file}...")
dataset = load_dataset("json", data_files=data_file, split="train")
print("Dataset loaded! Number of examples:", len(dataset))

# ---------------- Tokenization ----------------
def tokenize_fn(batch):
    # Combine prompt + completion
    texts = [p + c for p, c in zip(batch["prompt"], batch["completion"])]
    outputs = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )
    # For causal LM, labels = input_ids
    outputs["labels"] = outputs["input_ids"].copy()
    return outputs

print("Step 4: Tokenizing dataset...")
tokenized_dataset = dataset.map(tokenize_fn, batched=True, batch_size=4)
print("Tokenization complete!")

# ---------------- Apply LoRA ----------------
print("Step 5: Applying LoRA to the model...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    target_modules=["query_key_value"],  # Falcon uses this module
    lora_dropout=0.1,
    bias="none"
)
model = get_peft_model(model, lora_config)
print("LoRA applied!")

# ---------------- Fine-Tune ----------------
print("Step 6: Starting fine-tuning...")
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,
    learning_rate=3e-4,
    num_train_epochs=num_train_epochs,
    bf16=True,      # BF16 for A100
    fp16=False,     # Disable FP16
    logging_steps=1,
    save_steps=50,
    save_total_limit=2,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

trainer.train()
print("Fine-tuning finished!")

# ---------------- Save Model ----------------
print(f"Step 7: Saving fine-tuned model to {output_dir}...")
os.makedirs(output_dir, exist_ok=True)
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("Model saved successfully!")

# ---------------- Test Generation ----------------
print("Step 8: Testing your personality model with a sample prompt...")

prompt = "Q: Hello! How are you feeling today?\nA:"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_length=150,
        do_sample=True,
        top_k=10,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )

print("Sample output:\n", tokenizer.decode(output_ids[0], skip_special_tokens=True))
