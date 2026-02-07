# falcon_personality_finetune.py
# Script to fine-tune Falcon-7B using LoRA for a custom personality dataset
# The script loads a base model, applies LoRA adapters, fine-tunes on your data,
# and allows a test generation at the end.

import torch  # PyTorch, used for tensors, models, and GPU computation
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
# AutoTokenizer: automatically load the correct tokenizer for the model
# AutoModelForCausalLM: causal language model (for text generation)
# Trainer & TrainingArguments: utility classes for training/fine-tuning
from datasets import load_dataset  # Hugging Face datasets library to load JSONL dataset
from peft import LoraConfig, get_peft_model, TaskType  # PEFT for parameter-efficient fine-tuning
import os  # To create directories and handle file paths

# ---------------- Settings ----------------
model_name = "tiiuae/falcon-7b"        # Name of the base Falcon model
data_file = "persona_data.jsonl"       # JSONL dataset file containing prompt-completion pairs
output_dir = "falcon_lora_personality" # Directory to save fine-tuned model and tokenizer
max_length = 512                        # Maximum token length for each example
num_train_epochs = 3                    # Number of epochs to train
batch_size = 1                          # Batch size per device (adjust to GPU VRAM)
gradient_accumulation_steps = 8         # Accumulate gradients to simulate larger batch size
device = "cuda" if torch.cuda.is_available() else "cpu"  # Use GPU if available

# ---------------- Debug Prints ----------------
print("Step 1: Checking CUDA availability...")  # Inform user that GPU detection is happening
print("CUDA available:", torch.cuda.is_available())   # Print whether GPU is available
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))  # Print GPU model name

# ---------------- Load Model ----------------
print("Step 2: Loading tokenizer and base model...")  # Inform user model loading begins
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# Load tokenizer from Hugging Face model hub
# trust_remote_code=True is needed if Falcon repo contains custom code for tokenizer

# Falcon tokenizer has no pad token by default, but training requires one
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # Use EOS token as padding token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",            # Automatically place model layers on available GPUs
    torch_dtype=torch.bfloat16,   # Use BF16 for faster training on A100 GPUs
    trust_remote_code=True         # Load Falcon custom code safely
)
print("Base model loaded successfully!")  # Confirm model loaded

# ---------------- Load Dataset ----------------
print(f"Step 3: Loading dataset from {data_file}...")
dataset = load_dataset("json", data_files=data_file, split="train")
# Loads the JSONL file as a Hugging Face dataset
# split="train" ensures we treat all data as training data

print("Dataset loaded! Number of examples:", len(dataset))  # Print dataset size

# ---------------- Tokenization ----------------
def tokenize_fn(batch):
    """
    Tokenizes a batch of examples.
    Combines prompt + completion and converts text to input IDs.
    Sets labels for causal LM training.
    """
    texts = [p + c for p, c in zip(batch["prompt"], batch["completion"])]
    # Concatenate prompt and completion for each example

    outputs = tokenizer(
        texts,
        truncation=True,        # Cut off text longer than max_length
        max_length=max_length,  # Max tokens per example
        padding="max_length"    # Pad shorter sequences to max_length
    )

    outputs["labels"] = outputs["input_ids"].copy()  
    # For causal LM, labels are the same as input_ids
    # Model will try to predict next token for each position

    return outputs

print("Step 4: Tokenizing dataset...")
tokenized_dataset = dataset.map(tokenize_fn, batched=True, batch_size=4)
# Apply tokenization to the entire dataset in batches
print("Tokenization complete!")  # Confirm tokenization finished

# ---------------- Apply LoRA ----------------
print("Step 5: Applying LoRA to the model...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,      # Task type: causal LM
    r=8,                               # Rank of LoRA decomposition (low-rank)
    lora_alpha=32,                      # Scaling factor for LoRA updates
    target_modules=["query_key_value"], # Apply LoRA only to Falcon's attention module
    lora_dropout=0.1,                   # Dropout applied to LoRA weights
    bias="none"                         # Do not modify bias terms
)
model = get_peft_model(model, lora_config)
# Wrap original model with LoRA adapters for parameter-efficient training
print("LoRA applied!")  # Confirm LoRA setup

# ---------------- Fine-Tune ----------------
print("Step 6: Starting fine-tuning...")
training_args = TrainingArguments(
    output_dir=output_dir,                   # Where checkpoints and logs are saved
    per_device_train_batch_size=batch_size,  # Batch size per device
    gradient_accumulation_steps=gradient_accumulation_steps,  # Simulate larger batch
    learning_rate=3e-4,                      # AdamW learning rate
    num_train_epochs=num_train_epochs,       # Number of passes over the dataset
    bf16=True,                               # Use BF16 precision for A100 GPU
    fp16=False,                              # Disable FP16
    logging_steps=1,                         # Log training loss every step
    save_steps=50,                            # Save model checkpoint every 50 steps
    save_total_limit=2,                       # Keep only last 2 checkpoints
    report_to="none",                         # Disable reporting to WandB or other tools
)

trainer = Trainer(
    model=model,                    # Model to train (with LoRA)
    args=training_args,             # Training arguments
    train_dataset=tokenized_dataset, # Dataset to train on
)

trainer.train()  # Start the training loop
print("Fine-tuning finished!")  # Confirm training completed

# ---------------- Save Model ----------------
print(f"Step 7: Saving fine-tuned model to {output_dir}...")
os.makedirs(output_dir, exist_ok=True)  # Create output directory if it doesn’t exist
model.save_pretrained(output_dir)       # Save LoRA-adapted model
tokenizer.save_pretrained(output_dir)   # Save tokenizer (with pad token)
print("Model saved successfully!")       # Confirm save finished

# ---------------- Test Generation ----------------
print("Step 8: Testing your personality model with a sample prompt...")

prompt = "Q: Hello! How are you feeling today?\nA:"  # Example prompt
inputs = tokenizer(prompt, return_tensors="pt").to(device)  # Convert to PyTorch tensors on GPU

with torch.no_grad():  # Disable gradient computation for inference
    output_ids = model.generate(
        **inputs,                  # Input tensor
        max_length=150,            # Max tokens to generate
        do_sample=True,            # Sample randomly instead of greedy decoding
        top_k=10,                  # Consider top 10 candidates at each step
        temperature=0.7,           # Sampling temperature for creativity
        pad_token_id=tokenizer.eos_token_id  # Ensure padding uses EOS token
    )

# Decode generated token IDs back to text
print("Sample output:\n", tokenizer.decode(output_ids[0], skip_special_tokens=True))
