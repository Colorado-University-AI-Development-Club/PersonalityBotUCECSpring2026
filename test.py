import transformers
import accelerate
import peft

print("transformers:", transformers.__version__)
print("accelerate:", accelerate.__version__)
print("peft:", peft.__version__)
from transformers import Trainer, TrainingArguments
print("Trainer imported successfully")
