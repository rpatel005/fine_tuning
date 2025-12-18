from huggingface_hub import login
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer
import os
from utils import plot_training_loss

hf_api_key = os.getenv("hf_api_key")
login(hf_api_key)

model_id = "google/gemma-2-2b-it"
compute_dtype = getattr(torch, "float16")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=compute_dtype
)
tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right", add_eos_token=True, add_bos_token=True,use_fast=False)#.to("cuda")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model=model_id,
    device_map = "auto",
    quantization_config = bnb_config,
    torch_dtype = torch.bfloat16
).to("cuda")

max_seq_length = 1024
for length_setting in ["n_positions", "max_position_embeddings", "seq_length"]:
    max_seq_length = getattr(model.config, length_setting, None)
    if max_seq_length: break

#LORA params
lora_config = LoraConfig(
    lora_alpha= 16, # Alpha parameter for LoRA scalling
    r = 32, # LoRA attention dimension
    lora_dropout= 0.1,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=['q_proj', 'v_proj']
)

dataset = load_dataset("json", data_files={"train": './dataset/qna_dataset.json', 'eval':"./dataset/eval_dataset.json"})

def create_gemma_dataset(sample):
    question = sample["question"]
    answer = sample["answer"]
    user_prompt = (f"<start_of_turn>user\n{question}\n<end_of_turn>")
    assistant_prompt = (f'<start_of_turn>model\n{answer}\n<end_of_turn>')
    ft_data = (f"<bos>{user_prompt}{assistant_prompt}")
    sample['text'] = ft_data
    return sample

def tokenize_data(sample):
    inputs = tokenizer(sample["text"], max_length=1024, return_tensors = "pt", padding=True)
    return inputs

train_dataset = dataset["train"]
train_dataset = train_dataset.map(create_gemma_dataset)
train_dataset = train_dataset.map(tokenize_data, batched=True, remove_columns=['context', 'question', 'answer'])
eval_dataset = dataset["eval"]
eval_dataset = eval_dataset.map(create_gemma_dataset)
eval_dataset = eval_dataset.map(tokenize_data, batched=True, remove_columns=['context', 'question', 'answer'])

training_args = TrainingArguments(
    output_dir="./ft_gemma",
    eval_strategy="epoch",
    learning_rate=2e-5,
    num_train_epochs=2,
    weight_decay=0.01,
    optim="adamw_torch",
    remove_unused_columns=True,
    fp16=False,
    bf16=False,
    use_cpu=False,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,
    max_grad_norm=0.3,
    lr_scheduler_type="linear",
    group_by_length=True,
    logging_steps=2
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    peft_config=lora_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    max_seq_length=None,
)

trainer.train()
plot_training_loss(trainer, "model_id")
trainer.save_model()
print("FInetuning done!")

