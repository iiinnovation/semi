import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
import logging

# --- 1. 配置 ---

model_name = ""
dataset_path = ""
output_dir = ""

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 2. 加载模型和分词器 ---
logging.info(f"Loading base model from local path: {model_name}")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=False,
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)
model.config.use_cache = False
model.config.pretraining_tp = 1
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# --- 3. 加载并格式化数据集 ---
logging.info(f"Loading and formatting dataset from: {dataset_path}")
dataset = load_dataset("json", data_files=dataset_path, split="train")

def format_chat_template(example):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

formatted_dataset = dataset.map(format_chat_template)

# --- 4. 配置LoRA ---
logging.info("Configuring LoRA...")
peft_config = LoraConfig(
    lora_alpha=16,
    lora_dropout=0.1,
    r=64,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

# --- 5. 使用 SFTConfig 配置所有训练参数 ---
logging.info("Setting up training arguments with SFTConfig...")
training_args = SFTConfig(
    output_dir=output_dir,
    # --- 训练超参数 ---
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    optim="paged_adamw_32bit",
    learning_rate=2e-4,
    lr_scheduler_type="constant",
    warmup_ratio=0.03,
    weight_decay=0.001,
    max_grad_norm=0.3,
    # --- SFTTrainer 专属参数 ---
    max_seq_length=1024,
    packing=True,
    # --- 记录和保存 ---
    logging_steps=10,
    save_steps=50,
    save_total_limit=3,
    # --- 混合精度 ---
    fp16=False,
    bf16=True,
    # --- 其他 ---
    group_by_length=True,
    max_steps=-1,
)

# --- 6. 初始化 SFTTrainer ---
logging.info("Initializing SFTTrainer...")
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=formatted_dataset,
    peft_config=peft_config,
    # 【核心修改】移除 tokenizer 参数，因为新版 trl 会自动从 model 中获取
)

logging.info("Starting training...")
trainer.train()

logging.info("Training complete. Saving model adapter...")
trainer.save_model(output_dir)

logging.info(f"Finetuned model adapter saved to {output_dir}")