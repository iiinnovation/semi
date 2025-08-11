import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import logging

# --- 1. 配置路径 ---
# 您的Qwen基础模型路径
base_model_path = ""
# 您训练好的LoRA适配器路径
adapter_path = ""
# 您希望保存合并后新模型的路径
merged_model_path = ""

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 2. 加载基础模型和分词器 ---
logging.info(f"Loading base model from {base_model_path}...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",  # 在CPU上合并以节省显存
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

# --- 3. 加载并融合LoRA适配器 ---
logging.info(f"Loading adapter from {adapter_path}...")
model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload()
logging.info("Adapter merged successfully.")

# --- 4. 保存合并后的完整模型和分词器 ---
logging.info(f"Saving merged model to {merged_model_path}...")
model.save_pretrained(merged_model_path)
tokenizer.save_pretrained(merged_model_path)
logging.info(f"Merged model and tokenizer saved to {merged_model_path}. You can now upload this directory.")