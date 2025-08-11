import ollama
import json
import logging
import time
import os

# --- 1. 全局配置 ---


BASE_DIR = "" # 假设您的项目文件都在这个目录下

# 【修改】将单个输入文件改为一个文件列表
INPUT_FILES = [
    os.path.join(BASE_DIR, "book_cleaned.json") 
    # 如果还有更多文件，继续在这里添加
]

OUTPUT_FILE = os.path.join(BASE_DIR, "book_training_dataset.jsonl")
OLLAMA_MODEL = "llama3:8b"

# 日志配置
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 2. Prompt 模板定义 (保持不变) ---
PROMPT_TEMPLATE_EN = """
You are now an AI researcher specializing in the field of semiconductors. Your mission is to create a set of high-quality, informative Question-Answer (Q&A) pairs based on the provided [Source Text Fragment]. These Q&A pairs will be used to fine-tune a new AI model.

Please adhere strictly to the following rules:
1.  **Strictly Based on Source**: All answers MUST be derived directly from the content of the [Source Text Fragment]. Do not use any external knowledge or make assumptions.
2.  **Simulate Real Questions**: The questions should mimic what a person studying or researching in this field might genuinely ask.
3.  **Strict Output Format**: You MUST and ONLY output a single JSON object containing a list named "qa_pairs". Each element in the list must be a separate JSON object with two keys: "question" and "answer". Do not add any explanations, preambles, or closing remarks outside the JSON object.

Example:
{{
  "qa_pairs": [
    {{
      "question": "What is a FinFET?",
      "answer": "A FinFET is a 3D transistor structure where the channel is fabricated as a vertical fin, and the gate wraps around this fin on three sides to achieve better gate control and reduce leakage current."
    }}
  ]
}}

---
Now, please generate your Q&A pairs based on the following [Source Text Fragment].

[Source Text Fragment]:
{chunk_content}
"""

PROMPT_TEMPLATE_ZH = """
你现在是一个专攻半导体领域知识的AI研究员。你的任务是根据下面提供的【原始文本片段】，创建一组高质量、信息丰富的问答对(Q&A pairs)，这些问答对将用于微调一个新的AI模型。

请严格遵循以下规则：
1.  **完全基于原文**：所有问题的答案都必须直接来源于【原始文本片段】，不允许使用任何外部知识或进行自由发挥。
2.  **模拟真实提问**: 问题应该模仿一个正在学习或研究该领域的人可能会提出的真实问题。
3.  **严格的输出格式**: 你必须且只能输出一个JSON对象，该对象包含一个名为"qa_pairs"的列表。列表中的每个元素都是一个独立的JSON对象，包含"question"和"answer"两个键。不要在JSON对象之外添加任何解释、前言或结尾。

例如：
{{
  "qa_pairs": [
    {{
      "question": "什么是FinFET？",
      "answer": "FinFET是一种三维结构的晶体管，其沟道被制作成垂直的鳍状，栅极从三面包围沟道，以实现更好的栅极控制能力并减少漏电流。"
    }}
  ]
}}

---
现在，请根据以下【原始文本片段】生成你的问答对。

【原始文本片段】:
{chunk_content}
"""

def main():
    client = ollama.Client()
    
    # 【修改】将文件打开操作放在循环外层，确保所有结果都追加到同一个文件
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f_out:
        # 【修改】遍历输入文件列表
        for input_file_path in INPUT_FILES:
            logging.info(f"===== Now processing input file: {input_file_path} =====")
            
            try:
                with open(input_file_path, 'r', encoding='utf-8') as f_in:
                    chunks_data = json.load(f_in)
            except FileNotFoundError:
                logging.error(f"FATAL: Input file not found at {input_file_path}. Skipping this file.")
                continue # 跳过不存在的文件，继续处理下一个
            except json.JSONDecodeError:
                logging.error(f"FATAL: Could not decode JSON from {input_file_path}. The file might be corrupted or empty. Skipping this file.")
                continue

            total_chunks = len(chunks_data)
            logging.info(f"Loaded {total_chunks} chunks to process.")

            for i, chunk_item in enumerate(chunks_data):
                chunk_content = chunk_item.get('content', '')
                chunk_id = chunk_item.get('chunk_id', f'{os.path.basename(input_file_path)}_{i}')
                chunk_lang = chunk_item.get('language', 'en')
                
                logging.info(f"--- Processing chunk {i+1}/{total_chunks} ({chunk_id}) | Language: {chunk_lang} ---")
                
                if not chunk_content.strip():
                    logging.warning("Chunk content is empty, skipping.")
                    continue

                if chunk_lang == 'zh':
                    prompt_to_use = PROMPT_TEMPLATE_ZH.format(chunk_content=chunk_content)
                else:
                    prompt_to_use = PROMPT_TEMPLATE_EN.format(chunk_content=chunk_content)
                
                try:
                    response = client.chat(
                        model=OLLAMA_MODEL,
                        messages=[{'role': 'user', 'content': prompt_to_use}],
                        format='json'
                    )
                    
                    response_content = response['message']['content']
                    qa_data = json.loads(response_content)
                    qa_pairs = qa_data.get("qa_pairs", [])
                    
                    if not qa_pairs:
                        logging.warning("Model did not return any QA pairs for this chunk.")
                        continue

                    for pair in qa_pairs:
                        instruction_record = {
                            "instruction": pair.get("question", ""),
                            "input": "",
                            "output": pair.get("answer", ""),
                            "source_chunk_id": chunk_id
                        }
                        f_out.write(json.dumps(instruction_record, ensure_ascii=False) + '\n')
                    
                    logging.info(f"Successfully generated and wrote {len(qa_pairs)} QA pairs.")
                    
                except Exception as e:
                    logging.error(f"An unexpected error occurred for chunk {chunk_id}: {e}", exc_info=True)
                
                time.sleep(1)

    logging.info(f"All processing complete. All training data appended to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()