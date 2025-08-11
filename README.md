# 专业领域大模型微调流水线 (RAG + SFT)

本项目提供了一套完整的端到端（End-to-End）流程，用于将存储在PDF文档中的专业知识，通过检索增强生成（RAG）和监督微调（SFT）技术，注入到大语言模型（如Qwen2）中，使其成为该领域的专家问答模型。

## 项目流程

1.  **PDF文本块处理 (`chunk.py`, `process_book.py`)**: 从PDF文档中提取文本，并使用基于语义的智能切分技术，生成结构化的文本块JSON文件。
2.  **QA数据集生成 (`create_qa_pairs.py`)**: 利用Llama3等基础模型，根据切分好的文本块自动生成高质量的“问题-答案”对，作为微调的训练数据。
3.  **数据清洗 (`json_processor.py`)**: 对生成的QA数据进行去重和清洗，提升数据质量。
4.  **模型监督微调 (`finetune_model.py`)**: 使用QLoRA技术，在消费级硬件上对Qwen2-7B等大模型进行高效的监督微调。
5.  **模型合并 (`merged_model.py`)**: 将训练好的LoRA权重与基础模型合并，生成可直接部署的全量模型。

## 如何使用

### 1. 环境准备
```bash
pip install -r requirements.txt
# 你需要先通过 pip freeze > requirements.txt 命令生成该文件
```

### 2. 下载基础模型
请从Hugging Face等渠道下载所需的基础模型（如 Qwen2.5-7B-Instruct）并放置在指定目录。

### 3. 执行流水线
```bash
# 步骤一：处理PDF
python process_book.py

# 步骤二：生成QA数据
python create_qa_pairs.py

# ... (以此类推)
```

## 技术栈
- **核心框架**: Python, PyTorch, Hugging Face Transformers, PEFT, TRL, LlamaIndex
- **大语言模型**: Qwen2.5-7B, Llama3
- **AI技术**: RAG, SFT, QLoRA, 语义文本切分