import os
import json
import logging
import fitz  # PyMuPDF
import concurrent.futures
import io
import spacy
from typing import List
from logging import StreamHandler

# --- 导入 LlamaIndex 和其他核心库 ---
from llama_index.core import Document, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from langdetect import detect, LangDetectException

# --- 全局配置 ---
BASE_DIR = "/root/autodl-tmp/PDF_process"
PDF_SOURCE_DIR = os.path.join(BASE_DIR, "BOOK")
OUTPUT_JSON_FILE = os.path.join(BASE_DIR, "BOOK_chunk_rigorous.json") # 建议使用新文件名以作区分

EMBED_MODEL_NAME = "BAAI/bge-large-zh-v1.5"
OLLAMA_MODEL_NAME = "llama3:8b"
SPACY_MODEL_NAME = "zh_core_web_sm" # SpaCy中文模型

# --- 主进程日志配置 ---
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(LOG_DIR, "processing_rigorous.log")
file_handler = logging.FileHandler(LOG_FILE_PATH, mode='a', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - P%(process)d - %(message)s'))
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - P%(process)d - %(message)s'))
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.handlers = [file_handler, stream_handler]
logging.getLogger("httpx").setLevel(logging.WARNING)

#子进程全局变量
spacy_nlp = None

# 1. 子进程初始化函数 
def initialize_worker(embed_model_name, ollama_model_name, spacy_model_name):
    """
    此函数将在每个子进程启动时被调用一次。
    负责加载所有重量级模型，并将它们设置到全局变量中。
    """
    global spacy_nlp
    
    process_id = os.getpid()
    print(f"--- 工作进程 {process_id} 开始初始化... ---")
    try:
        # 1. 配置 LlamaIndex 的 Settings
        # Settings 对象是线程/进程安全的，每个进程持有一份独立的实例
        Settings.embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
        Settings.llm = Ollama(model=ollama_model_name, request_timeout=180.0)
        
        # 2. 加载 SpaCy 模型
        spacy_nlp = spacy.load(spacy_model_name)

        # 3. 简单的预热/健康检查
        Settings.llm.complete("你好") # 测试Ollama连接
        print(f"--- 工作进程 {process_id} 初始化成功。---")
    except Exception as e:
        # 打印到标准错误流，方便调试
        import traceback
        print(f"!!! 工作进程 {process_id} 初始化失败: {e}\n{traceback.format_exc()} !!!")
        raise

def spacy_sentence_splitter(text: str) -> List[str]:
    """
    使用在子进程中初始化好的 SpaCy 模型进行分句。
    这是一个标准的 LlamaIndex 自定义分句器。
    """
    if not spacy_nlp:
        # 如果初始化失败，则提供一个安全的回退
        return text.split("\n")
        
    doc = spacy_nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]

# 2. 单个PDF处理函数
def process_single_pdf(pdf_file_info):
    """
    处理单个PDF文件的核心函数。
    此函数假定所有模型都已在工作进程中被`initialize_worker`初始化。
    """
    pdf_path, filename = pdf_file_info
    process_logger = logging.getLogger(f"pdf_processor_{filename}")

    try:
        doc = fitz.open(pdf_path)
        documents = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if text and text.strip():
                documents.append(
                    Document(
                        text=text,
                        metadata={
                            "page_label": page.get_label(),
                            "page_num": page_num + 1,
                            "source_document": filename
                        }
                    )
                )
        doc.close()

        if not documents:
            return (filename, "skipped", "文件未提取到任何文本")

        # --- 语言检测 ---
        all_text = " ".join([d.text for d in documents])
        lang = 'en'
        try:
            if all_text.strip():
                lang = detect(all_text)
        except LangDetectException:
            process_logger.warning(f"无法可靠检测 {filename} 的语言，默认为 'en'")
        
        for d in documents:
            d.metadata['language'] = lang

        # --- 根据语言选择性地创建 Splitter ---
        if lang.startswith('zh'):
            # 对于中文，使用我们基于SpaCy的自定义分句器
            splitter = SemanticSplitterNodeParser(
                embed_model=Settings.embed_model,
                sentence_splitter=spacy_sentence_splitter
            )
        else:
            # 对于其他语言，使用LlamaIndex的默认分句器
            splitter = SemanticSplitterNodeParser(embed_model=Settings.embed_model)

        nodes = splitter.get_nodes_from_documents(documents)

        # --- 提取结果 ---
        file_chunks = []
        for i, node in enumerate(nodes):
            file_chunks.append({
                "chunk_id": f"{filename}_{i}",
                "content": node.get_content(),
                "metadata": node.metadata
            })
        
        return (filename, "success", file_chunks)

    except Exception as e:
        # 在子进程中记录详细错误，并返回给主进程
        process_logger.error(f"处理文件 {filename} 时发生意外错误", exc_info=True)
        return (filename, "failed", str(e))

# 3. 主执行函数 
def main():
    logging.info(f"开始批量处理目录: {PDF_SOURCE_DIR}")
    if not os.path.isdir(PDF_SOURCE_DIR):
        logging.error(f"源目录不存在: {PDF_SOURCE_DIR}")
        return

    pdf_files = [f for f in os.listdir(PDF_SOURCE_DIR) if f.lower().endswith('.pdf')]
    if not pdf_files:
        logging.warning(f"在 {PDF_SOURCE_DIR} 中未找到任何PDF文件")
        return

    total_files = len(pdf_files)
    logging.info(f"发现 {total_files} 个PDF文件待处理。")

    all_chunks = []
    failed_files = {}
    
    tasks = [(os.path.join(PDF_SOURCE_DIR, filename), filename) for filename in pdf_files]

    # --- 核心修改：使用 initializer 和 initargs ---
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=4,  # 根据您的CPU核心数和内存进行调整
        initializer=initialize_worker,
        initargs=(EMBED_MODEL_NAME, OLLAMA_MODEL_NAME, SPACY_MODEL_NAME) # 传递模型名称作为参数
    ) as executor:
        
        futures = {executor.submit(process_single_pdf, task): task[1] for task in tasks}

        processed_count = 0
        for future in concurrent.futures.as_completed(futures):
            processed_count += 1
            filename = futures[future]
            try:
                fname, status, result = future.result()
                if status == "success":
                    all_chunks.extend(result)
                    logging.info(f"({processed_count}/{total_files}) ✔ 成功处理: {fname} (生成了 {len(result)} 个块)")
                else:
                    failed_files[fname] = result
                    logging.warning(f"({processed_count}/{total_files}) ✘ 处理失败/跳过: {fname}。原因: {result}")
            except Exception as e:
                # 捕获子进程中可能发生的严重错误（如初始化失败）
                failed_files[filename] = str(e)
                logging.error(f"({processed_count}/{total_files}) ✘ 处理 {filename} 时发生严重错误: {e}", exc_info=True)

    # --- 结果汇总与写入 ---
    if all_chunks:
        logging.info(f"所有文件处理完毕，总共生成 {len(all_chunks)} 个文本块。")
        logging.info(f"正在写入到文件: {OUTPUT_JSON_FILE}...")
        with open(OUTPUT_JSON_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        logging.info("写入完成。")

    logging.info("--- 批量处理总结 ---")
    logging.info(f"总文件数: {total_files}")
    logging.info(f"成功处理: {total_files - len(failed_files)}")
    logging.info(f"处理失败: {len(failed_files)}")
    if failed_files:
        logging.warning("失败文件列表及原因:")
        for fname, reason in failed_files.items():
            logging.warning(f"  - {fname}: {reason}")

if __name__ == "__main__":
    multiprocessing.freeze_support() 
    # 安装spacy模型 
    try:
        spacy.load(SPACY_MODEL_NAME)
    except OSError:
        print(f"未找到SpaCy模型 '{SPACY_MODEL_NAME}'。正在尝试下载...")
        os.system(f"python -m spacy download {SPACY_MODEL_NAME}")
    
    import multiprocessing # 导入以使用 freeze_support
    main()