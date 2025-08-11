import os
import json
import logging
import fitz  # PyMuPDF
import concurrent.futures
import io
from logging import StreamHandler

# --- 导入和全局配置 ---
from llama_index.core import Document, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

BASE_DIR = ""
PDF_SOURCE_DIR = os.path.join(BASE_DIR, "DATA")
OUTPUT_JSON_FILE = os.path.join(BASE_DIR, "structured_chunks_final.json")

EMBED_MODEL_NAME = "BAAI/bge-large-zh-v1.5"
OLLAMA_MODEL_NAME = "llama3:8b"

# --- 日志配置 ---
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(LOG_DIR, "processing.log")
file_handler = logging.FileHandler(LOG_FILE_PATH, mode='a', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.handlers = [file_handler, stream_handler]
logging.getLogger("httpx").setLevel(logging.WARNING) 


# 封装一个可以捕获特定任务日志的类
class CaptureLogHandler(StreamHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []

    def emit(self, record):
        self.records.append(self.format(record))


def initialize_models():
    """模型初始化函数，将在每个工作进程中被调用一次"""
    # 这个函数中的日志只会在工作进程的标准输出中，不会写入主进程的日志文件
    print(f"工作进程 {os.getpid()} 正在初始化模型...")
    try:
        Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
        Settings.llm = Ollama(model=OLLAMA_MODEL_NAME, request_timeout=180.0)
        Settings.llm.complete("你好") # 测试连接
        print(f"工作进程 {os.getpid()} 模型初始化成功。")
    except Exception as e:
        print(f"工作进程 {os.getpid()} 模型初始化失败: {e}")


def process_single_pdf(pdf_file_info):
    """处理单个PDF文件的核心函数。"""
    pdf_path, filename = pdf_file_info

    # 在子进程内部创建 splitter
    splitter = SemanticSplitterNodeParser(embed_model=Settings.embed_model, llm=Settings.llm)
    
    log_capture_handler = CaptureLogHandler(io.StringIO())
    process_logger = logging.getLogger(f"pdf_processor_{filename}")
    process_logger.handlers = [log_capture_handler]
    process_logger.setLevel(logging.INFO)

    try:
        doc = fitz.open(pdf_path)
        text_parts = [page.get_text("text") for page in doc]
        full_text = "\n\n".join(text_parts)
        doc.close()

        if not full_text.strip():
            return (filename, "skipped", "文件未提取到任何文本", [])

        nodes = splitter.get_nodes_from_documents([Document(text=full_text, doc_id=filename)])
        file_chunks = [{"chunk_id": f"{filename}_{i}", "content": node.get_content(), "source_document": filename} for i, node in enumerate(nodes)]
        
        return (filename, "success", file_chunks, log_capture_handler.records)

    except Exception as e:
        return (filename, "failed", str(e), log_capture_handler.records)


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
    failed_files = []
    files_with_format_issues = []

    tasks = [(os.path.join(PDF_SOURCE_DIR, filename), filename) for filename in pdf_files]

    # 使用 initializer 参数在每个工作进程启动时调用 initialize_models
    with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=initialize_models) as executor:
        futures = {executor.submit(process_single_pdf, task): task[1] for task in tasks}
        
        processed_count = 0
        for future in concurrent.futures.as_completed(futures):
            processed_count += 1
            filename = futures[future]
            try:
                fname, status, result, captured_logs = future.result()

                for log_entry in captured_logs:
                    if "' is an invalid float value" in log_entry:
                        if fname not in files_with_format_issues:
                            files_with_format_issues.append(fname)

                if status == "success":
                    all_chunks.extend(result)
                    logging.info(f"({processed_count}/{total_files}) 成功处理文件: {fname}。生成了 {len(result)} 个文本块。")
                else:
                    failed_files.append(fname)
                    logging.warning(f"({processed_count}/{total_files}) 处理文件失败或跳过: {fname}。原因: {result}")

            except Exception as e:
                failed_files.append(filename)
                logging.error(f"({processed_count}/{total_files}) 处理文件 {filename} 时发生严重错误: {e}", exc_info=True)

    if all_chunks:
        logging.info(f"准备将 {len(all_chunks)} 个文本块写入到 {OUTPUT_JSON_FILE}...")
        with open(OUTPUT_JSON_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=4)
        logging.info("写入完成。")

    logging.info("--- 批量处理总结 ---")
    logging.info(f"总文件数: {total_files}")
    logging.info(f"成功处理: {total_files - len(failed_files)}")
    logging.info(f"处理失败或跳过: {len(failed_files)}")
    logging.info(f"发现格式问题 (但可能已部分处理): {len(files_with_format_issues)}")
    
    if failed_files:
        logging.warning(f"失败文件列表: {failed_files}")
    if files_with_format_issues:
        logging.warning(f"存在格式问题的文件列表: {files_with_format_issues}")

if __name__ == "__main__":
    main()