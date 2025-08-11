import json
import os
from typing import Dict, List, Set, Any
from collections import defaultdict

class JsonProcessor:
    def __init__(self):
        self.processed_count = 0
        self.duplicate_count = 0
        self.empty_count = 0
        self.cleaned_count = 0
        
    def load_json_file(self, file_path: str) -> List[Dict]:
        """加载JSON文件，支持多行JSON格式"""
        data = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if line:  # 跳过空行
                        try:
                            json_obj = json.loads(line)
                            data.append(json_obj)
                        except json.JSONDecodeError as e:
                            print(f"警告：第{line_num}行JSON解析错误: {e}")
                            continue
        except FileNotFoundError:
            print(f"错误：找不到文件 {file_path}")
            return []
        except Exception as e:
            print(f"错误：读取文件时发生异常: {e}")
            return []
        
        print(f"成功加载 {len(data)} 条记录")
        return data
    
    def clean_text(self, text: str) -> str:
        """清理文本内容，统一格式"""
        if not isinstance(text, str):
            return str(text) if text is not None else ""
        
        # 移除首尾空白字符
        text = text.strip()
        
        # 统一换行符
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # 移除多余的空格（保留单个空格）
        import re
        text = re.sub(r'\s+', ' ', text)
        
        # 移除首尾的引号（如果存在）
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        elif text.startswith("'") and text.endswith("'"):
            text = text[1:-1]
            
        return text.strip()
    
    def is_empty_record(self, record: Dict) -> bool:
        """检查记录是否为空（所有关键字段都为空）"""
        required_fields = ['instruction', 'input', 'output', 'source_chunk_id']
        
        for field in required_fields:
            value = record.get(field, "")
            if value and str(value).strip():
                return False
        return True
    
    def create_dedup_key(self, record: Dict) -> str:
        """创建用于去重的键值"""
        instruction = self.clean_text(record.get('instruction', ''))
        input_text = self.clean_text(record.get('input', ''))
        output_text = self.clean_text(record.get('output', ''))
        source_chunk_id = self.clean_text(record.get('source_chunk_id', ''))
        
        # 将所有字段组合成一个字符串作为去重键
        dedup_key = f"{instruction}|{input_text}|{output_text}|{source_chunk_id}"
        return dedup_key
    
    def clean_record(self, record: Dict) -> Dict:
        """清理单条记录"""
        cleaned_record = {}
        
        # 确保所有必需字段都存在
        required_fields = ['instruction', 'input', 'output', 'source_chunk_id']
        
        for field in required_fields:
            value = record.get(field, "")
            cleaned_record[field] = self.clean_text(value)
        
        # 保留其他字段（如果有的话）
        for key, value in record.items():
            if key not in required_fields:
                cleaned_record[key] = self.clean_text(value) if isinstance(value, str) else value
        
        return cleaned_record
    
    def process_data(self, data: List[Dict]) -> List[Dict]:
        """处理数据：去重、清洗、完整性检查"""
        print("开始处理数据...")
        
        # 用于存储去重后的数据
        seen_keys: Set[str] = set()
        processed_data: List[Dict] = []
        
        for i, record in enumerate(data):
            self.processed_count += 1
            
            # 显示处理进度
            if self.processed_count % 1000 == 0:
                print(f"已处理 {self.processed_count} 条记录...")
            
            # 1. 检查是否为空记录
            if self.is_empty_record(record):
                self.empty_count += 1
                continue
            
            # 2. 清理数据
            cleaned_record = self.clean_record(record)
            self.cleaned_count += 1
            
            # 3. 去重检查
            dedup_key = self.create_dedup_key(cleaned_record)
            
            if dedup_key in seen_keys:
                self.duplicate_count += 1
                continue
            
            seen_keys.add(dedup_key)
            processed_data.append(cleaned_record)
        
        return processed_data
    
    def save_json_file(self, data: List[Dict], output_path: str):
        """保存处理后的数据到JSON文件"""
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                for record in data:
                    json.dump(record, f, ensure_ascii=False, separators=(',', ':'))
                    f.write('\n')
            print(f"成功保存 {len(data)} 条记录到 {output_path}")
        except Exception as e:
            print(f"保存文件时发生错误: {e}")
    
    def print_statistics(self):
        """打印处理统计信息"""
        print("\n" + "="*50)
        print("处理统计信息:")
        print(f"总处理记录数: {self.processed_count}")
        print(f"删除空记录数: {self.empty_count}")
        print(f"删除重复记录数: {self.duplicate_count}")
        print(f"清洗记录数: {self.cleaned_count}")
        print(f"最终保留记录数: {self.cleaned_count - self.duplicate_count}")
        print("="*50)

def main():
    """主函数"""
    processor = JsonProcessor()
    
    # 配置文件路径
    input_file = "input.json"  # 请修改为您的输入文件路径
    output_file = "output_cleaned.json"  # 输出文件路径
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：输入文件 {input_file} 不存在")
        print("请将此脚本中的 input_file 变量修改为您的实际文件路径")
        return
    
    # 处理流程
    print("JSON文档处理工具启动...")
    
    # 1. 加载数据
    data = processor.load_json_file(input_file)
    if not data:
        print("没有数据需要处理")
        return
    
    # 2. 处理数据
    processed_data = processor.process_data(data)
    
    # 3. 保存结果
    processor.save_json_file(processed_data, output_file)
    
    # 4. 显示统计信息
    processor.print_statistics()

if __name__ == "__main__":
    main()