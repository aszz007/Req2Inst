"""
数据加载器 - 修复版
负责加载和处理三类数据集(文本、图像、FlowChart)
支持合理的数据集划分

修复内容：
1. 优化编码检测顺序（UTF-8系列优先）
2. 强化列名规范化（大小写不敏感、去除BOM）
3. 完全静默异常处理（避免乱码输出）
4. 智能列名映射机制
5. Windows换行符兼容
6. 智能截断：防止长序列prompt截断output导致labels全-100引发NaN loss

作者：Data Loader System
日期：2025-01-29（修复版）
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
import csv
import json
import pandas as pd
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from torch.utils.data import Dataset, DataLoader
import torch

# 禁用所有警告，避免乱码输出
warnings.filterwarnings('ignore')
pd.options.mode.chained_assignment = None

from config.settings import get_path_config, get_training_config
from src.utils.logger import get_logger
from src.utils.file_utils import load_json

# 导入Prompt模板
from models.prompt_templates.text_template import TextInstructionTemplate
from models.prompt_templates.image_template import ImageInstructionTemplate
from models.prompt_templates.flowchart_template import FlowChartInstructionTemplate
from models.prompt_templates.general_template import GeneralInstructionTemplate

logger = get_logger('training.data_loader')


def normalize_column_name(col_name: str) -> str:
    """
    强力规范化列名

    处理：
    - 去除BOM标记（UTF-8/UTF-16）
    - 去除所有空白字符
    - 转换为小写
    - 去除不可见字符

    Args:
        col_name: 原始列名

    Returns:
        规范化后的列名
    """
    # 去除BOM标记
    col_name = col_name.replace('\ufeff', '').replace('\ufffe', '')
    # 去除空白字符
    col_name = col_name.strip()
    # 转换为小写（大小写不敏感）
    col_name = col_name.lower()
    # 去除其他不可见字符
    col_name = ''.join(c for c in col_name if c.isprintable() or c.isspace())
    col_name = col_name.strip()

    return col_name


def detect_csv_encoding(filepath: Path) -> str:
    """
    智能检测CSV文件编码 - 优化版

    优先级调整：
    1. UTF-8系列（因为生成脚本使用utf-8-sig）
    2. GBK系列（Windows中文）
    3. UTF-16系列（Excel导出）
    4. Latin-1（兜底）

    Args:
        filepath: CSV文件路径

    Returns:
        str: 检测到的编码名称
    """
    # 调整编码优先级
    encodings = [
        'utf-8-sig',       # 带BOM的UTF-8（你的生成脚本用的）
        'utf-8',           # 标准UTF-8
        'cp1252',  # <--- 【新增】关键！修复 CM1/WARC 等西欧字符集乱码
        'gbk',             # Windows简体中文
        'gb2312',          # 简体中文
        'gb18030',         # 扩展GBK
        'utf-16',          # UTF-16（自动检测LE/BE）
        'utf-16-le',       # UTF-16 Little Endian
        'utf-16-be',       # UTF-16 Big Endian
        'latin-1'          # 兜底编码
    ]

    for encoding in encodings:
        try:
            # 尝试读取前100行
            pd.read_csv(filepath, encoding=encoding, nrows=100)
            return encoding
        except:
            # 静默跳过，不打印任何信息（避免乱码）
            continue

    # 如果所有编码都失败，返回兜底编码
    return 'latin-1'


class InstructionDataset(Dataset):
    """指令生成数据集基类"""

    def __init__(self, data: List[Dict], tokenizer, max_length: int = 2048):
        """
        初始化数据集

        Args:
            data: 数据列表,每项包含input和output
            tokenizer: 分词器
            max_length: 最大序列长度
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 使用带prompt的完整输入
        # input_with_prompt包含完整的Qwen对话格式prompt
        input_text = item.get('input_with_prompt', item['input'])
        output_text = item['output']

        # 最少有效output token数阈值
        # 当valid_labels低于此值时触发智能截断，防止全-100标签导致NaN loss
        MIN_VALID_LABELS = 10

        # 组合输入输出
        # 注意:input_text已经包含了完整的prompt格式,直接拼接output即可
        full_text = f"{input_text}{output_text}"

        # Tokenize完整序列，不padding - padding由InstructionDataCollator在batch级别完成
        encodings = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors='pt'
        )

        # 单独tokenize prompt以获取其token长度，用于label masking
        prompt_encodings = self.tokenizer(
            input_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors='pt'
        )

        input_ids = encodings['input_ids'].squeeze()
        attention_mask = encodings['attention_mask'].squeeze()

        # Labels = input_ids，但将prompt部分设为-100，仅对output（指令生成部分）计算loss
        labels = input_ids.clone()
        prompt_len = min(prompt_encodings['input_ids'].shape[1], labels.shape[0])
        labels[:prompt_len] = -100

        valid_labels = (labels != -100).sum().item()

        # 当prompt占满整个序列导致output被完全截断时（valid_labels < MIN_VALID_LABELS），
        # 应用智能截断：截短prompt，保留足够的output token，防止全-100标签导致NaN loss。
        # 这种情况主要发生在FlowChart/General专家的长JSON输入 + 短max_seq_length场景下。
        if valid_labels < MIN_VALID_LABELS:
            output_ids = self.tokenizer(
                output_text,
                truncation=True,
                max_length=self.max_length - MIN_VALID_LABELS,
                padding=False,
                add_special_tokens=False,
                return_tensors='pt'
            )['input_ids'].squeeze()
            output_len = min(output_ids.shape[0], self.max_length - MIN_VALID_LABELS)
            output_ids = output_ids[:output_len]

            max_prompt_len = self.max_length - output_len
            prompt_ids = self.tokenizer(
                input_text,
                truncation=True,
                max_length=max_prompt_len,
                padding=False,
                return_tensors='pt'
            )['input_ids'].squeeze()

            input_ids = torch.cat([prompt_ids, output_ids])
            attention_mask = torch.ones(len(input_ids), dtype=torch.long)
            labels = input_ids.clone()
            labels[:len(prompt_ids)] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


class InstructionDataCollator:
    """
    自定义数据收集器，将batch中的序列动态padding到该batch最长长度。

    相较于DataCollatorForLanguageModeling的优势：
    1. 保留已设置的-100 label masking（不覆盖prompt部分的掩码）
    2. 每个batch仅padding到当前batch最长序列，减少无效计算
    3. padding tokens的label设为-100，不参与loss计算
    """

    def __init__(self, tokenizer, pad_to_multiple_of: int = None):
        """
        Args:
            tokenizer: 分词器（用于获取pad_token_id）
            pad_to_multiple_of: 若指定，则将序列长度padding到该值的倍数（可提升GPU计算效率）
        """
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        max_length = max(len(f['input_ids']) for f in features)

        if self.pad_to_multiple_of:
            max_length = (
                (max_length + self.pad_to_multiple_of - 1)
                // self.pad_to_multiple_of
                * self.pad_to_multiple_of
            )

        pad_token_id = self.tokenizer.pad_token_id

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for feature in features:
            input_ids = feature['input_ids']
            attention_mask = feature['attention_mask']
            labels = feature['labels']

            pad_len = max_length - len(input_ids)

            # padding：input_ids用pad_token_id，attention_mask用0，labels用-100
            input_ids = torch.cat([
                input_ids,
                torch.full((pad_len,), pad_token_id, dtype=input_ids.dtype)
            ])
            attention_mask = torch.cat([
                attention_mask,
                torch.zeros(pad_len, dtype=attention_mask.dtype)
            ])
            labels = torch.cat([
                labels,
                torch.full((pad_len,), -100, dtype=labels.dtype)
            ])

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            'input_ids': torch.stack(batch_input_ids),
            'attention_mask': torch.stack(batch_attention_mask),
            'labels': torch.stack(batch_labels),
        }


def clean_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    强力清理DataFrame列名

    功能：
    - 去除BOM标记
    - 去除空白字符
    - 规范化列名
    - 创建列名映射

    Args:
        df: 原始DataFrame

    Returns:
        清理后的DataFrame
    """
    # 创建列名映射（原始 -> 规范化）
    column_mapping = {}
    for col in df.columns:
        normalized = normalize_column_name(col)
        column_mapping[col] = normalized

    # 重命名列
    df = df.rename(columns=column_mapping)

    return df


def find_column(df: pd.DataFrame, possible_names: List[str]) -> Optional[str]:
    """
    智能查找列名（大小写不敏感）

    Args:
        df: DataFrame
        possible_names: 可能的列名列表（小写）

    Returns:
        找到的列名，如果没找到返回None
    """
    df_columns_lower = {col.lower(): col for col in df.columns}

    for name in possible_names:
        if name.lower() in df_columns_lower:
            return df_columns_lower[name.lower()]

    return None


def normalize_json_string(json_str: str) -> str:
    """
    统一JSON字符串格式为压缩格式（无空格、无换行）

    优势：
    1. Token数量少，节省显存和计算
    2. 不受缩进风格影响，训练稳定
    3. 与API返回格式一致

    Args:
        json_str: JSON字符串（可能格式化或未格式化）

    Returns:
        压缩后的JSON字符串
    """
    try:
        # 解析JSON对象
        obj = json.loads(json_str)
        # 重新序列化为压缩格式：separators=(',', ':')移除所有空格
        return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))
    except (json.JSONDecodeError, TypeError):
        # 如果不是有效JSON，直接返回原字符串
        return json_str


def filter_flowchart_json_positions(flowchart_data: dict) -> dict:
    """
    过滤FlowChart JSON中actor的position字段

    Args:
        flowchart_data: FlowChart JSON数据

    Returns:
        过滤后的FlowChart JSON（移除了actor中的position字段）
    """
    if not isinstance(flowchart_data, dict):
        return flowchart_data

    # 深拷贝以避免修改原数据
    import copy
    filtered_data = copy.deepcopy(flowchart_data)

    # 过滤actors中的position字段
    if 'actors' in filtered_data and isinstance(filtered_data['actors'], list):
        filtered_actors = []
        for actor in filtered_data['actors']:
            if isinstance(actor, dict):
                # 创建新的actor字典，只保留name等字段，移除position
                filtered_actor = {k: v for k, v in actor.items() if k != 'position'}
                filtered_actors.append(filtered_actor)
            else:
                # 如果不是字典，直接保留
                filtered_actors.append(actor)
        filtered_data['actors'] = filtered_actors

    return filtered_data


class TextDatasetLoader:
    """文本数据集加载器 - 优化版"""

    def __init__(self):
        """初始化加载器"""
        path_cfg = get_path_config()
        self.dataset_dir = path_cfg.TEXT_DATASET_DIR
        logger.info(f"初始化TextDatasetLoader, 路径: {self.dataset_dir}")

    def load_csv_files(self) -> List[Dict]:
        """
        加载所有CSV文件

        Returns:
            数据列表,每项包含input(Low_Requirements)和output(Instruction)
        """
        all_data = []
        dataset_path = Path(self.dataset_dir)

        # ── 修复1: 目录不存在时给出清晰报错，而非静默返回空列表 ──
        if not dataset_path.exists():
            logger.error(f"数据集目录不存在: {dataset_path}")
            logger.error(f"请确认 text_dataset.csv 已放置到该目录下")
            logger.info(f"文本数据集总计: 0条")
            return all_data

        if not dataset_path.is_dir():
            logger.error(f"路径不是目录: {dataset_path}")
            logger.info(f"文本数据集总计: 0条")
            return all_data

        # ── 修复2: 大小写不敏感 + 递归搜索 ──
        # Linux 文件系统大小写敏感，glob("*.csv") 不匹配 *.CSV / *.Csv
        # rglob 同时搜索当前目录及所有子目录
        csv_files = []
        for pattern in ("*.csv", "*.CSV", "*.Csv"):
            csv_files.extend(dataset_path.rglob(pattern))
        # 去重并按文件名确定性排序（避免依赖文件系统遍历顺序）
        csv_files = sorted(
            {f.resolve(): f for f in csv_files}.values(),
            key=lambda p: p.name.lower(),
        )

        # ── 修复3: 诊断日志，打印目录实际内容，便于排查 ──
        if len(csv_files) == 0:
            all_files = list(dataset_path.rglob("*"))
            logger.warning(f"在 {dataset_path} 中未找到任何 CSV 文件")
            if all_files:
                logger.warning(f"目录中实际存在的文件({len(all_files)}个):")
                for f in all_files[:20]:  # 最多打印20条
                    logger.warning(f"  {f.relative_to(dataset_path)}")
            else:
                logger.warning(f"目录为空，请将 text_dataset.csv 放入: {dataset_path}")

        logger.info(f"找到{len(csv_files)}个CSV文件")

        for csv_file in csv_files:
            try:
                # 智能检测编码
                encoding = detect_csv_encoding(csv_file)
                df = pd.read_csv(csv_file, encoding=encoding)

                # 强力清理列名
                df = clean_dataframe_columns(df)

                logger.info(f"使用编码 '{encoding}' 读取: {csv_file.name}")

            except Exception:
                # 完全静默失败，不打印任何信息（避免乱码）
                logger.error(f"加载失败: {csv_file.name}")
                continue

            # 智能查找必要列（支持多种变体）
            low_req_col = find_column(df, ['low_requirements', 'lowrequirements', 'low requirements'])
            instruction_col = find_column(df, ['instruction', 'instructions'])
            id_col = find_column(df, ['id', 'row_id'])
            source_id_col = find_column(df, ['source_id', 'sourceid'])
            corpus_name = csv_file.stem[:-len('_dataset')] if csv_file.stem.endswith('_dataset') else csv_file.stem

            if not low_req_col or not instruction_col:
                logger.warning(f"跳过文件(缺少必要列): {csv_file.name}")
                logger.warning(f"  实际列名: {list(df.columns)}")
                continue
            if not id_col:
                raise ValueError(
                    f"Text CSV {csv_file.name} is missing a canonical ID column (`id` or `row_id`). "
                    "Extract official CSVs via scripts/preprocessing/build_general_dataset.py."
                )

            # 提取数据
            for idx_row, row in df.iterrows():
                low_req = str(row[low_req_col]).strip()
                instruction = str(row[instruction_col]).strip()

                # 跳过空值或nan
                if low_req and low_req != 'nan' and instruction and instruction != 'nan':
                    raw_id = row[id_col]
                    if pd.isna(raw_id) or not str(raw_id).strip():
                        raise ValueError(f"Empty canonical ID at {csv_file.name} row {idx_row}")
                    item_id = str(raw_id).strip()
                    row_id = item_id if item_id.startswith("text:") else f"text:{corpus_name}:{item_id}"
                    orig_source = (
                        str(row[source_id_col]).strip()
                        if source_id_col and pd.notna(row[source_id_col]) and str(row[source_id_col]).strip()
                        else item_id
                    )
                    source_id = orig_source if orig_source.startswith("text:") else f"text:{corpus_name}:{orig_source}"
                    prompt = TextInstructionTemplate.build_prompt(low_req)

                    all_data.append({
                        'row_id': row_id,
                        'domain': 'text',
                        'source_id': source_id,
                        'input': low_req,
                        'input_with_prompt': prompt,
                        'output': instruction,
                        'source': corpus_name
                    })

            logger.info(f"加载完成: {csv_file.name}, 数据量: {len(df)}")

        logger.info(f"文本数据集总计: {len(all_data)}条")
        return all_data


class ImageDatasetLoader:
    """图像数据集加载器 - 优化版"""

    def __init__(self):
        """初始化加载器"""
        path_cfg = get_path_config()
        self.dataset_csv = path_cfg.IMAGE_DATASET_CSV
        logger.info(f"初始化ImageDatasetLoader, 路径: {self.dataset_csv}")

    def load_csv_file(self) -> List[Dict]:
        """
        加载图像数据集CSV

        Returns:
            数据列表,每项包含input(description字段)和output(Instruction)
        """
        all_data = []

        if not self.dataset_csv.exists():
            logger.warning(f"图像数据集文件不存在: {self.dataset_csv}")
            return all_data

        try:
            # 智能检测编码
            encoding = detect_csv_encoding(self.dataset_csv)
            df = pd.read_csv(self.dataset_csv, encoding=encoding)

            # 强力清理列名
            df = clean_dataframe_columns(df)

            logger.info(f"使用编码 '{encoding}' 读取图像数据集")

        except Exception:
            # 完全静默失败
            logger.error("加载图像数据集失败")
            return all_data

        # 智能查找必要列
        header_col = find_column(df, ['header', 'id', 'image_id', 'row_id'])
        desc_col = find_column(df, ['description', 'desc', 'descriptions'])
        instruction_col = find_column(df, ['instruction', 'instructions'])

        if not desc_col or not instruction_col:
            logger.error("CSV缺少必要列: Description或Instruction")
            logger.error(f"实际列名: {list(df.columns)}")
            return all_data
        if not header_col:
            raise ValueError(
                f"Image CSV {self.dataset_csv.name} is missing a canonical ID column (`Header`/`id`/`row_id`)."
            )

        # 提取数据
        for idx, row in df.iterrows():
            # 解析Description（可能是JSON字符串）
            desc_str = str(row[desc_col])

            # 尝试解析JSON验证格式
            try:
                desc_json = json.loads(desc_str)
                # 验证是否包含description字段
                if 'description' in desc_json:
                    # 过滤掉无用的元数据字段
                    filtered_json = {
                        'description': desc_json.get('description', ''),
                        'details': desc_json.get('details', {})
                    }
                    # 统一为压缩JSON格式（无空格、无换行）
                    description = normalize_json_string(json.dumps(filtered_json, ensure_ascii=False))
                else:
                    logger.warning(f"行{idx}: JSON不包含description字段，跳过")
                    continue
            except (json.JSONDecodeError, TypeError, ValueError):
                description = desc_str.strip()

            instruction = str(row[instruction_col]).strip()

            # 跳过空值或nan
            if description and description != 'nan' and instruction and instruction != 'nan':
                raw_header = row[header_col]
                if pd.isna(raw_header) or not str(raw_header).strip():
                    raise ValueError(f"Empty canonical Header/ID at {self.dataset_csv.name} row {idx}")
                header_val = str(raw_header).strip()
                if header_val.endswith('.0') and header_val[:-2].isdigit():
                    header_val = header_val[:-2]
                row_id = header_val if header_val.startswith("image:") else f"image:{header_val}"
                stem = row_id.split(":", 1)[1]
                if stem.startswith("design2code_"):
                    source_id = f"design2code:{stem[len('design2code_'):]}"
                elif stem.startswith("webpage_"):
                    source_id = f"webpage:{stem[len('webpage_'):]}"
                else:
                    source_id = f"coco:{stem}"
                prompt = ImageInstructionTemplate.build_prompt(description)

                all_data.append({
                    'row_id': row_id,
                    'domain': 'image',
                    'source_id': source_id,
                    'input': description,
                    'input_with_prompt': prompt,
                    'output': instruction,
                    'source': 'image_dataset'
                })

        logger.info(f"图像数据集加载完成, 数据量: {len(all_data)}")

        return all_data


class FlowChartDatasetLoader:
    """
    FlowChart数据集加载器

    使用单一数据集：flowchart_dataset.csv（1500条数据）
    """

    def __init__(self):
        """
        初始化FlowChart数据加载器
        """
        self.path_cfg = get_path_config()
        self.dataset_csv = self.path_cfg.FLOWCHART_DATASET_CSV

        logger.info(f"初始化FlowChart数据加载器 - 数据集: {self.dataset_csv}")

    def load_csv_file(self) -> List[Dict]:
        """
        加载FlowChart CSV文件

        Returns:
            数据列表，每项包含input和output
        """
        csv_path = self.dataset_csv

        logger.info(f"加载FlowChart数据集: {csv_path}")

        if not csv_path.exists():
            logger.error(f"FlowChart数据集文件不存在: {csv_path}")
            return []

        try:
            # 检测编码
            encoding = detect_csv_encoding(csv_path)
            logger.info(f"检测到编码: {encoding}")

            # 读取CSV
            df = pd.read_csv(csv_path, encoding=encoding)

            # 规范化列名
            df.columns = [normalize_column_name(col) for col in df.columns]
            logger.info(f"规范化后的列名: {list(df.columns)}")

            # 列名映射（灵活处理不同的命名）
            column_map = {
                'description': ['description', 'desc', 'flowchart_description', 'Description'],
                'instruction': ['instruction', 'Instruction', 'output', 'Output']
            }

            # 查找实际的列名
            header_col = find_column(df, ['header', 'id', 'row_id', 'diagram_id'])
            desc_col = None
            inst_col = None

            for standard_name, possible_names in column_map.items():
                possible_names_lower = [normalize_column_name(n) for n in possible_names]
                for col in df.columns:
                    if col in possible_names_lower:
                        if standard_name == 'description':
                            desc_col = col
                        elif standard_name == 'instruction':
                            inst_col = col
                        break

            # 验证必需列
            if desc_col is None or inst_col is None:
                logger.error(f"未找到必需的列。实际列名: {list(df.columns)}")
                logger.error(f"需要包含: description 和 instruction 列")
                return []
            if header_col is None:
                raise ValueError(
                    f"FlowChart CSV {csv_path.name} is missing a canonical ID column (`Header`/`id`/`row_id`)."
                )

            logger.info(f"使用列: description='{desc_col}', instruction='{inst_col}'")

            # 处理数据
            data_list = []
            for idx, row in df.iterrows():
                description = row[desc_col]
                instruction = row[inst_col]

                # 跳过空值
                if pd.isna(description) or pd.isna(instruction):
                    continue

                raw_header = row[header_col]
                if pd.isna(raw_header) or not str(raw_header).strip():
                    raise ValueError(f"Empty canonical Header/ID at {csv_path.name} row {idx}")
                header_val = str(raw_header).strip()

                # 如果description是JSON字符串，验证、过滤position并统一格式
                if isinstance(description, str) and description.strip().startswith('{'):
                    try:
                        desc_json = json.loads(description)
                        if 'actors' in desc_json or 'use_cases' in desc_json or {'nodes', 'edges'} <= desc_json.keys():
                            filtered_json = filter_flowchart_json_positions(desc_json)
                            description = normalize_json_string(json.dumps(filtered_json, ensure_ascii=False))
                        elif 'description' in desc_json:
                            filtered_json = filter_flowchart_json_positions(desc_json)
                            description = normalize_json_string(json.dumps(filtered_json, ensure_ascii=False))
                        else:
                            logger.warning(f"行{idx}: FlowChart JSON格式不符合预期，跳过")
                            continue
                    except json.JSONDecodeError:
                        pass

                row_id = header_val if header_val.startswith("flowchart:") else f"flowchart:{header_val}"
                stem = row_id.split(":", 1)[1]
                prompt = FlowChartInstructionTemplate.build_prompt(str(description))

                data_list.append({
                    'row_id': row_id,
                    'domain': 'flowchart',
                    'source_id': f"plantuml:{stem}",
                    'input': str(description),
                    'input_with_prompt': prompt,
                    'output': str(instruction),
                    'source': 'flowchart_dataset'
                })

            logger.info(f"成功加载FlowChart数据: {len(data_list)}条")
            return data_list

        except Exception as e:
            logger.error(f"加载FlowChart数据失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []


class GeneralDatasetLoader:
    """
    通用专家数据集加载器

    功能：
    - 加载text + image + flowchart三种数据
    - 统一使用GeneralInstructionTemplate处理所有输入
    - 确保训练推理一致性
    """

    def __init__(self, use_domain_templates: bool = False):
        """
        初始化通用数据加载器
        """
        self.use_domain_templates = use_domain_templates
        logger.info(f"初始化GeneralDatasetLoader - 将加载text + image + flowchart数据")
        logger.info(f"模板模式: {'各领域专用模板 (Task-Specific / Multi-Expert)' if use_domain_templates else '通用模板 (Unified)'}")

    def load_all_data(self) -> List[Dict]:
        """
        加载所有类型的数据并统一使用GeneralInstructionTemplate

        Returns:
            数据列表，每项包含input、input_with_prompt和output
        """
        all_data = []

        # 1. 加载文本数据
        logger.info("加载文本数据...")
        text_loader = TextDatasetLoader()
        text_raw = text_loader.load_csv_files()

        # 重新构建prompt - 使用GeneralInstructionTemplate
        for item in text_raw:
            if self.use_domain_templates:
                prompt = TextInstructionTemplate.build_prompt(item['input'])
            else:
                prompt = GeneralInstructionTemplate.build_prompt(
                    item['input'],
                    force_type='text'
                )
            all_data.append({
                'row_id': item.get('row_id'),
                'domain': 'text',
                'source_id': item.get('source_id'),
                'input': item['input'],
                'input_with_prompt': prompt,
                'output': item['output'],
                'source': item['source'],
                'data_type': 'text'
            })

        logger.info(f"文本数据: {len(text_raw)}条")

        # 2. 加载图像数据
        logger.info("加载图像数据...")
        image_loader = ImageDatasetLoader()
        image_raw = image_loader.load_csv_file()

        # 重新构建prompt - 使用GeneralInstructionTemplate
        for item in image_raw:
            if self.use_domain_templates:
                prompt = ImageInstructionTemplate.build_prompt(item['input'])
            else:
                prompt = GeneralInstructionTemplate.build_prompt(
                    item['input'],
                    force_type='image'
                )
            all_data.append({
                'row_id': item.get('row_id'),
                'domain': 'image',
                'source_id': item.get('source_id'),
                'input': item['input'],
                'input_with_prompt': prompt,
                'output': item['output'],
                'source': item['source'],
                'data_type': 'image'
            })

        logger.info(f"图像数据: {len(image_raw)}条")

        # 3. 加载FlowChart数据
        logger.info(f"加载FlowChart数据...")
        flowchart_loader = FlowChartDatasetLoader()
        flowchart_raw = flowchart_loader.load_csv_file()

        # 重新构建prompt - 使用GeneralInstructionTemplate
        for item in flowchart_raw:
            if self.use_domain_templates:
                prompt = FlowChartInstructionTemplate.build_prompt(str(item['input']))
            else:
                try:
                    flowchart_json = json.loads(item['input']) if isinstance(item['input'], str) else item['input']
                    flowchart_json = filter_flowchart_json_positions(flowchart_json)
                except (json.JSONDecodeError, TypeError):
                    flowchart_json = {"description": item['input'], "details": {"diagram_type": "FlowChart"}}
                prompt = GeneralInstructionTemplate.build_prompt(flowchart_json, force_type='flowchart')
            all_data.append({
                'row_id': item.get('row_id'),
                'domain': 'flowchart',
                'source_id': item.get('source_id'),
                'input': item['input'],
                'input_with_prompt': prompt,
                'output': item['output'],
                'source': item['source'],
                'data_type': 'flowchart'
            })

        logger.info(f"FlowChart数据: {len(flowchart_raw)}条")

        # 统计
        logger.info(f"通用数据集总计: {len(all_data)}条")
        logger.info(f"  - 文本: {len(text_raw)}条")
        logger.info(f"  - 图像: {len(image_raw)}条")
        logger.info(f"  - FlowChart: {len(flowchart_raw)}条")

        return all_data


DEFAULT_SPLITS_CSV = Path(__file__).resolve().parents[2] / "datasets" / "splits.csv"
VALID_SPLITS = frozenset({"train", "val", "test"})
REQUIRED_SPLIT_COLUMNS = ("row_id", "domain", "source_id", "group_id", "split")
EXPECTED_SPLIT_COUNTS: Dict[str, Dict[str, int]] = {
    "text": {"train": 1978, "val": 247, "test": 247},
    "image": {"train": 800, "val": 100, "test": 100},
    "flowchart": {"train": 1200, "val": 150, "test": 150},
    "general": {"train": 3978, "val": 497, "test": 497},
}


def load_official_splits(splits_csv: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    """
    Load and validate the fixed source-isolated partition table (`datasets/splits.csv`).

    Raises:
        FileNotFoundError: If `splits.csv` does not exist.
        ValueError: If required columns are missing, any required field is empty,
            any split label is invalid, any `row_id` is duplicated, or any
            `source_id` / `group_id` spans multiple partitions.
    """
    path = Path(splits_csv) if splits_csv is not None else DEFAULT_SPLITS_CSV
    if not path.is_file():
        raise FileNotFoundError(f"Official split file not found: {path}")

    mapping: Dict[str, Dict[str, str]] = {}
    source_splits: Dict[str, Set[str]] = defaultdict(set)
    group_splits: Dict[str, Set[str]] = defaultdict(set)

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_SPLIT_COLUMNS if c not in fieldnames]
        if missing_cols:
            raise ValueError(f"Split file {path} is missing required columns: {missing_cols}")

        for line_no, raw_row in enumerate(reader, start=2):
            row = {k: (raw_row.get(k) or "").strip() for k in REQUIRED_SPLIT_COLUMNS}
            for col in REQUIRED_SPLIT_COLUMNS:
                if not row[col]:
                    raise ValueError(f"Split file {path} line {line_no} has empty '{col}'")
            if row["split"] not in VALID_SPLITS:
                raise ValueError(
                    f"Split file {path} line {line_no} has invalid split '{row['split']}' "
                    f"(expected one of {sorted(VALID_SPLITS)})"
                )
            rid = row["row_id"]
            if rid in mapping:
                raise ValueError(f"Duplicate row_id '{rid}' in split file {path} (line {line_no})")
            mapping[rid] = row
            source_splits[row["source_id"]].add(row["split"])
            group_splits[row["group_id"]].add(row["split"])

    if not mapping:
        raise ValueError(f"Split file {path} contains no rows")

    leaked_sources = [s for s, parts in source_splits.items() if len(parts) > 1]
    if leaked_sources:
        raise ValueError(f"Split file {path} has cross-split source_id leakage: {leaked_sources[:5]}")
    leaked_groups = [g for g, parts in group_splits.items() if len(parts) > 1]
    if leaked_groups:
        raise ValueError(f"Split file {path} has cross-split group_id leakage: {leaked_groups[:5]}")

    return mapping


def split_dataset_by_table(
    data: List[Dict],
    splits_csv: Optional[Path] = None,
    expert_type: Optional[str] = None,
    require_complete: bool = True,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Partition records strictly and deterministically according to `datasets/splits.csv`.

    No random re-splitting or missing-ID fallback is permitted. Output order inside
    each partition is sorted by canonical `row_id`, making partitions invariant to
    input row ordering.

    Args:
        data: Records containing canonical `row_id`.
        splits_csv: Path to `splits.csv` (defaults to repository `datasets/splits.csv`).
        expert_type: Optional modality scope (`text`, `image`, `flowchart`, `general`).
        require_complete: If True (default, full-dataset mode), require exact full
            coverage of every row assigned to `expert_type` in `splits.csv` (and exact
            official counts when reading the default repository `datasets/splits.csv`).
            If False (subset mode), allow a valid non-empty subset while still enforcing
            strict ID, duplicate, conflict, and cross-split leakage validation.
    """
    if not data:
        raise ValueError("Cannot split an empty dataset")

    normalized_expert = (expert_type or "").strip().lower() or None
    if normalized_expert == "uml":
        normalized_expert = "flowchart"
    if normalized_expert is not None and normalized_expert not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(
            f"Unsupported expert_type '{expert_type}' (expected one of {sorted(EXPECTED_SPLIT_COUNTS)})"
        )

    split_path = Path(splits_csv) if splits_csv is not None else DEFAULT_SPLITS_CSV
    mapping = load_official_splits(split_path)

    buckets: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    seen_ids: Set[str] = set()
    observed_source_splits: Dict[str, Set[str]] = defaultdict(set)
    observed_group_splits: Dict[str, Set[str]] = defaultdict(set)

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Record at index {idx} must be a dict")
        raw_rid = item.get("row_id")
        if not isinstance(raw_rid, str) or not raw_rid.strip():
            raise ValueError(
                f"Record at index {idx} is missing a non-empty canonical 'row_id'. "
                "Random fallback splitting is disabled; preserve row_id from upstream CSV loaders."
            )
        row_id = raw_rid.strip()
        if row_id in seen_ids:
            raise ValueError(f"Duplicate row_id '{row_id}' in input records")
        seen_ids.add(row_id)

        if row_id not in mapping:
            raise KeyError(
                f"Unknown row_id '{row_id}' not found in {split_path}. "
                "Run scripts/preprocessing/build_general_dataset.py to extract the official datasets."
            )
        meta = mapping[row_id]

        # Enforce modality scope if requested
        if normalized_expert and normalized_expert != "general" and meta["domain"] != normalized_expert:
            raise ValueError(
                f"Record '{row_id}' belongs to domain '{meta['domain']}', "
                f"incompatible with requested expert_type '{normalized_expert}'"
            )

        # Reject conflicting metadata already attached on input records
        if item.get("split") and str(item["split"]).strip() != meta["split"]:
            raise ValueError(
                f"Conflicting split for '{row_id}': record specifies '{item['split']}', "
                f"official table specifies '{meta['split']}'"
            )
        if item.get("domain"):
            rec_dom = str(item["domain"]).strip().lower()
            if rec_dom == "uml":
                rec_dom = "flowchart"
            if rec_dom != meta["domain"]:
                raise ValueError(
                    f"Conflicting domain for '{row_id}': record specifies '{item['domain']}', "
                    f"official table specifies '{meta['domain']}'"
                )
        if item.get("source_id") and str(item["source_id"]).strip() != meta["source_id"]:
            raise ValueError(
                f"Conflicting source_id for '{row_id}': record specifies '{item['source_id']}', "
                f"official table specifies '{meta['source_id']}'"
            )
        if item.get("group_id") and str(item["group_id"]).strip() != meta["group_id"]:
            raise ValueError(
                f"Conflicting group_id for '{row_id}': record specifies '{item['group_id']}', "
                f"official table specifies '{meta['group_id']}'"
            )

        enriched = dict(item)
        enriched["row_id"] = row_id
        enriched["source_id"] = meta["source_id"]
        enriched["group_id"] = meta["group_id"]
        enriched["split"] = meta["split"]
        enriched["domain"] = meta["domain"]
        enriched.setdefault("data_type", meta["domain"])

        buckets[meta["split"]].append(enriched)
        observed_source_splits[meta["source_id"]].add(meta["split"])
        observed_group_splits[meta["group_id"]].add(meta["split"])

    # Deterministic order invariant to input row order
    for part in buckets:
        buckets[part].sort(key=lambda r: r["row_id"])

    # Verify zero source_id or group_id leakage across partitions
    leaked_src = [s for s, parts in observed_source_splits.items() if len(parts) > 1]
    if leaked_src:
        raise ValueError(f"Cross-split leakage detected on source_id: {leaked_src[:5]}")
    leaked_grp = [g for g, parts in observed_group_splits.items() if len(parts) > 1]
    if leaked_grp:
        raise ValueError(f"Cross-split leakage detected on group_id: {leaked_grp[:5]}")

    # Full-dataset completeness validation
    if require_complete:
        if normalized_expert is None or normalized_expert == "general":
            expected_ids = set(mapping.keys())
        else:
            expected_ids = {rid for rid, m in mapping.items() if m["domain"] == normalized_expert}
        missing_ids = expected_ids - seen_ids
        if missing_ids:
            raise ValueError(
                f"Incomplete dataset for '{normalized_expert or 'general'}' in full-dataset mode: "
                f"missing {len(missing_ids)}/{len(expected_ids)} rows (examples: {sorted(missing_ids)[:5]}). "
                "Pass require_complete=False only when intentionally evaluating a validated subset."
            )
        if split_path.resolve() == DEFAULT_SPLITS_CSV.resolve():
            target_key = normalized_expert or "general"
            actual_counts = {p: len(buckets[p]) for p in ("train", "val", "test")}
            if actual_counts != EXPECTED_SPLIT_COUNTS[target_key]:
                raise ValueError(
                    f"Split count mismatch for '{target_key}': got {actual_counts}, "
                    f"expected {EXPECTED_SPLIT_COUNTS[target_key]}"
                )

    logger.info(
        f"官方划分加载完成 ({normalized_expert or 'general'}, require_complete={require_complete}) - "
        f"训练: {len(buckets['train'])}, 验证: {len(buckets['val'])}, 测试: {len(buckets['test'])}"
    )
    return buckets["train"], buckets["val"], buckets["test"]


def split_dataset_for_expert(
    data: List[Dict],
    expert_type: str,
    splits_csv: Optional[Path] = None,
    require_complete: bool = True,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Partition dataset for a given expert (`text`, `image`, `flowchart`, `general`)
    strictly using the fixed source-isolated `datasets/splits.csv` table.

    Official counts (full-dataset mode, `require_complete=True`):
      - Text:      1978 / 247 / 247
      - Image:      800 / 100 / 100
      - FlowChart: 1200 / 150 / 150
      - General:   3978 / 497 / 497
    """
    return split_dataset_by_table(
        data=data,
        splits_csv=splits_csv,
        expert_type=expert_type,
        require_complete=require_complete,
    )


def create_dataloader(
    dataset: InstructionDataset,
    batch_size: int = None,
    shuffle: bool = True,
    num_workers: int = 8
) -> DataLoader:
    """
    创建DataLoader

    Args:
        dataset: 数据集
        batch_size: 批次大小（如果为None则使用配置）
        shuffle: 是否打乱
        num_workers: 工作进程数

    Returns:
        DataLoader对象
    """
    if batch_size is None:
        train_cfg = get_training_config()
        batch_size = train_cfg.batch_size

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False
    )