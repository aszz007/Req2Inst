"""
数据预处理模块
提供文本（TextRank + 依存句法分析 + Algorithm 1 增强 + 质量过滤）、
图像（MS COCO 使用 BLIP-2，UI 设计截图使用 Qwen3-VL-8B）和 FlowChart（Qwen3-VL-8B）预处理接口。
"""

from .image_to_json import (
    convert_image_to_json,
    batch_convert_images,
    get_blip2_model,
    get_vision_model,
)

from .flowchart_to_json import (
    convert_flowchart_to_json,
    batch_convert_flowcharts,
)

from .text_preprocessing import (
    AugmentationQualityFilter,
    BackTranslator,
    DependencyParser,
    QualityRubricRecord,
    TextDataAugmenter,
    TextRankExtractor,
    preprocess_requirement_text,
    random_synonym_replacement,
    random_word_swap,
)

__all__ = [
    # 文本预处理与增强（Section 3.1.2 / Algorithm 1）
    'TextRankExtractor',
    'DependencyParser',
    'BackTranslator',
    'TextDataAugmenter',
    'QualityRubricRecord',
    'AugmentationQualityFilter',
    'preprocess_requirement_text',
    'random_synonym_replacement',
    'random_word_swap',

    # 图像处理（BLIP-2 / Qwen3-VL-8B）
    'convert_image_to_json',
    'batch_convert_images',
    'get_blip2_model',
    'get_vision_model',

    # FlowChart处理（Qwen3-VL-8B）
    'convert_flowchart_to_json',
    'batch_convert_flowcharts',
]
