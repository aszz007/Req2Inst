"""
图像离线识别脚本（论文 Section 3.1.2 / Section 4.2 / Table 1）
功能：
  - 批量识别 MS COCO 图像（默认 BLIP-2，可选 Qwen3-VL-8B）与 Design2Code UI 设计截图（Qwen3-VL-8B）
  - 输出结构化 JSON 识别结果到 outputs/recognition_results/image/ 目录

用法：
  python scripts/preprocessing/raw_to_interim/image/recognize_image.py --source-type coco --backend blip2 --input data/raw/image/coco_500
  python scripts/preprocessing/raw_to_interim/image/recognize_image.py --source-type ui_screenshot --backend qwen3_vl --input data/raw/image/design2code_500
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict

# 添加项目根目录到Python路径
# 脚本位于: scripts/preprocessing/raw_to_interim/image/recognize_image.py
# 需要向上4层到达项目根目录
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from models.vision_model import Blip2VisionModel, VisionModel
from config.settings import get_path_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='批量离线识别 MS COCO 图像（BLIP-2 / Qwen3-VL-8B）或 UI 设计截图（Qwen3-VL-8B）')
    parser.add_argument(
        '--source-type',
        type=str,
        default='coco',
        choices=['coco', 'ui_screenshot'],
        help='图像来源类型：coco（MS COCO 开放域图像）或 ui_screenshot（Design2Code 网页 UI 截图）'
    )
    parser.add_argument(
        '--backend',
        type=str,
        default=None,
        choices=['blip2', 'qwen3_vl'],
        help='视觉预处理模型后端（默认按论文配置：coco -> blip2, ui_screenshot -> qwen3_vl）'
    )
    parser.add_argument(
        '--version',
        type=str,
        default=None,
        choices=['qwen3', 'blip2'],
        help='兼容参数：等同于 --backend（qwen3 -> qwen3_vl, blip2 -> blip2）'
    )
    parser.add_argument(
        '--input',
        type=str,
        default=None,
        help='输入图片文件夹路径（默认使用配置中的目录）'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出JSON文件路径（默认输出到outputs/recognition_results/image/）'
    )
    parser.add_argument(
        '--single',
        type=str,
        default=None,
        help='单张图片路径（用于快速测试）'
    )
    return parser.parse_args()


def _resolve_backend(source_type: str, backend: str = None, version: str = None) -> str:
    if backend:
        return backend
    if version == 'blip2':
        return 'blip2'
    if version == 'qwen3':
        return 'qwen3_vl'
    return 'qwen3_vl' if source_type == 'ui_screenshot' else 'blip2'


def _load_backend(backend: str):
    if backend == 'blip2':
        return Blip2VisionModel()
    return VisionModel(version='qwen3')


def _recognize_with_model(model, image_path: str, source_type: str, backend: str) -> Dict:
    if backend == 'blip2':
        return model.recognize_image(image_path)
    if source_type == 'ui_screenshot':
        return model.recognize_ui_screenshot(image_path)
    return model.recognize_image(image_path)


def recognize_single_image(image_path: str, version: str = 'qwen3', source_type: str = 'coco', backend: str = None) -> Dict:
    """识别单张图片"""
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")

    resolved_backend = _resolve_backend(source_type, backend=backend, version=version)
    print(f"\n{'='*80}")
    print(f"单图识别 ({source_type} / {resolved_backend})")
    print(f"{'='*80}")
    print(f"图片路径: {image_path}")
    print(f"{'='*80}\n")

    model = _load_backend(resolved_backend)
    model_info = model.get_model_info()
    print(f"[模型信息] {model_info['model_name']}")
    print(f"[设备] {model_info['device']}\n")

    result = _recognize_with_model(model, str(image_path), source_type, resolved_backend)
    result['image_path'] = str(image_path)
    result['image_name'] = image_path.name
    result['model_version'] = resolved_backend

    # 显示结果
    print(f"\n{'='*80}")
    print(f"识别结果")
    print(f"{'='*80}")
    if result.get('recognition_status') == 'success':
        print(f"✓ 识别成功")
        print(f"置信度: {result.get('confidence', 0):.3f}")
        print(f"\n描述: {result.get('description', '')}")

        details = result.get('details', {})
        if details:
            print(f"\n详细信息:")
            print(f"  场景: {details.get('scene', 'unknown')}")
            print(f"  对象: {', '.join(details.get('objects', []))}")
            if details.get('spatial_info'):
                print(f"  空间信息: {details.get('spatial_info')}")
    else:
        print(f"✗ 识别失败: {result.get('error', '未知错误')}")

    print(f"{'='*80}\n")

    return result


def batch_recognize_images(
    image_folder: str,
    version: str = None,
    output_file: str = None,
    source_type: str = 'coco',
    backend: str = None,
) -> List[Dict]:
    """
    批量识别文件夹中的所有图像

    Args:
        image_folder: 图片文件夹路径
        version: 兼容参数（'qwen3' 或 'blip2'）
        output_file: 输出JSON文件路径（None则自动生成）
        source_type: 'coco' 或 'ui_screenshot'
        backend: 'blip2' 或 'qwen3_vl'
    """
    image_folder = Path(image_folder)

    if not image_folder.exists():
        raise FileNotFoundError(f"文件夹不存在: {image_folder}")

    # 获取所有图片文件（去重）
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp']
    image_files = set()
    for ext in image_extensions:
        image_files.update(image_folder.glob(f"*{ext}"))
        image_files.update(image_folder.glob(f"*{ext.upper()}"))

    image_files = sorted(list(image_files))
    total_images = len(image_files)

    resolved_backend = _resolve_backend(source_type, backend=backend, version=version)

    print(f"\n{'='*80}")
    print(f"批量识别图像 ({source_type} / {resolved_backend})")
    print(f"{'='*80}")
    print(f"图片文件夹: {image_folder}")
    print(f"找到图片数量: {total_images}")
    print(f"{'='*80}\n")

    if total_images == 0:
        print("[警告] 未找到任何图片文件")
        return []

    # 初始化模型
    print(f"[模型加载] 正在加载 {resolved_backend} 视觉模型...")
    model = _load_backend(resolved_backend)
    model_info = model.get_model_info()
    print(f"[模型信息] {model_info['model_name']}")
    print(f"[设备] {model_info['device']}\n")

    # 批量识别
    results = []
    success_count = 0
    fail_count = 0

    for idx, image_path in enumerate(image_files, 1):
        print(f"\n[{idx}/{total_images}] 处理: {image_path.name}")
        print("-" * 70)

        try:
            result = _recognize_with_model(model, str(image_path), source_type, resolved_backend)

            # 添加元数据
            result['image_path'] = str(image_path)
            result['image_name'] = image_path.name
            result['model_version'] = resolved_backend
            result['source_type'] = source_type

            results.append(result)

            if result.get('recognition_status') == 'success':
                success_count += 1
                print(f"✓ 识别成功")
                print(f"  置信度: {result.get('confidence', 0):.3f}")
                print(f"  描述: {result.get('description', '')[:80]}...")
            else:
                fail_count += 1
                print(f"✗ 识别失败: {result.get('error', '未知错误')}")

        except Exception as e:
            fail_count += 1
            print(f"✗ 处理失败: {str(e)}")
            results.append({
                'image_path': str(image_path),
                'image_name': image_path.name,
                'model_version': resolved_backend,
                'source_type': source_type,
                'recognition_status': 'failed',
                'error': str(e)
            })

    # 确定输出路径
    if output_file is None:
        path_cfg = get_path_config()
        output_dir = path_cfg.IMAGE_RECOGNITION_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"image_recognition_{source_type}_{resolved_backend}_{timestamp}.json"
    else:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)

    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 打印统计信息
    print(f"\n{'='*80}")
    print(f"批量识别完成")
    print(f"{'='*80}")
    print(f"总图片数: {total_images}")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"成功率: {success_count/total_images*100:.1f}%")
    print(f"结果已保存至: {output_file}")
    print(f"{'='*80}\n")

    return results


def main():
    """主函数"""
    args = parse_args()

    resolved_backend = _resolve_backend(args.source_type, backend=args.backend, version=args.version)
    print("=" * 80)
    print(" " * 25 + f"图像离线识别系统")
    print("=" * 80)
    print(f"图像来源: {args.source_type}")
    print(f"视觉模型: {resolved_backend}")
    print(f"功能: 离线提取视觉实体/页面结构并生成英文 JSON 描述")
    print("=" * 80 + "\n")

    try:
        # 单图识别模式
        if args.single:
            result = recognize_single_image(
                args.single,
                version=args.version,
                source_type=args.source_type,
                backend=resolved_backend,
            )

            # 保存结果
            path_cfg = get_path_config()
            output_dir = path_cfg.IMAGE_RECOGNITION_DIR
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = output_dir / f"single_image_{timestamp}.json"

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            print(f"结果已保存至: {output_file}")

        # 批量识别模式
        else:
            # 确定输入路径
            if args.input:
                image_folder = args.input
            else:
                path_cfg = get_path_config()
                if args.source_type == 'ui_screenshot':
                    image_folder = path_cfg.DESIGN2CODE_DIR
                else:
                    image_folder = path_cfg.COCO_500_DIR if path_cfg.COCO_500_DIR.exists() else path_cfg.COCO_1K_DIR
                print(f"[提示] 使用默认输入目录: {image_folder}")
                print(f"[提示] 可使用 --input 参数指定其他目录\n")

            # 批量识别
            results = batch_recognize_images(
                image_folder=image_folder,
                version=args.version,
                output_file=args.output,
                source_type=args.source_type,
                backend=resolved_backend,
            )

            # 展示部分结果示例
            if results and results[0].get('recognition_status') == 'success':
                print("\n" + "="*80)
                print("结果示例（第一张图片）")
                print("="*80)
                first_result = results[0]
                # 只显示关键字段
                sample = {
                    'image_name': first_result.get('image_name'),
                    'model_version': first_result.get('model_version'),
                    'recognition_status': first_result.get('recognition_status'),
                    'confidence': first_result.get('confidence'),
                    'description': first_result.get('description', '')[:150] + "..."
                }
                print(json.dumps(sample, ensure_ascii=False, indent=2))
                print("="*80)

        print("\n✓ 所有识别任务完成！")

    except Exception as e:
        print(f"\n✗ 程序执行失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()