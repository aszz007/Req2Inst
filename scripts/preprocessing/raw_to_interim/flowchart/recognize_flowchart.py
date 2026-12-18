"""
FlowChart识别脚本（简化版）
功能：
  - 批量识别文件夹中的FlowChart
  - 支持Qwen2.5和Qwen3两个视觉模型版本
  - 输出识别结果到outputs/recognition_results/flowchart/目录
  - 直接调用VisionModel，无冗余代码

用法：
  python scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py --version qwen3
  python scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py --version qwen2.5
  python scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py --version qwen3 --input /path/to/images
"""

import argparse
import json
import hashlib
import re
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict

# 添加项目根目录到Python路径
# 脚本位于: scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py
# 需要向上4层到达项目根目录
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from models.vision_model import VisionModel
from config.settings import get_path_config


def extract_metadata_from_path(image_path: Path) -> dict:
    """
    从图片路径中提取领域和复杂度元数据

    路径格式: .../domain/domain_complexity_index.png
    例如: .../ecommerce/ecommerce_simple_001.png

    Args:
        image_path: 图片路径

    Returns:
        dict: 包含domain和complexity的字典
    """
    match = re.fullmatch(r"(.+)_(simple|medium|complex)_\d+", image_path.stem)
    if match:
        return {"domain": match[1], "complexity": match[2]}
    return {"domain": image_path.parent.name or "unknown", "complexity": "unknown"}


def _summary(result):
    data = json.loads(result["description"])
    if set(data) != {"system_boundary", "actors", "nodes", "edges", "overall_description"}:
        raise ValueError("Expected the five FlowChart recognition fields")
    print("system_boundary:", data["system_boundary"]["name"],
          *(f"{key}={len(data[key])}" for key in
            ("actors", "nodes", "edges")))


def _save_results(path, records):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(records, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    tmp.replace(path)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='批量识别FlowChart')
    parser.add_argument(
        '--version',
        type=str,
        default='qwen3',
        choices=['qwen2.5', 'qwen3'],
        help='选择视觉模型版本（默认: qwen3）'
    )
    parser.add_argument(
        '--input',
        type=str,
        default=None,
        help='输入图片文件夹路径（默认使用配置中的测试目录）'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出JSON文件路径（默认输出到outputs/recognition_results/flowchart/）'
    )
    parser.add_argument(
        '--single',
        type=str,
        default=None,
        help='单张图片路径（用于快速测试）'
    )
    parser.add_argument(
        '--streaming',
        action='store_true',
        help='启用流式输出模式（实时显示生成内容）'
    )
    parser.add_argument("--resume", action="store_true",
                        help="Reuse successful hybrid results from --output and retry failures")
    args = parser.parse_args()
    if args.resume and (not args.output or args.single):
        parser.error("--resume requires batch mode and --output")
    return args


def recognize_single_flowchart(image_path: str, version: str = 'qwen3', streaming: bool = False) -> Dict:
    """
    识别单张FlowChart

    Args:
        image_path: 图片路径
        version: 模型版本

    Returns:
        dict: 识别结果
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")

    print(f"\n{'='*80}")
    print(f"单图识别 - FlowChart")
    print(f"{'='*80}")
    print(f"模型版本: {version.upper()}")
    print(f"图片路径: {image_path}")
    print(f"{'='*80}\n")

    # 初始化模型
    print(f"[模型加载] 正在加载 {version.upper()} 视觉模型...")
    model = VisionModel(version=version)
    model_info = model.get_model_info()
    print(f"[模型信息] {model_info['model_name']}")
    print(f"[设备] {model_info['device']}\n")

    # 识别
    print(f"[识别中] 正在处理FlowChart...")
    result = model.recognize_flowchart(str(image_path), streaming=streaming)

    # 添加元数据
    result['image_path'] = str(image_path)
    result['image_name'] = image_path.name
    result['model_version'] = version

    # 提取并添加领域和复杂度信息
    metadata = extract_metadata_from_path(image_path)
    result['domain'] = metadata['domain']
    result['complexity'] = metadata['complexity']

    # 显示结果
    print(f"\n{'='*80}")
    print(f"识别结果")
    print(f"{'='*80}")
    if result.get('success', False):
        print(f"识别成功")

        # 尝试解析并显示简要信息
        _summary(result)
    else:
        print(f"识别失败: {result.get('error', '未知错误')}")

    print(f"{'='*80}\n")

    return result


def batch_recognize_flowchart(
    image_folder: str,
    version: str = 'qwen3',
    output_file: str = None,
    streaming: bool = False,
    resume: bool = False
) -> List[Dict]:
    """
    批量识别文件夹中的所有FlowChart

    Args:
        image_folder: 图片文件夹路径
        version: 模型版本（'qwen3' 或 'qwen2.5'）
        output_file: 输出JSON文件路径（None则自动生成）

    Returns:
        list: 所有识别结果的列表
    """
    image_folder = Path(image_folder)

    if not image_folder.exists():
        raise FileNotFoundError(f"文件夹不存在: {image_folder}")

    # 获取所有图片文件（递归查找子文件夹，去重）
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    image_files = sorted(p for p in image_folder.rglob("*")
                         if p.is_file() and p.suffix.lower() in extensions)
    if len({p.stem for p in image_files}) != len(image_files):
        raise ValueError("Image stems must be unique for dataset matching")
    total_images = len(image_files)

    print(f"\n{'='*80}")
    print(f"批量识别FlowChart")
    print(f"{'='*80}")
    print(f"模型版本: {version.upper()}")
    print(f"图片文件夹: {image_folder}")
    print(f"找到图片数量: {total_images}")
    print(f"{'='*80}\n")

    if total_images == 0:
        print("[警告] 未找到任何图片文件")
        return []

    # 初始化模型
    if resume and not output_file:
        raise ValueError("Resume requires an output file")
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = get_path_config().FLOWCHART_RECOGNITION_DIR / f"flowchart_recognition_{version}_{timestamp}.json"
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    if resume and output_file.exists():
        previous = json.loads(output_file.read_text(encoding="utf-8-sig"))
        records = {item["image_name"]: item for item in previous}
        if len(records) != len(previous) or records.keys() - {p.name for p in image_files}:
            raise ValueError("Resume file contains duplicate or unrelated images")

    model = None
    pending = 0
    try:
        for idx, path in enumerate(image_files, 1):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            old = records.get(path.name, {})
            if (old.get("success") and old.get("model_version", version) == version
                    and old.get("image_sha256", digest) == digest):
                try:
                    _summary(old)
                except (KeyError, ValueError, TypeError):
                    pass  # Retry old schemas and malformed successful entries.
                else:
                    continue
            if model is None:
                model = VisionModel(version=version)
            print(f"[{idx}/{total_images}] {path.name}")
            try:
                item = model.recognize_flowchart(str(path), streaming=streaming)
            except Exception as exc:
                item = {"success": False, "error": str(exc)}
            item.update(image_path=str(path), image_name=path.name, model_version=version,
                        image_sha256=digest, **extract_metadata_from_path(path))
            records[path.name] = item
            pending += 1
            if item.get("success"):
                _summary(item)
            else:
                print("Failed:", item.get("error"))
            # Bound checkpoint write amplification on long runs.
            if pending >= 10 or not output_file.exists():
                _save_results(output_file, list(records.values()))
                pending = 0
    finally:
        if pending:
            _save_results(output_file, list(records.values()))

    results = [records[p.name] for p in image_files]
    success_count = sum(bool(item.get("success")) for item in results)
    fail_count = total_images - success_count
    domain_stats = {}
    overall_description_complete = 0
    overall_description_incomplete = 0

    for result in results:
        domain = result.get('domain', 'unknown')
        if domain not in domain_stats:
            domain_stats[domain] = {'total': 0, 'success': 0, 'failed': 0}

        domain_stats[domain]['total'] += 1
        if result.get('success', False):
            domain_stats[domain]['success'] += 1

            # 检查overall_description是否完整（是否被截断）
            try:
                desc = json.loads(result['description'])
                if 'overall_description' in desc and desc['overall_description']:
                    overall_description_complete += 1
                else:
                    overall_description_incomplete += 1
                    print(f"[警告] {result['image_name']} - overall_description缺失或为空")
            except:
                overall_description_incomplete += 1
        else:
            domain_stats[domain]['failed'] += 1

    # 打印领域统计
    print(f"\n按领域统计:")
    print(f"{'领域':<25} {'总数':>8} {'成功':>8} {'失败':>8} {'成功率':>10}")
    print("-" * 70)
    for domain in sorted(domain_stats.keys()):
        stats = domain_stats[domain]
        success_rate = stats['success'] / stats['total'] * 100 if stats['total'] > 0 else 0
        print(f"{domain:<25} {stats['total']:>8} {stats['success']:>8} {stats['failed']:>8} {success_rate:>9.1f}%")

    # 打印overall_description统计
    print(f"\noverall_description完整性检查:")
    print(f"  完整: {overall_description_complete}")
    print(f"  不完整/缺失: {overall_description_incomplete}")
    if overall_description_incomplete > 0:
        print(f"  [提示] 如果不完整率较高，可能需要增加max_new_tokens参数")

    # 打印总体统计信息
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

    print("=" * 80)
    print(" " * 25 + f"FlowChart识别系统")
    print("=" * 80)
    print(f"模型版本: {args.version.upper()}")
    print(f"功能: 识别流程图中的节点和有向边")
    print(f"输出: 英文JSON格式结果")
    print("=" * 80 + "\n")

    try:
        # 单图识别模式
        if args.single:
            result = recognize_single_flowchart(args.single, args.version, args.streaming)

            # 保存结果
            path_cfg = get_path_config()
            output_dir = path_cfg.FLOWCHART_RECOGNITION_DIR
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = Path(args.output) if args.output else output_dir / f"single_flowchart_{timestamp}.json"
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            print(f"结果已保存至: {output_file}")

        # 批量识别模式
        else:
            # 确定输入路径
            if args.input:
                image_folder = args.input
            else:
                # 使用配置中的默认测试目录
                path_cfg = get_path_config()
                image_folder = path_cfg.FLOWCHART_IMAGES_DIR
                print(f"[提示] 使用默认输入目录: {image_folder}")
                print(f"[提示] 可使用 --input 参数指定其他目录\n")

            # 批量识别
            results = batch_recognize_flowchart(
                image_folder=image_folder,
                version=args.version,
                output_file=args.output,
                streaming=args.streaming,
                resume=args.resume
            )

            # 展示部分结果示例
            if results and results[0].get('success', False):
                print("\n" + "="*80)
                print("结果示例（第一张图片）")
                print("="*80)
                first_result = results[0]
                # 只显示关键字段
                sample = {
                    'image_name': first_result.get('image_name'),
                    'model_version': first_result.get('model_version'),
                    'success': first_result.get('success'),
                    'description_preview': first_result.get('description', '')[:200] + "..."
                }
                print(json.dumps(sample, ensure_ascii=False, indent=2))
                print("="*80)

        print("\n所有识别任务完成")

    except Exception as e:
        print(f"\n程序执行失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()