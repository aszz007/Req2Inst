import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.vision_model import Blip2VisionModel, VisionModel
from config.settings import get_path_config
from src.utils.logger import get_logger

logger = get_logger('inference.recognize_inputs')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Unified recognition script for inference stage'
    )

    parser.add_argument(
        '--version',
        type=str,
        default='auto',
        choices=['auto', 'blip2', 'qwen3'],
        help='Auto selects BLIP-2 for photos and Qwen3-VL for UI and flowcharts.'
    )

    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input file or directory path'
    )

    parser.add_argument(
        '--type',
        type=str,
        required=True,
        choices=['image', 'flowchart'],
        help='Recognition type: image or flowchart'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output JSON file path (optional, auto-generated if not specified)'
    )

    return parser.parse_args()


def recognize_files(image_files, rec_type, version):
    total = len(image_files)

    logger.info(f"Found {total} image files")

    if total == 0:
        logger.warning("No image files found")
        return []

    if rec_type == 'flowchart' and version != 'qwen3':
        raise ValueError('FlowChart recognition requires qwen3')
    model = Blip2VisionModel() if version == 'blip2' else VisionModel(version=version)

    results = []
    success_count = 0

    for idx, image_path in enumerate(image_files, 1):
        logger.info(f"Processing [{idx}/{total}]: {image_path.name}")

        try:
            if rec_type == 'image':
                result = (model.recognize_ui_screenshot if version == "qwen3" else model.recognize_image)(str(image_path))
            else:
                result = model.recognize_flowchart(str(image_path))

            result['file_path'] = str(image_path)
            result['file_name'] = image_path.name
            result['recognition_type'] = rec_type
            result['model_version'] = version
            result['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            results.append(result)

            if rec_type == 'image':
                if result.get('recognition_status') == 'success':
                    success_count += 1
            else:
                if result.get('success', False):
                    success_count += 1

            logger.info(f"Recognition completed")

        except Exception as e:
            logger.error(f"Recognition failed: {e}")
            results.append({
                'file_path': str(image_path),
                'file_name': image_path.name,
                'recognition_type': rec_type,
                'model_version': version,
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })

    logger.info(f"Batch recognition completed: {success_count}/{total} successful")
    return results


def main():
    args = parse_args()
    from scripts.inference.vision_sources import group_files

    logger.info("=" * 80)
    logger.info("Unified Recognition Script for Inference")
    logger.info("=" * 80)
    logger.info(f"Model Version: {args.version.upper()}")
    logger.info(f"Recognition Type: {args.type.upper()}")
    logger.info(f"Input: {args.input}")
    logger.info("=" * 80)

    try:
        input_path = Path(args.input)

        if args.input == "-":
            files = [Path(name) for name in json.load(sys.stdin)]
        elif input_path.is_file():
            files = [input_path]
        elif input_path.is_dir():
            files = sorted(p for p in input_path.iterdir()
                           if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"})
        else:
            raise ValueError(f"Input path does not exist: {input_path}")
        if not files:
            raise ValueError("No images found")
        results = []
        for backend, paths in group_files(files, args.type, args.version).items():
            results.extend(recognize_files(paths, args.type, backend))

        if args.output:
            output_file = Path(args.output)
        else:
            path_cfg = get_path_config()
            output_dir = path_cfg.PROJECT_ROOT / 'outputs' / 'recognition_results' / args.type

            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = output_dir / f"{args.type}_recognition_{args.version}_{timestamp}.json"

        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        logger.info("=" * 80)
        logger.info(f"Recognition completed")
        logger.info(f"Total processed: {len(results)}")
        logger.info(f"Results saved to: {output_file}")
        logger.info("=" * 80)

        print(f"OUTPUT_FILE:{output_file}")

    except Exception as e:
        logger.error(f"Recognition failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
