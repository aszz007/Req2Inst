import subprocess
import sys
import argparse
import os

os.environ['PYTHONIOENCODING'] = 'utf-8'

if sys.platform == 'win32':
    try:
        subprocess.run(['chcp', '65001'], shell=True, capture_output=True)
    except:
        pass

ENV_MAP = {
    'text': 'qwen_text',
    'image_qwen2.5': 'qwen_vision25',
    'image_qwen3': 'qwen_vision3',
    'flowchart_qwen2.5': 'qwen_vision25',
    'flowchart_qwen3': 'qwen_vision3',
}


def run_in_env(env_name: str, script_path: str, args: list = None):
    qwen_version = None
    if 'qwen3' in env_name or env_name == 'qwen_vision3':
        qwen_version = 'qwen3'
    elif 'qwen2.5' in env_name or 'qwen25' in env_name or env_name == 'qwen_vision25':
        qwen_version = 'qwen2.5'

    if args is None:
        args = []

    if qwen_version and '--version' not in args:
        args = args + ['--version', qwen_version]

    cmd = [
        'conda', 'run',
        '-n', env_name,
        '--no-capture-output',
        'python', script_path
    ]

    if args:
        cmd.extend(args)

    print(f"运行环境: {env_name}")
    if qwen_version:
        print(f"Qwen版本: {qwen_version}")
    print(f"脚本: {script_path}")
    print(f"参数: {' '.join(args) if args else '无'}")
    print("-" * 60)

    env = os.environ.copy()
    if qwen_version:
        env['QWEN_VISION_VERSION'] = qwen_version

    result = subprocess.run(cmd, env=env)

    return result.returncode


def main():
    args = sys.argv[1:]

    env_name = None
    script_path = None
    script_args = []

    i = 0
    while i < len(args):
        if args[i] == '--env' and i + 1 < len(args):
            env_key = args[i + 1]
            if env_key not in ENV_MAP:
                print(f"错误: 无效的环境类型 '{env_key}'")
                print(f"可用选项: {', '.join(ENV_MAP.keys())}")
                sys.exit(1)
            env_name = ENV_MAP[env_key]
            i += 2
        elif args[i] == '--script' and i + 1 < len(args):
            script_path = args[i + 1]
            i += 2
            script_args = args[i:]
            break
        else:
            i += 1

    if not env_name or not script_path:
        print("使用方法: python scripts/run_with_env.py --env <环境类型> --script <脚本路径> [脚本参数...]")
        print(f"\n可用环境类型: {', '.join(ENV_MAP.keys())}")
        print("\n示例:")
        print(
            "  python scripts/run_with_env.py --env flowchart_qwen3 --script scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py --single data/test.png --streaming")
        sys.exit(1)

    exit_code = run_in_env(env_name, script_path, script_args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
