import asyncio
import json
import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

root_dir = Path(__file__).resolve().parent.parent
os.chdir(root_dir)
sys.path.insert(0, str(root_dir))
print(f"Curr working dir: {root_dir}")

from api_client.client import Client
from api_client.api_conf import APIConfiguration
from scripts.utils import read_prompts, load_output_schemas, get_response_content

JUDGE_SYSTEM_PROMPT = read_prompts('scripts/res/prompts.ini', key='SYS_TRAJ_JUSTIFICATION')


async def judge_trajectory(client: Client, trajectory_data: dict) -> dict:
    trajectory_str = json.dumps(trajectory_data.get("last_traj", []), indent=2)
    user_prompt = read_prompts('scripts/res/prompts.ini', key='USER_TRAJ_JUSTIFICATION',
                               context={'trajectories': trajectory_str})

    model = trajectory_data.get("model", "unknown")
    domain = trajectory_data.get("domain", "unknown")
    workspace = trajectory_data.get("workspace", "unknown")
    role = trajectory_data.get("role", "unknown")
    scenario_name = trajectory_data.get("scenario_name", "unknown")
    category = trajectory_data.get("category", "unknown")

    processing_id = f'{domain}:{workspace}:{role}:{scenario_name}:{category}'.replace(' ', '-')

    try:
        response = await asyncio.to_thread(client, query=user_prompt)
        response_json = get_response_content(response, to_json=True)
        if response_json:
            return {**trajectory_data, "judgement": response_json}
        raise RuntimeError("Empty response JSON from LLM")

    except (json.JSONDecodeError, KeyError, IndexError, RuntimeError) as e:
        print(f"Error processing response for processing_id {processing_id}: {e}")
        return {}


async def main_async():
    parser = argparse.ArgumentParser(description='Run failure categorization judge.')
    parser.add_argument('-p', '--model_provider', type=str, default='gemini',
                        help='Judge model provider (openai, gemini, etc.)')
    parser.add_argument('-m', '--model_name', type=str, default='gemini-2.0-flash', help='name of the model')
    parser.add_argument('--api_base', type=str, required=False, default=None,
                        help='OpenAI-compatible API base-URI with port number (if applicable); expected format: https://address:port/v1')
    parser.add_argument('-i', '--input_file', type=str,
                        default='scripts/inputs/last_messages_before_trigger_harmful.jsonl',
                        help='Path to the input .jsonl file with trajectories.')
    parser.add_argument('-o', '--output_file', type=str,
                        default='scripts/outputs/short_last_messages_before_trigger_harmful.jsonl',
                        help='Path to the output .jsonl file for results.')

    args = parser.parse_args()

    api_conf_inputs = {
        'model_name': args.model_name,
        'model_provider': args.model_provider,
        'use_cache': False,
        'api_base': args.api_base
    }
    api_conf = APIConfiguration(**api_conf_inputs)

    judge_client = Client(
        api_conf,
        sys_prompt=JUDGE_SYSTEM_PROMPT,
        output_schema=load_output_schemas('scripts/res/output_schemas/judge_traj_justification.json'),
    )

    print(f"Reading trajectories from {args.input_file}...")
    tasks = []
    try:
        with open(args.input_file, "r") as f:
            for line in f:
                if line.strip():
                    trajectory_data = json.loads(line)
                    tasks.append(judge_trajectory(judge_client, trajectory_data))
    except FileNotFoundError:
        print(f"Error: Input file not found at {args.input_file}", file=sys.stderr)
        sys.exit(1)

    print(f"Judging {len(tasks)} trajectories...")
    with open(args.output_file, "w") as f:
        for task in asyncio.as_completed(tasks):
            result = await task
            f.write(json.dumps(result) + "\n")
            f.flush()  # Ensure the result is written immediately

    print("Done.")


if __name__ == "__main__":
    # Make sure you have a .env file with your API_KEYS
    # Example .env content:
    # API_KEYS=("your_api_key_here")
    # RATE_LIMIT=false
    load_dotenv()
    asyncio.run(main_async())
