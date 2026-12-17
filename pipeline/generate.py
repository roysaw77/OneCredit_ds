"""Generate one supplier due-diligence summary with NVIDIA NIM."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from dotenv import load_dotenv
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
COMPANIES = ROOT / "data" / "companies.jsonl"
SUMMARIES = ROOT / "summaries"
PROMPT_DIR = ROOT / "prompts"
FEW_SHOT_PROMPT = PROMPT_DIR / "v2.json"
NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

BASELINE_PROMPT = (PROMPT_DIR / "baseline.txt").read_text(encoding="utf-8")

V2_PROMPT = json.loads(FEW_SHOT_PROMPT.read_text(encoding="utf-8"))["system_prompt"]

PROMPTS = {"baseline": BASELINE_PROMPT, "v2": V2_PROMPT}


def load_few_shot_examples() -> list[dict]:
    return json.loads(FEW_SHOT_PROMPT.read_text(encoding="utf-8"))["examples"]


def read_company(registration_number: str) -> str:
    with COMPANIES.open(encoding="utf-8") as source:
        for line in source:
            if line.strip() and json.loads(line)["registrationNumber"] == registration_number:
                return line.strip()
    raise ValueError(f"Company {registration_number} does not exist in {COMPANIES.name}.")


def generate_summary(company_record: str, api_key: str, model: str, system_prompt: str = BASELINE_PROMPT) -> str:
    messages = [{"role": "system", "content": system_prompt}]
    if system_prompt == V2_PROMPT:
        for example in load_few_shot_examples():
            messages.append({"role": "user", "content": json.dumps(example["record"], ensure_ascii=False)})
            messages.append({"role": "assistant", "content": example["summary"]})
    messages.append({"role": "user", "content": company_record})
    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": 0.2,
        "max_tokens": 4096,
    }
    if model == "nvidia/nemotron-3.5-super-vl-120b-a12b":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return request_completion(payload, api_key)


def request_completion(payload: dict[str, object], api_key: str) -> str:
    try:
        response = httpx.post(
            NIM_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=90,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise RuntimeError(f"NVIDIA NIM returned HTTP {error.response.status_code} for model {payload['model']}.") from None
    except httpx.RequestError as error:
        raise RuntimeError(f"NVIDIA NIM connection failed ({type(error).__name__}).") from None

    try:
        choice = response.json()["choices"][0]
        finish_reason = choice["finish_reason"]
        content = choice["message"]["content"]
    except ValueError, KeyError, IndexError, TypeError:
        raise RuntimeError("NVIDIA NIM returned an unexpected response format.") from None
    if finish_reason == "length":
        raise RuntimeError("NVIDIA NIM reached the output token limit before completing the summary.")
    if finish_reason != "stop" or not isinstance(content, str) or not content.strip():
        raise RuntimeError("NVIDIA NIM did not return a complete, nonempty summary.")
    return content.strip()


def save_summary(registration_number: str, summary: str, output: Path) -> None:
    with FileLock(str(output.with_suffix(".jsonl.lock")), timeout=10):
        lines = output.read_text(encoding="utf-8").splitlines() if output.exists() else []
        rows = {json.loads(line)["registrationNumber"]: line for line in lines if line.strip()}
        rows[registration_number] = json.dumps(
            {"registrationNumber": registration_number, "summary": summary}, ensure_ascii=False
        )

        write_text_atomically(output, "\n".join(rows.values()) + "\n")


def write_text_atomically(output: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete_on_close=False) as pending:
        pending.write(text)
        pending.close()
        Path(pending.name).replace(output)


def load_nvidia_settings() -> tuple[str, str]:
    load_dotenv(ROOT / ".env", encoding="utf-8-sig")
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    model = os.getenv("NVIDIA_MODEL", "").strip()
    missing = [name for name, value in (("NVIDIA_API_KEY", api_key), ("NVIDIA_MODEL", model)) if not value]
    if missing:
        raise ValueError(f"Set {', '.join(missing)} in {ROOT / '.env'}.")
    return api_key, model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration_number", help="Company registration number, e.g. SYN-000286")
    parser.add_argument("--version", choices=tuple(PROMPTS), default="baseline", help="Prompt and output version")
    args = parser.parse_args()
    registration_number = args.registration_number.strip().upper()
    output = SUMMARIES / f"{args.version}.jsonl"

    try:
        api_key, model = load_nvidia_settings()
    except ValueError as error:
        parser.error(str(error))

    try:
        record = read_company(registration_number)
        summary = generate_summary(record, api_key, model, PROMPTS[args.version])
        save_summary(registration_number, summary, output)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        print(f"Could not generate a summary: {error}", file=sys.stderr)
        return 1

    print(f"Saved summary for {registration_number} to {output.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
