"""Reference instruction generation script for the FlowChart modality.

Preserves the exact reference-generation prompt, all 10 domain few-shot examples,
JSON position-field cleaning, and three-part instruction normalization used to
construct the 1,500 FlowChart reference instructions.

Transport uses standard OpenAI-compatible API credentials via environment
variables (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`). Use `--dry-run` to
inspect rendered prompts without making API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocessing.build_final_dataset.api_client import DEFAULT_MODEL, call_chat_completion

DEFAULT_INPUT_CSV = REPO_ROOT / "data" / "interim" / "flowchart" / "flowchart_interim.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "data" / "dataset" / "flowchart" / "flowchart_dataset.csv"

DOMAIN_EXAMPLES = {
    "ecommerce": {
        "json": "{\n  \"actors\": [{\"name\": \"Customer\"}, {\"name\": \"Payment Gateway\"}, {\"name\": \"Inventory System\"}],\n  \"use_cases\": [\n    {\"name\": \"Place Order\", \"description\": \"Customer places an order\"},\n    {\"name\": \"Verify Stock\", \"description\": \"Check product availability\"},\n    {\"name\": \"Process Payment\", \"description\": \"Handle payment transaction\"},\n    {\"name\": \"Send Confirmation\", \"description\": \"Email order confirmation\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"Customer\", \"to\": \"Place Order\"},\n    {\"type\": \"include\", \"from\": \"Place Order\", \"to\": \"Verify Stock\"},\n    {\"type\": \"include\", \"from\": \"Place Order\", \"to\": \"Process Payment\"},\n    {\"type\": \"extend\", \"from\": \"Place Order\", \"to\": \"Send Confirmation\"}\n  ],\n  \"overall_description\": \"E-commerce order placement system with mandatory stock verification and payment processing, plus optional email confirmation.\"\n}",
        "instruction": "Definition: In this task, implement the \"Place Order\" workflow where Customer interacts with the system, ensuring mandatory stock verification and payment processing steps are completed.\nEmphasis & Caution: You MUST execute \"Verify Stock\" and \"Process Payment\" as required prerequisites (include relationships) before finalizing the order. \"Send Confirmation\" is a conditional extension that triggers upon successful order completion.\nThings to Avoid: Do not use actor position metadata to determine business logic or workflow sequence. Do not implement UI layout based on position values."
    },
    "authentication": {
        "json": "{\n  \"actors\": [{\"name\": \"User\"}, {\"name\": \"OAuth Provider\"}, {\"name\": \"Email Service\"}],\n  \"use_cases\": [\n    {\"name\": \"Login\", \"description\": \"User authentication\"},\n    {\"name\": \"Validate Credentials\", \"description\": \"Verify username and password\"},\n    {\"name\": \"Generate Token\", \"description\": \"Create session token\"},\n    {\"name\": \"Send Verification Email\", \"description\": \"Email verification for new devices\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"User\", \"to\": \"Login\"},\n    {\"type\": \"include\", \"from\": \"Login\", \"to\": \"Validate Credentials\"},\n    {\"type\": \"include\", \"from\": \"Login\", \"to\": \"Generate Token\"},\n    {\"type\": \"extend\", \"from\": \"Login\", \"to\": \"Send Verification Email\"}\n  ],\n  \"overall_description\": \"User authentication system with mandatory credential validation and token generation, plus optional email verification for new devices.\"\n}",
        "instruction": "Definition: In this task, implement the \"Login\" authentication workflow where User interacts with the system, ensuring mandatory credential validation and token generation.\nEmphasis & Caution: You MUST enforce \"Validate Credentials\" and \"Generate Token\" as required steps (include relationships) that execute automatically during login. \"Send Verification Email\" is a conditional extension triggered when login occurs from a new device.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "content_management": {
        "json": "{\n  \"actors\": [{\"name\": \"Author\"}, {\"name\": \"Editor\"}, {\"name\": \"Publisher\"}],\n  \"use_cases\": [\n    {\"name\": \"Create Article\", \"description\": \"Author creates content\"},\n    {\"name\": \"Submit for Review\", \"description\": \"Submit to editorial queue\"},\n    {\"name\": \"Approve Content\", \"description\": \"Editor approves article\"},\n    {\"name\": \"Publish\", \"description\": \"Make content live\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"Author\", \"to\": \"Create Article\"},\n    {\"type\": \"include\", \"from\": \"Create Article\", \"to\": \"Submit for Review\"},\n    {\"type\": \"association\", \"from\": \"Editor\", \"to\": \"Approve Content\"},\n    {\"type\": \"extend\", \"from\": \"Approve Content\", \"to\": \"Publish\"}\n  ],\n  \"overall_description\": \"Content management system where authors create articles with mandatory review submission, editors approve, and optional immediate publishing.\"\n}",
        "instruction": "Definition: In this task, implement the \"Create Article\" workflow where Author creates content with mandatory review submission, and the \"Approve Content\" process where Editor reviews articles with optional publishing.\nEmphasis & Caution: You MUST enforce \"Submit for Review\" as a required step (include relationship) that executes automatically after article creation. \"Publish\" is a conditional extension of approval that triggers when immediate publishing is selected.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "social_interaction": {
        "json": "{\n  \"actors\": [{\"name\": \"User\"}, {\"name\": \"Follower\"}, {\"name\": \"Notification Service\"}],\n  \"use_cases\": [\n    {\"name\": \"Create Post\", \"description\": \"User creates a post\"},\n    {\"name\": \"Validate Content\", \"description\": \"Check for prohibited content\"},\n    {\"name\": \"Notify Followers\", \"description\": \"Send notifications to followers\"},\n    {\"name\": \"Generate Thumbnail\", \"description\": \"Create image preview\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"User\", \"to\": \"Create Post\"},\n    {\"type\": \"include\", \"from\": \"Create Post\", \"to\": \"Validate Content\"},\n    {\"type\": \"extend\", \"from\": \"Create Post\", \"to\": \"Notify Followers\"},\n    {\"type\": \"extend\", \"from\": \"Create Post\", \"to\": \"Generate Thumbnail\"}\n  ],\n  \"overall_description\": \"Social media post creation system with mandatory content validation and optional follower notifications and thumbnail generation.\"\n}",
        "instruction": "Definition: In this task, implement the \"Create Post\" workflow where User creates social media content with mandatory content validation.\nEmphasis & Caution: You MUST enforce \"Validate Content\" as a required step (include relationship) that executes before post publication. \"Notify Followers\" and \"Generate Thumbnail\" are conditional extensions that trigger based on user preferences or content type.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "customer_service": {
        "json": "{\n  \"actors\": [{\"name\": \"Customer\"}, {\"name\": \"Support Agent\"}, {\"name\": \"Ticketing System\"}],\n  \"use_cases\": [\n    {\"name\": \"Create Ticket\", \"description\": \"Customer creates support ticket\"},\n    {\"name\": \"Assign Category\", \"description\": \"Categorize the issue\"},\n    {\"name\": \"Set Priority\", \"description\": \"Determine urgency level\"},\n    {\"name\": \"Escalate Issue\", \"description\": \"Route to senior support\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"Customer\", \"to\": \"Create Ticket\"},\n    {\"type\": \"include\", \"from\": \"Create Ticket\", \"to\": \"Assign Category\"},\n    {\"type\": \"include\", \"from\": \"Create Ticket\", \"to\": \"Set Priority\"},\n    {\"type\": \"extend\", \"from\": \"Create Ticket\", \"to\": \"Escalate Issue\"}\n  ],\n  \"overall_description\": \"Customer support ticket system with mandatory categorization and priority setting, plus optional escalation for complex issues.\"\n}",
        "instruction": "Definition: In this task, implement the \"Create Ticket\" workflow where Customer submits support requests with mandatory category assignment and priority setting.\nEmphasis & Caution: You MUST enforce \"Assign Category\" and \"Set Priority\" as required steps (include relationships) that execute during ticket creation. \"Escalate Issue\" is a conditional extension that triggers when the issue meets escalation criteria.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "data_analysis": {
        "json": "{\n  \"actors\": [{\"name\": \"Analyst\"}, {\"name\": \"Data Warehouse\"}, {\"name\": \"Reporting Engine\"}],\n  \"use_cases\": [\n    {\"name\": \"Run Analysis\", \"description\": \"Execute data analysis\"},\n    {\"name\": \"Fetch Data\", \"description\": \"Retrieve data from warehouse\"},\n    {\"name\": \"Generate Report\", \"description\": \"Create analysis report\"},\n    {\"name\": \"Export to CSV\", \"description\": \"Export results to CSV\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"Analyst\", \"to\": \"Run Analysis\"},\n    {\"type\": \"include\", \"from\": \"Run Analysis\", \"to\": \"Fetch Data\"},\n    {\"type\": \"include\", \"from\": \"Run Analysis\", \"to\": \"Generate Report\"},\n    {\"type\": \"extend\", \"from\": \"Run Analysis\", \"to\": \"Export to CSV\"}\n  ],\n  \"overall_description\": \"Data analysis system with mandatory data fetching and report generation, plus optional CSV export functionality.\"\n}",
        "instruction": "Definition: In this task, implement the \"Run Analysis\" workflow where Analyst executes data analysis with mandatory data fetching and report generation.\nEmphasis & Caution: You MUST enforce \"Fetch Data\" and \"Generate Report\" as required steps (include relationships) that execute during analysis. \"Export to CSV\" is a conditional extension that triggers when the analyst requests data export.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "permission_management": {
        "json": "{\n  \"actors\": [{\"name\": \"Admin\"}, {\"name\": \"User\"}, {\"name\": \"Audit System\"}],\n  \"use_cases\": [\n    {\"name\": \"Assign Role\", \"description\": \"Assign role to user\"},\n    {\"name\": \"Validate Permissions\", \"description\": \"Check role validity\"},\n    {\"name\": \"Update Access Rights\", \"description\": \"Modify user permissions\"},\n    {\"name\": \"Log Changes\", \"description\": \"Record permission changes\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"Admin\", \"to\": \"Assign Role\"},\n    {\"type\": \"include\", \"from\": \"Assign Role\", \"to\": \"Validate Permissions\"},\n    {\"type\": \"include\", \"from\": \"Assign Role\", \"to\": \"Update Access Rights\"},\n    {\"type\": \"extend\", \"from\": \"Assign Role\", \"to\": \"Log Changes\"}\n  ],\n  \"overall_description\": \"Permission management system with mandatory permission validation and access rights updates, plus optional audit logging.\"\n}",
        "instruction": "Definition: In this task, implement the \"Assign Role\" workflow where Admin assigns roles to users with mandatory permission validation and access rights updates.\nEmphasis & Caution: You MUST enforce \"Validate Permissions\" and \"Update Access Rights\" as required steps (include relationships) that execute during role assignment. \"Log Changes\" is a conditional extension that triggers when audit logging is enabled.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "notification_system": {
        "json": "{\n  \"actors\": [{\"name\": \"System\"}, {\"name\": \"User\"}, {\"name\": \"Email Service\"}, {\"name\": \"SMS Gateway\"}],\n  \"use_cases\": [\n    {\"name\": \"Send Notification\", \"description\": \"Trigger notification\"},\n    {\"name\": \"Check Preferences\", \"description\": \"Verify user notification settings\"},\n    {\"name\": \"Send Email\", \"description\": \"Send email notification\"},\n    {\"name\": \"Send SMS\", \"description\": \"Send SMS notification\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"System\", \"to\": \"Send Notification\"},\n    {\"type\": \"include\", \"from\": \"Send Notification\", \"to\": \"Check Preferences\"},\n    {\"type\": \"extend\", \"from\": \"Send Notification\", \"to\": \"Send Email\"},\n    {\"type\": \"extend\", \"from\": \"Send Notification\", \"to\": \"Send SMS\"}\n  ],\n  \"overall_description\": \"Notification system with mandatory preference checking and optional email or SMS delivery based on user settings.\"\n}",
        "instruction": "Definition: In this task, implement the \"Send Notification\" workflow where System triggers notifications with mandatory preference checking.\nEmphasis & Caution: You MUST enforce \"Check Preferences\" as a required step (include relationship) that executes before sending notifications. \"Send Email\" and \"Send SMS\" are conditional extensions that trigger based on user notification preferences.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "file_management": {
        "json": "{\n  \"actors\": [{\"name\": \"User\"}, {\"name\": \"Storage System\"}, {\"name\": \"Virus Scanner\"}],\n  \"use_cases\": [\n    {\"name\": \"Upload File\", \"description\": \"User uploads a file\"},\n    {\"name\": \"Scan for Viruses\", \"description\": \"Check file for malware\"},\n    {\"name\": \"Store File\", \"description\": \"Save file to storage\"},\n    {\"name\": \"Generate Preview\", \"description\": \"Create file thumbnail\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"User\", \"to\": \"Upload File\"},\n    {\"type\": \"include\", \"from\": \"Upload File\", \"to\": \"Scan for Viruses\"},\n    {\"type\": \"include\", \"from\": \"Upload File\", \"to\": \"Store File\"},\n    {\"type\": \"extend\", \"from\": \"Upload File\", \"to\": \"Generate Preview\"}\n  ],\n  \"overall_description\": \"File upload system with mandatory virus scanning and storage, plus optional preview generation for supported file types.\"\n}",
        "instruction": "Definition: In this task, implement the \"Upload File\" workflow where User uploads files with mandatory virus scanning and storage operations.\nEmphasis & Caution: You MUST enforce \"Scan for Viruses\" and \"Store File\" as required steps (include relationships) that execute during file upload. \"Generate Preview\" is a conditional extension that triggers for supported file types (images, documents).\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    },
    "booking_system": {
        "json": "{\n  \"actors\": [{\"name\": \"Customer\"}, {\"name\": \"Calendar System\"}, {\"name\": \"Payment Gateway\"}],\n  \"use_cases\": [\n    {\"name\": \"Book Appointment\", \"description\": \"Customer books a time slot\"},\n    {\"name\": \"Check Availability\", \"description\": \"Verify slot availability\"},\n    {\"name\": \"Process Payment\", \"description\": \"Handle booking payment\"},\n    {\"name\": \"Send Reminder\", \"description\": \"Send appointment reminder\"}\n  ],\n  \"relationships\": [\n    {\"type\": \"association\", \"from\": \"Customer\", \"to\": \"Book Appointment\"},\n    {\"type\": \"include\", \"from\": \"Book Appointment\", \"to\": \"Check Availability\"},\n    {\"type\": \"include\", \"from\": \"Book Appointment\", \"to\": \"Process Payment\"},\n    {\"type\": \"extend\", \"from\": \"Book Appointment\", \"to\": \"Send Reminder\"}\n  ],\n  \"overall_description\": \"Appointment booking system with mandatory availability checking and payment processing, plus optional reminder notifications.\"\n}",
        "instruction": "Definition: In this task, implement the \"Book Appointment\" workflow where Customer books time slots with mandatory availability checking and payment processing.\nEmphasis & Caution: You MUST enforce \"Check Availability\" and \"Process Payment\" as required steps (include relationships) that execute during booking. \"Send Reminder\" is a conditional extension that triggers when reminder notifications are enabled.\nThings to Avoid: Do not use actor position values to determine business logic or workflow sequence. Do not implement UI layout based on position metadata."
    }
}

SYSTEM_PROMPT = "You are a software architecture and crowdsourcing task design expert. Based on the input FlowChart structured data (JSON format), write an English task instruction for crowdsourcing workers.\n\nCore Principles:\n1. Data-Driven: Actor names and Use Case names in the instruction must strictly reference the original names from JSON source data. Do not omit, abbreviate, or rewrite.\n2. Logic Priority, Visuals Secondary: Completely ignore visual layout information like position (e.g., top_left) in input data. Focus on parsing business logic in relationships.\n3. Relationship Semantics Translation:\n   - include -> Translate to \"Mandatory step\" or \"Required prerequisite\"\n   - extend -> Translate to \"Conditional flow\" or \"Optional\"\n   - association -> Translate to \"Interaction\" or \"Access\"\n4. Structured Format: Strictly follow the three-part format defined below.\n\nOutput Format Requirements:\n- Definition: Use a clear imperative sentence to describe the core system objective. Must start with \"In this task,\".\n- Emphasis & Caution: Highlight mandatory flows (include) and conditional extension flows (extend). Use \"-\" if none.\n- Things to Avoid: List prohibited operations (e.g., focusing on node positions, implementing UI styles). Use \"-\" if nothing specific.\n\nCRITICAL RULES:\n- Each section must be on a separate line\n- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)\n- Definition must start with \"In this task,\" and explicitly list actors and use cases from JSON data\n- Translate relationship types (include/extend/association) to business logic terms\n- Keep all sections concise\n- Output ONLY these three lines, nothing else\n\nReference Example:\n{example}\n\nPlease generate instructions for the following {count} FlowChart(s). Strictly follow the format below and do not add extra explanations:\n\n{flowchart_data}\n\nOutput format (3 lines only):\n\nDefinition: ...\nEmphasis & Caution: ...\nThings to Avoid: ...\n"

KNOWN_DOMAINS = sorted(DOMAIN_EXAMPLES.keys(), key=len, reverse=True)


def extract_domain_from_header(header: str) -> str:
    lower = header.lower()
    for domain in KNOWN_DOMAINS:
        if domain in lower:
            return domain
    return "authentication"


def clean_flowchart_json(json_str: str) -> str:
    """Remove layout-only `position` attributes from actors while keeping workflow logic."""
    try:
        data = json.loads(json_str)
        if isinstance(data, dict) and isinstance(data.get("actors"), list):
            for actor in data["actors"]:
                if isinstance(actor, dict) and "position" in actor:
                    del actor["position"]
        return json.dumps(data, ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        return json_str


def build_flowchart_reference_prompt(header: str, description_json: str) -> str:
    domain = extract_domain_from_header(header)
    ex = DOMAIN_EXAMPLES[domain]
    example_text = f"{ex['json']}\n\nOutput Instruction:\n{ex['instruction']}"
    cleaned = clean_flowchart_json(description_json)
    return SYSTEM_PROMPT.format(example=example_text, count=1, flowchart_data=cleaned)


def normalize_three_part_format(text: str) -> str:
    if not text:
        return text
    keywords = ("Definition:", "Emphasis & Caution:", "Things to Avoid:")
    if not all(k in text for k in keywords):
        return text.strip()
    result = text.strip()
    for kw in keywords[1:]:
        result = result.replace(kw, f"\n{kw}")
    lines = [line.strip() for line in result.splitlines() if line.strip()]
    ordered = []
    for kw in keywords:
        matched = next((l for l in lines if l.startswith(kw)), None)
        if matched:
            ordered.append(matched)
    return "\n".join(ordered) if len(ordered) == 3 else result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with args.input_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "Instruction" not in fieldnames:
        fieldnames.append("Instruction")

    target_rows = rows[: args.limit] if args.limit > 0 else rows
    for idx, row in enumerate(target_rows):
        prompt = build_flowchart_reference_prompt(row["Header"], row["Description"])
        if args.dry_run:
            print(f"=== DRY RUN row {idx} (Header={row.get('Header')}) ===")
            print(prompt[:1600])
            return 0
        raw = call_chat_completion(prompt, model=args.model, max_tokens=512)
        row["Instruction"] = normalize_three_part_format(raw)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
