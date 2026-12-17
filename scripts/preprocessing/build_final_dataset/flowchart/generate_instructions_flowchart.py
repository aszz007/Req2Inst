"""Reference instruction generation script for the FlowChart modality.

Preserves the reference-generation prompt, all 10 domain few-shot examples
(using the canonical 5-field swimlane FlowChart JSON schema: system_boundary,
actors, nodes, edges, overall_description), and three-part instruction
normalization used to construct the 1,500 FlowChart reference instructions.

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


def _make_example_json(
    boundary: str,
    actors: list[str],
    primary_actor: str,
    primary_action: str,
    required_steps: list[tuple[str, str]],
    optional_steps: list[tuple[str, str]],
    overall_description: str,
) -> str:
    nodes = [
        {"id": "N0", "type": "start", "actor": primary_actor, "label": "Start", "kind": "primary", "is_ref": False},
        {"id": "N1", "type": "action", "actor": primary_actor, "label": primary_action, "kind": "primary", "is_ref": False},
    ]
    edges = [{"from": "N0", "to": "N1", "type": "sequence"}]
    prev_id = "N1"
    prev_actor = primary_actor

    for act_actor, step_label in required_steps:
        nid = f"N{len(nodes)}"
        nodes.append({"id": nid, "type": "action", "actor": act_actor, "label": step_label, "kind": "required", "is_ref": False})
        edges.append({"from": prev_id, "to": nid, "type": "sequence" if prev_actor == act_actor else "handoff"})
        prev_id, prev_actor = nid, act_actor

    pending = [(prev_id, prev_actor, None)]
    for opt_actor, opt_label in optional_steps:
        dec_id = f"N{len(nodes)}"
        nodes.append({"id": dec_id, "type": "decision", "actor": opt_actor, "label": f"{opt_label} needed?", "kind": "primary", "is_ref": False})
        for src, src_actor, cond in pending:
            edge = {"from": src, "to": dec_id}
            if cond is not None:
                edge.update(condition=cond, type="branch")
            else:
                edge["type"] = "sequence" if src_actor == opt_actor else "handoff"
            edges.append(edge)
        opt_id = f"N{len(nodes)}"
        nodes.append({"id": opt_id, "type": "action", "actor": opt_actor, "label": opt_label, "kind": "optional", "is_ref": False})
        edges.append({"from": dec_id, "to": opt_id, "condition": "yes", "type": "branch"})
        pending = [(opt_id, opt_actor, None), (dec_id, opt_actor, "no")]

    end_id = f"N{len(nodes)}"
    end_actor = pending[0][1]
    nodes.append({"id": end_id, "type": "end", "actor": end_actor, "label": "End", "kind": "primary", "is_ref": False})
    for src, src_actor, cond in pending:
        edge = {"from": src, "to": end_id}
        if cond is not None:
            edge.update(condition=cond, type="branch")
        else:
            edge["type"] = "sequence" if src_actor == end_actor else "handoff"
        edges.append(edge)

    payload = {
        "system_boundary": {"name": boundary, "is_present": True},
        "actors": [{"name": a, "role_status": "active"} for a in actors],
        "nodes": nodes,
        "edges": edges,
        "overall_description": overall_description,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


DOMAIN_EXAMPLES = {
    "ecommerce": {
        "json": _make_example_json(
            "Order Placement",
            ["Customer", "Inventory System", "Payment Gateway"],
            "Customer",
            "Place Order",
            [("Inventory System", "Verify Stock"), ("Payment Gateway", "Process Payment")],
            [("Customer", "Send Confirmation")],
            "E-commerce order placement workflow with mandatory stock verification and payment processing, plus optional email confirmation.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Place Order" workflow across Customer, Inventory System, and Payment Gateway, ensuring mandatory stock verification and payment processing steps are completed.\n'
            'Emphasis & Caution: Execute "Verify Stock" and "Process Payment" as required steps before finalizing the order; treat "Send Confirmation" as a conditional optional branch upon order completion.\n'
            "Things to Avoid: Do not skip required workflow steps or alter cross-actor handoff order; do not implement visual diagram styling."
        ),
    },
    "authentication": {
        "json": _make_example_json(
            "User Authentication",
            ["User", "OAuth Provider", "Email Service"],
            "User",
            "Login",
            [("OAuth Provider", "Validate Credentials"), ("OAuth Provider", "Generate Token")],
            [("Email Service", "Send Verification Email")],
            "User authentication workflow with mandatory credential validation and token generation, plus optional email verification for new devices.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Login" authentication workflow across User, OAuth Provider, and Email Service with mandatory credential validation and token generation.\n'
            'Emphasis & Caution: Enforce "Validate Credentials" and "Generate Token" as required sequential steps during login; trigger "Send Verification Email" conditionally when authenticating from a new device.\n'
            "Things to Avoid: Do not bypass credential validation or invent transitions for unlinked roles."
        ),
    },
    "content_management": {
        "json": _make_example_json(
            "Editorial Publishing",
            ["Author", "Editor", "Publisher"],
            "Author",
            "Create Article",
            [("Author", "Submit for Review"), ("Editor", "Approve Content")],
            [("Publisher", "Publish")],
            "Content management workflow where authors create articles with mandatory review submission and editorial approval, plus optional immediate publishing.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Create Article" editorial workflow across Author, Editor, and Publisher with mandatory review submission and content approval.\n'
            'Emphasis & Caution: Enforce "Submit for Review" and "Approve Content" as required prerequisites; handle "Publish" as an optional conditional branch when immediate publishing is selected.\n'
            "Things to Avoid: Do not allow direct publication without editorial approval or omit actor handoffs."
        ),
    },
    "social_interaction": {
        "json": _make_example_json(
            "Post Creation",
            ["User", "Follower", "Notification Service"],
            "User",
            "Create Post",
            [("User", "Validate Content")],
            [("Notification Service", "Notify Followers"), ("User", "Generate Thumbnail")],
            "Social media post creation workflow with mandatory content validation and optional follower notifications and thumbnail generation.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Create Post" workflow across User, Follower, and Notification Service with mandatory content validation.\n'
            'Emphasis & Caution: Execute "Validate Content" as a required step before publication; trigger "Notify Followers" and "Generate Thumbnail" only on their conditional yes branches.\n'
            "Things to Avoid: Do not publish unvalidated content or treat optional branches as mandatory."
        ),
    },
    "customer_service": {
        "json": _make_example_json(
            "Support Ticketing",
            ["Customer", "Support Agent", "Ticketing System"],
            "Customer",
            "Create Ticket",
            [("Ticketing System", "Assign Category"), ("Ticketing System", "Set Priority")],
            [("Support Agent", "Escalate Issue")],
            "Customer support ticket workflow with mandatory categorization and priority setting, plus optional escalation for complex issues.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Create Ticket" support workflow across Customer, Ticketing System, and Support Agent with mandatory category assignment and priority setting.\n'
            'Emphasis & Caution: Enforce "Assign Category" and "Set Priority" as required steps during ticket intake; execute "Escalate Issue" conditionally when escalation criteria are met.\n'
            "Things to Avoid: Do not leave incoming tickets uncategorized or omit the escalation decision branch."
        ),
    },
    "data_analysis": {
        "json": _make_example_json(
            "Analytics Pipeline",
            ["Analyst", "Data Warehouse", "Reporting Engine"],
            "Analyst",
            "Run Analysis",
            [("Data Warehouse", "Fetch Data"), ("Reporting Engine", "Generate Report")],
            [("Reporting Engine", "Export to CSV")],
            "Data analysis workflow with mandatory data fetching and report generation, plus optional CSV export.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Run Analysis" pipeline across Analyst, Data Warehouse, and Reporting Engine with mandatory data fetching and report generation.\n'
            'Emphasis & Caution: Enforce "Fetch Data" and "Generate Report" as required steps before finishing; treat "Export to CSV" as an optional conditional branch requested by the analyst.\n'
            "Things to Avoid: Do not generate reports before fetching warehouse data or alter actor responsibilities."
        ),
    },
    "permission_management": {
        "json": _make_example_json(
            "Role Assignment",
            ["Admin", "User", "Audit System"],
            "Admin",
            "Assign Role",
            [("Admin", "Validate Permissions"), ("Admin", "Update Access Rights")],
            [("Audit System", "Log Changes")],
            "Permission management workflow with mandatory permission validation and access rights updates, plus optional audit logging.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Assign Role" permission workflow across Admin, User, and Audit System with mandatory permission validation and access updates.\n'
            'Emphasis & Caution: Enforce "Validate Permissions" and "Update Access Rights" as required steps during role assignment; execute "Log Changes" conditionally when audit logging is enabled.\n'
            "Things to Avoid: Do not modify access rights without permission validation or omit audit handoff conditions."
        ),
    },
    "notification_system": {
        "json": _make_example_json(
            "Notification Dispatch",
            ["System", "User", "Email Service", "SMS Gateway"],
            "System",
            "Send Notification",
            [("System", "Check Preferences")],
            [("Email Service", "Send Email"), ("SMS Gateway", "Send SMS")],
            "Notification dispatch workflow with mandatory preference checking and optional email or SMS delivery.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Send Notification" workflow across System, User, Email Service, and SMS Gateway with mandatory preference checking.\n'
            'Emphasis & Caution: Execute "Check Preferences" as a required step before dispatch; route to "Send Email" and "Send SMS" conditionally based on user notification settings.\n'
            "Things to Avoid: Do not dispatch messages before checking user preferences or merge independent conditional branches."
        ),
    },
    "file_management": {
        "json": _make_example_json(
            "File Upload",
            ["User", "Virus Scanner", "Storage System"],
            "User",
            "Upload File",
            [("Virus Scanner", "Scan for Viruses"), ("Storage System", "Store File")],
            [("Storage System", "Generate Preview")],
            "File upload workflow with mandatory virus scanning and storage, plus optional preview generation for supported formats.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Upload File" workflow across User, Virus Scanner, and Storage System with mandatory virus scanning and file storage.\n'
            'Emphasis & Caution: Enforce "Scan for Viruses" and "Store File" as required sequential steps during upload; execute "Generate Preview" conditionally for supported media formats.\n'
            "Things to Avoid: Do not store unscanned files or skip the handoff to the Virus Scanner lane."
        ),
    },
    "booking_system": {
        "json": _make_example_json(
            "Appointment Booking",
            ["Customer", "Calendar System", "Payment Gateway"],
            "Customer",
            "Book Appointment",
            [("Calendar System", "Check Availability"), ("Payment Gateway", "Process Payment")],
            [("Calendar System", "Send Reminder")],
            "Appointment booking workflow with mandatory availability checking and payment processing, plus optional reminder notifications.",
        ),
        "instruction": (
            'Definition: In this task, implement the "Book Appointment" workflow across Customer, Calendar System, and Payment Gateway with mandatory availability checking and payment processing.\n'
            'Emphasis & Caution: Enforce "Check Availability" and "Process Payment" as required prerequisites during booking; trigger "Send Reminder" conditionally when reminder notifications are enabled.\n'
            "Things to Avoid: Do not confirm bookings without checking slot availability and completing payment."
        ),
    },
}

SYSTEM_PROMPT = (
    "You are a software architecture and crowdsourcing task design expert. Based on the input FlowChart structured data (JSON format), "
    "write an English task instruction for crowdsourcing workers.\n\n"
    "Core Principles:\n"
    "1. Data-Driven: Actor names, action labels, and decision conditions in the instruction must strictly reference the original names "
    "from the FlowChart JSON. Do not omit, abbreviate, or rewrite.\n"
    "2. Logic Priority, Visuals Secondary: Focus on workflow order, role handoffs, mandatory steps, and conditional branches defined by "
    "nodes and edges rather than visual diagram styling.\n"
    "3. Workflow Semantics Translation:\n"
    "   - kind=\"required\" -> Translate to \"Mandatory step\" or \"Required prerequisite\"\n"
    "   - kind=\"optional\" / decision branches (yes/no) -> Translate to \"Conditional flow\" or \"Optional\"\n"
    "   - sequence / handoff edges -> Translate to ordered execution and cross-role collaboration\n"
    "4. Structured Format: Strictly follow the three-part format defined below.\n\n"
    "Output Format Requirements:\n"
    "- Definition: Use a clear imperative sentence to describe the core workflow objective, participating roles, and primary steps. "
    "Must start with \"In this task,\".\n"
    "- Emphasis & Caution: Highlight mandatory steps (required), cross-actor handoffs, and conditional branches (optional/decision). "
    "Use \"-\" if none.\n"
    "- Things to Avoid: List prohibited operations (e.g., skipping required steps, inventing links for unlinked roles, or implementing "
    "visual diagram styling). Use \"-\" if nothing specific.\n\n"
    "CRITICAL RULES:\n"
    "- Each section must be on a separate line\n"
    "- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)\n"
    "- Definition must start with \"In this task,\" and explicitly reference participating actors and key actions from the FlowChart JSON\n"
    "- Preserve sequential order, required prerequisites, and optional branch conditions\n"
    "- Keep all sections concise\n"
    "- Output ONLY these three lines, nothing else\n\n"
    "Reference Example:\n"
    "{example}\n\n"
    "Please generate instructions for the following {count} FlowChart(s). Strictly follow the format below and do not add extra explanations:\n\n"
    "{flowchart_data}\n\n"
    "Output format (3 lines only):\n\n"
    "Definition: ...\n"
    "Emphasis & Caution: ...\n"
    "Things to Avoid: ...\n"
)

KNOWN_DOMAINS = sorted(DOMAIN_EXAMPLES.keys(), key=len, reverse=True)


def extract_domain_from_header(header: str) -> str:
    lower = header.lower()
    for domain in KNOWN_DOMAINS:
        if domain in lower:
            return domain
    return "authentication"


def clean_flowchart_json(json_str: str) -> str:
    """Normalize FlowChart JSON while removing any layout-only `position` attributes."""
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
        prompt = build_flowchart_reference_prompt(row.get("Header", ""), row["Description"])
        if args.dry_run:
            print(f"=== DRY RUN row {idx} (Header={row.get('Header')}) ===")
            print(prompt)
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
