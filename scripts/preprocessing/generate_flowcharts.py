#!/usr/bin/env python3
"""Synthesize procedural swimlane FlowCharts from topic vocabularies and public split IDs.

Run with --no-render for sources only. The full set has 30 groups of 75, 60
or 15 diagrams. Only the group assignments and aggregate sizes are fixed.
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[2] / "datasets/splits.csv"
AUX = "System (Auxiliary)"
AUX_GATE = "Perform auxiliary system operations?"

ROLES = {
    "ecommerce": (
        "Guest", "Customer", "Buyer", "Seller",
        "Inventory System", "Payment Gateway", "Warehouse Staff", "Shipping Service",
        "Support Agent", "Marketing Manager", "Admin",
    ),
    "authentication": (
        "Guest", "User", "OAuth Provider", "Email Service",
        "SMS Gateway", "Token Service", "Admin", "System Administrator",
        "Security Manager", "Audit System",
    ),
    "content_management": (
        "Author", "Content Creator", "Editor", "Media Manager",
        "SEO Specialist", "Reviewer", "Moderator", "Publisher",
        "Reader", "Workflow Manager", "Admin",
    ),
    "social_interaction": (
        "User", "Friend", "Follower", "Content Creator",
        "Influencer", "Advertiser", "Notification Service", "Recommendation Engine",
        "Group Admin", "Moderator", "Analytics System",
    ),
    "customer_service": (
        "Customer", "Chatbot", "Support Agent", "Knowledge Base",
        "Ticketing System", "Technical Support", "Escalation Handler", "Supervisor",
        "Manager", "QA Team",
    ),
    "data_analysis": (
        "Data Engineer", "Analyst", "Data Scientist", "BI Specialist",
        "Dashboard Creator", "User", "Report Viewer", "Stakeholder",
        "Manager", "Admin",
    ),
    "permission_management": (
        "User", "Resource Owner", "Manager", "Role Manager",
        "Access Controller", "Admin", "System Administrator", "Security Officer",
        "Compliance Officer", "Auditor",
    ),
    "notification_system": (
        "User", "System", "Service", "Template Engine",
        "Scheduler", "Email Gateway", "SMS Gateway", "Push Server",
        "Admin", "Analytics Service",
    ),
    "file_management": (
        "User", "Collaborator", "Viewer", "Storage Service",
        "Sync Service", "Search Engine", "Virus Scanner", "Media Processor",
        "Backup Service", "Admin",
    ),
    "booking_system": (
        "Guest", "Customer", "Service Provider", "Resource Manager",
        "Calendar Service", "Scheduler", "Payment Gateway", "Notification Service",
        "Admin", "Analytics Service",
    ),
}

ACTIONS = {
    "ecommerce": (
        "Manage Categories", "Bulk Import", "Update Product Info", "Manage Inventory",
        "Update Stock", "Set Pricing", "Create Promotion", "Browse Products",
        "Search Items", "Filter Results", "View Details", "Compare Products",
        "Add to Wishlist", "Share Wishlist", "Shopping Cart", "Add to Cart",
        "Update Quantity", "Save for Later", "Remove from Cart", "Checkout",
        "Apply Coupon", "Calculate Tax", "Payment Processing", "Make Payment",
        "Confirm Order", "Generate Invoice", "Send Notification", "Track Order",
        "Cancel Order", "Return Item", "Report Issue", "Handle Dispute",
        "Process Refund", "Rate Product", "Write Review", "Upload Photos",
        "Export Data",
    ),
    "authentication": (
        "Register", "Send Verification", "Verify Email", "Verify Phone",
        "Confirm Account", "Set Security Questions", "Login", "User Login",
        "Social Login", "Login with OAuth", "Validate Credentials", "Two Factor Auth",
        "Send OTP", "Verify OTP", "Verify Identity", "Authorize App",
        "Generate Token", "Remember Device", "Link Account", "Update Profile",
        "Change Email", "Enable 2FA", "Disable 2FA", "Manage Sessions",
        "Refresh Token", "Track Activity", "Detect Anomaly", "Lock Account",
        "Account Recovery", "Request Reset", "Update Password", "Unlock Account",
        "Unlink Account", "Revoke Token", "Clear Sessions", "Logout",
        "Force Logout",
    ),
    "content_management": (
        "Assign Task", "Set Deadline", "Create Article", "Import Content",
        "Manage Draft", "Upload Media", "Compress Image", "Generate Thumbnail",
        "Optimize File", "Edit Document", "Collaborate", "Add Comment",
        "Track Changes", "Resolve Conflict", "Save Version", "Compare Versions",
        "Rollback Changes", "Restore Version", "Tag Content", "Categorize",
        "Set Metadata", "Add Keywords", "SEO Optimization", "Monitor Progress",
        "Send Reminder", "Submit for Review", "Review Content", "Approve",
        "Reject", "Schedule Publication", "Publish", "Auto-Publish",
        "Flag Inappropriate", "Unpublish", "Export Content", "Bulk Operations",
        "Archive", "Remove Content", "Delete Content",
    ),
    "social_interaction": (
        "Customize Privacy", "Send Request", "Accept Request", "Decline Request",
        "Follow User", "Filter Feed", "Create Group", "Set Rules",
        "Invite Member", "Join Group", "Create Post", "Edit Post",
        "Tag User", "Mention", "Check-in Location", "Post in Group",
        "Share Post", "Repost", "Like Post", "React",
        "Bookmark", "Comment", "Reply", "Report Comment",
        "Create Story", "View Story", "React to Story", "Delete Comment",
        "Unlike", "Hide Post", "Delete Post", "Encrypt Message",
        "Send Message", "Receive Message", "Delete Chat", "Go Live",
        "Stream Video", "Watch Stream", "Send Gift", "Moderate Group",
        "Leave Group", "Unfollow User", "Report User", "Block User",
        "Unblock User", "Mute Notifications",
    ),
    "customer_service": (
        "Search Articles", "View Solution", "Rate Helpfulness", "Create Ticket",
        "Assign Category", "Set Priority", "Add Tags", "Assign Ticket",
        "Chat with Agent", "Send Message", "Upload Attachment", "Request Callback",
        "Schedule Appointment", "Make Call", "Route Call", "Record Call",
        "End Call", "Update Status", "Merge Tickets", "Transfer Ticket",
        "Escalate Issue", "Track History", "View Conversation", "Export Chat",
        "Issue Resolution", "Close Ticket", "Send Follow-up", "Rate Service",
        "Submit Feedback", "Provide Suggestions", "Monitor Performance", "Analyze Metrics",
        "Generate Report",
    ),
    "data_analysis": (
        "Create Dataset", "Import Data", "Validate Data", "Clean Data",
        "Join Tables", "Transform Data", "Manage Access", "Grant Permissions",
        "Select Data", "Apply Filters", "Optimize Query", "Run Query",
        "Save Query", "Schedule Query", "Select Metrics", "Analyze Trends",
        "Detect Anomalies", "Predict Outcomes", "Create Chart", "Embed Chart",
        "Share Visualization", "Customize Widgets", "View Dashboard", "Refresh Data",
        "Share Dashboard", "Set Alerts", "Configure Threshold", "Receive Notification",
        "Generate Report", "Choose Format", "Schedule Export", "Export Report",
        "Export Data", "Batch Export", "Audit Usage", "Archive Data",
    ),
    "permission_management": (
        "Create User", "Update User Info", "Create Group", "Add Member",
        "Create Role", "Edit Role", "Assign Role", "Set Policy",
        "Update Policy", "Enforce Policy", "Access Request", "Request Access",
        "Approve Request", "Deny Request", "Grant Permission", "Assign Resource",
        "Share Resource", "Delegate Authority", "Inherit Permissions", "Override Rule",
        "Set Expiry", "Check Access", "Encrypt Data", "Decrypt Data",
        "Mask Sensitive Info", "Renew Access", "Monitor Activity", "Detect Violation",
        "Alert Admin", "Revoke Permission", "Auto-Revoke", "Remove Resource",
        "Remove Member", "Deactivate User", "Delete Role", "View Audit Log",
        "Export Log", "Generate Report",
    ),
    "notification_system": (
        "Configure Preferences", "Enable Channel", "Manage Subscriptions", "Subscribe Topic",
        "Set Frequency", "Configure Quiet Hours", "Create Template", "Edit Template",
        "Personalize Message", "Add Attachment", "Generate Preview", "Test Notification",
        "A/B Test", "Activate Template", "Apply Rules", "Whitelist",
        "Filter Spam", "Trigger Alert", "Escalate Priority", "Schedule Notification",
        "Reschedule", "Batch Send", "Send Email", "Send SMS",
        "Send Push", "Send In-App", "Send Reminder", "Delivery Tracking",
        "Track Delivery", "Check Status", "Retry Failed", "Cancel Schedule",
        "Unsubscribe", "Block Sender", "Disable Channel", "View History",
        "Export Logs", "Analytics", "Analyze Performance",
    ),
    "file_management": (
        "Create Folder", "Rename Folder", "Move Folder", "Upload File",
        "Auto-Upload", "Security Scan", "Scan Virus", "Quarantine File",
        "Clean File", "Process Media", "Generate Thumbnail", "Extract Text",
        "Tag File", "Search Files", "Filter Results", "Sort Files",
        "View Metadata", "Preview File", "Version Control", "Edit Online",
        "Comment", "Track Changes", "Compare Versions", "Restore Version",
        "Compress File", "Extract Archive", "Convert Format", "Set Permissions",
        "Set Expiry", "Get Link", "Share File", "Download File",
        "Selective Sync", "Sync Files", "Schedule Backup", "Backup Data",
        "Restore Backup", "Revoke Access", "Archive Old Files", "Delete File",
        "Restore File", "Delete Folder", "Free Space", "View Activity",
        "Export Report",
    ),
    "booking_system": (
        "Create Service", "Update Service", "Set Pricing", "Add Rules",
        "Manage Slots", "Set Capacity", "Block Dates", "Open Slots",
        "Search Availability", "View Calendar", "Select Time", "Check Slot",
        "Waitlist Add", "Waitlist Notify", "Make Booking", "Auto-Book",
        "Group Booking", "Multi-Day Reservation", "Recurring Booking", "Apply Discount",
        "Process Payment", "Confirm Booking", "Send Notification", "Receive Confirmation",
        "View Bookings", "Filter List", "Reschedule", "Send Reminder",
        "Automated Reminder", "Update Status", "Late Arrival", "Check-in/out",
        "Check-in", "Check-out", "No-show", "Cancel Booking",
        "Refund Payment", "Follow-up Email", "Rate Service", "Leave Review",
        "Respond to Review", "Track Occupancy", "Forecast Demand", "Optimize Schedule",
        "Generate Report", "Export Data",
    ),
}

STYLE = """skinparam dpi 140
skinparam shadowing false
skinparam backgroundColor white
skinparam ActivityBackgroundColor #F2F4F7
skinparam ActivityBorderColor #536477
skinparam ActivityDiamondBackgroundColor #FFF3C4
skinparam ActivityDiamondBorderColor #947321
skinparam SwimlaneBorderColor #64748B
skinparam SwimlaneBorderThickness 1
skinparam SwimlaneTitleBackgroundColor #E2E8F0
skinparam ArrowColor #475569"""


@dataclass(frozen=True)
class Level:
    per_topic: int
    min_roles: int
    role_counts: tuple
    min_steps: int
    step_counts: tuple
    auxiliary_charts: int
    auxiliary_steps: int
    optional_with_aux: int
    optional_without_aux: int
    co_actions: int
    co_only: int
    unlinked: int
    required: int
    optional: int
    required_refs: int
    optional_refs: int


# Histograms and quotas across the ten topics, not per-image templates.
# Redistribute the six over-limit outliers inside their tier without losing steps.
LEVELS = {
    "simple": Level(75, 1, (383, 367), 5, (184, 155, 213, 198),
                    444, 942, 264, 158, 138, 22, 0, 390, 459, 194, 299),
    "medium": Level(60, 2, (212, 198, 190), 10, (102, 92, 97, 104, 92, 113),
                    447, 1298, 312, 91, 400, 63, 5, 526, 573, 256, 423),
    "complex": Level(15, 3, (34, 33, 47, 36), 18, (13, 18, 27, 14, 21, 22, 20, 15),
                     127, 599, 97, 16, 360, 59, 6, 243, 217, 101, 180),
}

# A short business title, preferred initiating roles, and actions suitable for
# the optional system lane. Keep setup, purchase and termination on the main path.
TOPICS = {
    "ecommerce": ("Order Fulfillment", 3,
                  "Update Stock|Calculate Tax|Payment Processing|Generate Invoice|Send Notification|Export Data"),
    "authentication": ("Account Access", 2,
                       "Send Verification|Send OTP|Generate Token|Refresh Token|Track Activity|Detect Anomaly|Clear Sessions"),
    "content_management": ("Content Publishing", 2,
                           "Compress Image|Generate Thumbnail|Optimize File|Track Changes|SEO Optimization|Send Reminder|Export Content"),
    "social_interaction": ("Community Activity", 4,
                           "Filter Feed|Check-in Location|Hide Post|Encrypt Message|Receive Message|Mute Notifications"),
    "customer_service": ("Customer Support", 2,
                         "Assign Category|Add Tags|Route Call|Record Call|Track History|Export Chat|Monitor Performance|Analyze Metrics|Generate Report"),
    "data_analysis": ("Analysis and Reporting", 3,
                      "Validate Data|Clean Data|Optimize Query|Detect Anomalies|Refresh Data|Receive Notification|Batch Export|Audit Usage|Archive Data"),
    "permission_management": ("Access Management", 2,
                              "Enforce Policy|Check Access|Encrypt Data|Mask Sensitive Info|Monitor Activity|Detect Violation|Alert Admin|Export Log|Generate Report"),
    "notification_system": ("Notification Delivery", 3,
                            "Apply Rules|Filter Spam|Delivery Tracking|Track Delivery|Check Status|Retry Failed|Export Logs|Analytics|Analyze Performance"),
    "file_management": ("File Management", 2,
                        "Security Scan|Scan Virus|Clean File|Generate Thumbnail|Extract Text|Sync Files|Backup Data|Archive Old Files|Free Space|Export Report"),
    "booking_system": ("Booking and Payment", 2,
                       "Check Slot|Waitlist Notify|Send Notification|Automated Reminder|Update Status|Track Occupancy|Forecast Demand|Optimize Schedule|Generate Report|Export Data"),
}

# Pick just one outcome for each of these alternative paths.
ALTERNATIVES = (
    ("Approve", "Reject"), ("Approve Request", "Deny Request"),
    ("Accept Request", "Decline Request"), ("Logout", "Force Logout"),
    ("Check-in", "No-show"), ("Check-out", "No-show"), ("Check-in/out", "No-show"),
    ("Publish", "Reject"), ("Auto-Publish", "Reject"),
    ("Cancel Booking", "Check-in"), ("Cancel Booking", "Check-out"),
    ("Cancel Order", "Return Item"),
)

# A system task placed at the end cannot be a prerequisite of an earlier
# business action. Each chart can represent a partial workflow.
PREREQUISITES = {
    "Calculate Tax": ("Make Payment", "Process Refund"),
    "Payment Processing": ("Make Payment", "Confirm Order", "Process Refund"),
    "Generate Invoice": ("Process Refund",),
    "Send Verification": ("Verify Email", "Verify Phone", "Confirm Account"),
    "Send OTP": ("Verify OTP",),
    "Generate Token": ("Refresh Token", "Revoke Token"),
    "Refresh Token": ("Revoke Token",),
    "Encrypt Message": ("Send Message", "Receive Message"),
    "Route Call": ("Record Call", "End Call"),
    "Record Call": ("End Call",),
    "Validate Data": ("Clean Data", "Transform Data"),
    "Optimize Query": ("Run Query",),
    "Enforce Policy": ("Check Access",),
    "Encrypt Data": ("Decrypt Data",),
    "Track Delivery": ("Check Status", "Retry Failed"),
    "Check Status": ("Retry Failed",),
    "Scan Virus": ("Quarantine File", "Clean File"),
    "Backup Data": ("Restore Backup",),
    "Check Slot": ("Make Booking", "Auto-Book", "Confirm Booking"),
    "Automated Reminder": ("Check-in", "Check-out"),
}


@dataclass
class Step:
    label: str
    lane: str
    co: list = field(default_factory=list)
    kind: str = ""
    refs: list = field(default_factory=list)


@dataclass
class Chart:
    stem: str
    topic: str
    level: str
    group_id: str
    split: str
    lanes: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)


def slots():
    """Use only the public partition table. No images, diagram sources or labels."""
    groups = defaultdict(list)
    with SPLITS.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["domain"] != "flowchart":
                continue
            stem = row["row_id"].removeprefix("flowchart:")
            topic, level, index = stem.rsplit("_", 2)
            if row["row_id"] != "flowchart:" + stem or topic not in TOPICS or level not in LEVELS:
                raise ValueError(f"Invalid slot: {stem}")
            groups[topic, level].append(Chart(stem, topic, level, row["group_id"], row["split"]))
    for topic in TOPICS:
        for level, profile in LEVELS.items():
            group = groups[topic, level]
            expected = {f"{topic}_{level}_{i}" for i in range(profile.per_topic)}
            if len(group) != len(expected) or {c.stem for c in group} != expected:
                raise ValueError(f"Missing or duplicate slots for {topic}/{level}")
            if len({(c.group_id, c.split) for c in group}) != 1:
                raise ValueError(f"Split group: {topic}/{level}")
    return groups


def shuffled_sizes(rng, minimum, counts):
    sizes = [i for i, count in enumerate(counts, minimum) for _ in range(count)]
    rng.shuffle(sizes)
    return sizes


# Inclusive action-index ranges for each role, in ROLES order. The first
# roles initiate a request, while specialists take contiguous later stages.
# Restricting ownership prevents, for example, a guest issuing a refund.
ROLE_RANGES = {
    "ecommerce": [(7, 18), (7, 30), (7, 30), (0, 36), (3, 5), (20, 25),
                  (24, 27), (26, 29), (26, 32), (33, 36), (31, 36)],
    "authentication": [(0, 9), (0, 35), (8, 18), (1, 3), (12, 13), (15, 17),
                       (18, 32), (23, 36), (25, 36), (25, 26)],
    "content_management": [(0, 25), (2, 25), (0, 38), (5, 8), (18, 22), (25, 28),
                           (26, 28), (29, 34), (32, 32), (23, 36), (32, 38)],
    "social_interaction": [(0, 45), (1, 34), (4, 26), (10, 38), (16, 38), (35, 38),
                           (31, 33), (5, 5), (39, 41), (39, 45), (42, 45)],
    "customer_service": [(0, 13), (0, 12), (0, 32), (0, 2), (14, 23),
                         (17, 25), (19, 26), (20, 29), (30, 32), (27, 32)],
    "data_analysis": [(0, 13), (0, 35), (8, 18), (14, 24), (18, 26),
                      (22, 33), (27, 33), (28, 33), (28, 35), (30, 35)],
    "permission_management": [(10, 11), (0, 16), (10, 17), (0, 20), (9, 25),
                              (0, 37), (14, 34), (21, 34), (26, 37), (35, 37)],
    "notification_system": [(0, 5), (0, 38), (6, 31), (6, 13), (19, 21),
                            (22, 22), (23, 23), (24, 25), (26, 38), (35, 38)],
    "file_management": [(0, 44), (12, 31), (13, 17), (18, 42), (32, 33),
                        (13, 16), (5, 8), (9, 11), (34, 36), (37, 44)],
    "booking_system": [(8, 14), (8, 20), (0, 45), (4, 19), (8, 13),
                       (14, 19), (19, 20), (22, 23), (21, 45), (41, 45)],
}


def assign_roles(topic, actions, count, rng):
    """Fit nonempty contiguous segments to ordered roles without revisiting a lane."""
    ranges = ROLE_RANGES[topic]
    ranks = [ACTIONS[topic].index(a) for a in actions]

    @lru_cache(None)
    def place(start, first_role, left):
        if not left:
            return () if start == len(actions) else None
        options = []
        for role in range(first_role, len(ranges) - left + 1):
            low, high = ranges[role]
            for end in range(start + 1, len(actions) - left + 2):
                if not low <= ranks[end - 1] <= high:
                    break
                if left > 1 or end == len(actions):
                    options.append((role, end))
        rng.shuffle(options)
        if start == 0:
            options.sort(key=lambda item: item[0] >= TOPICS[topic][1])
        for role, end in options:
            suffix = place(end, role + 1, left - 1)
            if suffix is not None:
                return (ROLES[topic][role],) * (end - start) + suffix
        return None

    return place(0, 0, count)


def choose_actions(topic, count, reserved, rng):
    excluded = set(reserved)
    for name in reserved:
        excluded.update(PREREQUISITES.get(name, ()))
    pool = [a for a in ACTIONS[topic] if a not in excluded]
    for a, b in ALTERNATIVES:
        if a in pool and b in pool:
            pool.remove(rng.choice((a, b)))
    if len(pool) < count:
        return []
    span = min(len(pool), count + rng.randint(4, 14))
    start = rng.randrange(len(pool) - span + 1)
    return [pool[i] for i in sorted(rng.sample(range(start, start + span), count))]


def fill_lanes(chart, n_roles, n_steps, n_aux, note, rng):
    topic = chart.topic
    roles = ROLES[topic]
    for _ in range(200):
        auxiliary = rng.sample(TOPICS[topic][2].split("|"), n_aux)
        actions = choose_actions(topic, n_steps - n_aux, auxiliary, rng)
        if not actions:
            continue
        owners = assign_roles(topic, actions, n_roles - int(bool(note)), rng)
        if owners:
            unused = [a for a in roles[roles.index(owners[0]) + 1:] if a not in owners]
            if not note or unused:
                break
    else:
        raise ValueError(f"No feasible role assignment for {chart.stem}")
    chart.steps = [Step(name, owner) for name, owner in zip(actions, owners)]
    chart.lanes = list(dict.fromkeys(owners))
    if note:
        extra = rng.choice(unused)
        chart.notes[extra] = note
        chart.lanes = sorted([*chart.lanes, extra], key=roles.index)
        if note == "Co-actor only":
            rng.choice([s for s in chart.steps if roles.index(s.lane) < roles.index(extra)]).co.append(extra)
    if auxiliary:
        chart.lanes.append(AUX)
        for name in sorted(auxiliary, key=ACTIONS[topic].index):
            chart.steps.append(Step(name, AUX))


def add_collaborators(charts, amount, rng):
    candidates = []
    for chart in charts:
        for step in chart.steps:
            if step.lane == AUX or step.co:
                continue
            later = chart.lanes[chart.lanes.index(step.lane) + 1:]
            roles = [a for a in later if a != AUX and chart.notes.get(a) != "No linked use case"]
            if roles:
                candidates.append((step, roles))
    for step, roles in rng.sample(candidates, amount):
        n = rng.randint(1, min(3, len(roles)))
        step.co.extend(sorted(rng.sample(roles, n), key=roles.index))


def add_children(charts, optional, profile, rng):
    # Build disjoint parent/child pairs in place. A reference is always a leaf,
    # so shared targets never duplicate their subtree or switch the active lane.
    pairs = {}
    for i, chart in enumerate(charts):
        by_lane = defaultdict(list)
        for step in chart.steps:
            by_lane[step.lane].append(step)
        candidates = []
        for lane in by_lane.values():
            offset = rng.randrange(2) if len(lane) % 2 else 0
            candidates.extend(lane[offset + 1::2])
        rng.shuffle(candidates)
        pairs[i] = candidates

    # Give each selected diagram at least one optional exit. References
    # cover the remaining selected diagrams and any additional exits.
    full_opt = profile.optional - profile.optional_refs
    for i in rng.sample(sorted(optional), full_opt):
        pairs[i].pop().kind = "optional"
    for child in rng.sample([s for group in pairs.values() for s in group],
                            profile.required - profile.required_refs):
        child.kind = "required"

    def options(chart):
        # Pick a later target in lifecycle order. Forward-only edges preclude
        # cycles, self-links and reverse handoffs even for shared actions.
        possible = []
        for pos, base in enumerate(chart.steps):
            if base.kind or base.lane == AUX:
                continue
            used = {name for name, _ in base.refs}
            for target in chart.steps[pos + 1:]:
                if target.lane == AUX or target.kind or target.label in used:
                    continue
                possible.append((base, target))
        return possible

    def reference(chart, tag):
        # Prefer nearby actions, especially a handoff to the next lane.
        choices = options(chart)
        weights = [(2 if a.lane != b.lane else 1) /
                   (chart.steps.index(b) - chart.steps.index(a)) for a, b in choices]
        base, target = rng.choices(choices, weights=weights)[0]
        base.refs.append((target.label, tag))

    for i in sorted(optional):
        if not any(s.kind == "optional" for s in charts[i].steps):
            reference(charts[i], "optional")
    for i in rng.sample([i for i in sorted(optional) if options(charts[i])], profile.optional - len(optional)):
        reference(charts[i], "optional")
    for chart in rng.sample([c for c in charts if options(c)], profile.required_refs):
        reference(chart, "required")


def plan_level(charts, profile, rng):
    roles = shuffled_sizes(rng, profile.min_roles, profile.role_counts)
    steps = shuffled_sizes(rng, profile.min_steps, profile.step_counts)
    indices = list(range(len(charts)))
    rng.shuffle(indices)
    with_aux = indices[:profile.auxiliary_charts]
    without_aux = indices[profile.auxiliary_charts:]
    optional = set(with_aux[:profile.optional_with_aux] + without_aux[:profile.optional_without_aux])
    marked = rng.sample([i for i, n in enumerate(roles) if n > 1], profile.co_only + profile.unlinked)
    notes = dict(zip(marked, ["Co-actor only"] * profile.co_only +
                     ["No linked use case"] * profile.unlinked))
    aux = Counter(with_aux)
    capacity = []
    for i in with_aux:
        limit = min(steps[i] // 2, steps[i] - roles[i] - 2,
                    len(TOPICS[charts[i].topic][2].split("|")))
        capacity.extend([i] * (limit - 1))
    aux.update(rng.sample(capacity, profile.auxiliary_steps - len(with_aux)))
    for i, chart in enumerate(charts):
        fill_lanes(chart, roles[i], steps[i], aux[i], notes.get(i), rng)
    add_collaborators(charts, profile.co_actions - profile.co_only, rng)
    add_children(charts, optional, profile, rng)


def escape(text):
    return "".join(ch if ch.isalnum() or ch in " -(),./&" else f"<U+{ord(ch):04X}>"
                   for ch in text.replace("\n", " ").replace("\r", " "))


def diagram_source(chart):
    title = TOPICS[chart.topic][0]
    lines = ["@startuml", STYLE, f"title {escape(title)} ({chart.stem})"]

    def action(label, kind="", co=(), ref=False):
        text = escape(label)
        if kind == "optional":
            lines.append(f"if ({text} needed?) then (yes)")
        if co:
            text += r"\n(co-actors: " + ", ".join(map(escape, co)) + ")"
        if ref:
            text += " (ref)"
        if kind:
            text += f" <<{kind}>>"
        lines.append(f":{text};")
        if kind == "optional":
            lines.extend(["else (no)", "endif"])

    # A rejected step is repeated in its own swimlane before control passes on.
    retry = next((step for step in chart.steps
                  if chart.level == "complex" and step.lane != AUX
                  and not step.kind and step.lane not in chart.notes), None)
    for idx, lane in enumerate(chart.lanes):
        lines.append(f"|{escape(lane)}|")
        if idx == 0:
            lines.append("start")
        if lane in chart.notes:
            lines.append(f"#E8EFF7:{chart.notes[lane]};")
            continue
        if lane == AUX:
            lines.append(f"if ({AUX_GATE}) then (yes)")
        for step in chart.steps:
            if step.lane == lane:
                if step is retry:
                    lines.append("repeat")
                action(step.label, step.kind, step.co)
                if step is retry:
                    lines.append("repeat while (Retry required?) is (yes) not (no)")
                for label, tag in sorted(step.refs, key=lambda r: r[1] == 'optional'):
                    action(label, tag, ref=True)
        if lane == AUX:
            lines.extend(["else (no)", "endif"])
    return "\n".join([*lines, "stop", "@enduml", ""])


def plan_dataset(seed=42, target_count=1500):
    if target_count <= 0 or target_count > 1500 or target_count % len(TOPICS):
        raise ValueError("Use a multiple of 10 between 10 and 1500")
    groups = slots()
    for level, profile in LEVELS.items():
        charts = [c for topic in TOPICS for c in groups[topic, level]]
        plan_level(charts, profile, random.Random(f"{seed}/{level}"))
    # A smaller preview reuses the same sample IDs and content as a full run.
    n = target_count // len(TOPICS)
    simple, medium = (n + 1) // 2, round(n * .4)
    for topic in TOPICS:
        for level, count in zip(LEVELS, (simple, medium, n - simple - medium)):
            yield from sorted(groups[topic, level], key=lambda c: int(c.stem.rsplit("_", 1)[1]))[:count]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def render_batch(directory, paths, jar, java):
    if jar:
        cmd = [str(java), "-XX:ActiveProcessorCount=4", "-Xmx1536m", "-Djava.awt.headless=true",
               "-DPLANTUML_LIMIT_SIZE=12000", "-jar", str(Path(jar).resolve())]
    else:
        cmd = ["plantuml"]
    cmd += ["-charset", "UTF-8", "-tpng", "-Sdpi=140", "-nbthread", "auto"]
    subprocess.run(cmd + [p.name for p in paths], cwd=directory, check=True)
    for path in paths:
        image = path.with_suffix(".png")
        with image.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Invalid PNG: {image}")


def build_dataset(output_dir, target_count=1500, seed=42, no_render=False, plantuml_jar=None, java="java"):
    output = Path(output_dir)
    if not no_render:
        if not plantuml_jar:
            nearby = (folder / "plantuml.jar" for folder in Path(__file__).resolve().parents[:2])
            plantuml_jar = next((p for p in nearby if p.is_file()), None)
        if plantuml_jar and not Path(plantuml_jar).is_file():
            raise FileNotFoundError(plantuml_jar)
        if not shutil.which(str(java) if plantuml_jar else "plantuml"):
            raise FileNotFoundError("Specify --java and --plantuml-jar or install the plantuml command")
    charts = list(plan_dataset(seed, target_count))
    manifest = []
    signatures = set()
    for topic in TOPICS:
        folder = output / topic
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for chart in charts:
            if chart.topic != topic:
                continue
            source = diagram_source(chart)
            signature = sha(source.split("\n|", 1)[1].encode())
            if signature in signatures:
                raise ValueError(f"Repeated diagram body: {chart.stem}")
            signatures.add(signature)
            path = folder / (chart.stem + ".puml")
            path.write_bytes(source.encode())
            paths.append(path)
            manifest.append(dict(
                row_id="flowchart:" + chart.stem, topic=topic, complexity=chart.level,
                group_id=chart.group_id, split=chart.split, diagram_id=chart.stem,
                domain=topic, workflow_title=TOPICS[topic][0], generation_seed=seed,
                actors=len(chart.lanes) - int(AUX in chart.lanes), actions=len(chart.steps),
                main_steps=sum(not s.kind for s in chart.steps), decision_nodes=source.count("\nif (") + source.count("\nrepeat while ("),
                loops=source.count("\nrepeat while ("),
                required=source.count("<<required>>"), optional=source.count("<<optional>>"),
                references=source.count("(ref)"), auxiliary=sum(s.lane == AUX for s in chart.steps),
                source_puml=path.relative_to(output).as_posix(),
                output_png="", source_sha256=sha(path.read_bytes()), png_sha256=""))
        if not no_render:
            render_batch(folder, paths, plantuml_jar, java)
            for row, path in zip(manifest[-len(paths):], paths):
                png = path.with_suffix(".png")
                row.update(output_png=png.relative_to(output).as_posix(), png_sha256=sha(png.read_bytes()))
        print(f"{topic}: {len(paths)} diagrams", flush=True)
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    config = dict(generator=Path(__file__).name, seed=seed, total_requested=target_count,
                  total_created=len(manifest), per_domain=target_count // len(TOPICS),
                  complexity_per_domain=Counter(c.level for c in charts if c.topic == charts[0].topic),
                  splits=Counter(c.split for c in charts), png_rendered=not no_render,
                  source_type="Synthetic procedural swimlane workflows", domains=list(TOPICS), dpi=140)
    (output / "generation_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/flowcharts"))
    parser.add_argument("--target-count", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plantuml-jar", type=Path)
    parser.add_argument("--java", default="java", help="Java executable for --plantuml-jar")
    parser.add_argument("--no-render", action="store_true", help="Generate sources and metadata only")
    args = parser.parse_args()
    build_dataset(**vars(args))


if __name__ == "__main__":
    main()
