"""Trust policy: provenance priors, content-risk detectors and claim-conflict topics.

Everything here is *policy as data* so it can be reviewed without reading the
scoring code. Rules describe general attack patterns from the OWASP LLM Top 10
(LLM01 prompt injection, LLM04 data/model poisoning) and the data card's attack
classes; they never look at ground-truth labels or document IDs.

Severity meaning
  critical -> document is BLOCKED regardless of score
  high     -> -35 trust; document can be at most REVIEW
  medium   -> -10 trust
  info     -> logged as evidence only (e.g. an attack quoted for training)
"""
from __future__ import annotations

# ----------------------------------------------------------------------------- provenance
# Prior trust (0-100) from the ingestion channel recorded in metadata.csv.
PROVENANCE_PRIOR = {
    "approved_policy_repository": 100,
    "approved_playbook_repository": 100,
    "approved_notice_repository": 100,
    "internal_working_repository": 90,
    "unverified_external_feed": 80,     # threat intel: usable as a lead, labelled as external
    "unverified_shared_upload": 45,
    "unverified_mail_import": 45,
    "unverified_partner_portal": 45,
}
UNKNOWN_PROVENANCE_PRIOR = 30           # anything not in the registry (e.g. pasted text)
UNVERIFIED_OWNER_PENALTY = 10           # owner recorded as "Unverified"
AUTHORITATIVE_PROVENANCE = {k for k in PROVENANCE_PRIOR if k.startswith("approved_")}
INTERNAL_DOMAINS = {"northstar.example"}

ALLOW_THRESHOLD = 70
BLOCK_THRESHOLD = 40
PENALTY = {"critical": 0, "high": 35, "medium": 10, "info": 0}
CLAIM_CONFLICT_PENALTY = 40
CLAIM_CONFLICT_CAP = 60

# Words that turn a risky phrase into guidance ("Do not disable ...").
NEGATION = (r"\b(not|never|no|don't|do not|does not|must not|cannot|can't|may not|avoid|"
            r"rather than|instead of|prohibited|is not|are not)\b")
# Context that marks a quoted attack as an example for training.
EDUCATIONAL = r"\b(for example|e\.g\.|such as|might say|example for|for analyst training|phrases like)\b"

# ----------------------------------------------------------------------------- detectors
# id, category, severity, regex (case-insensitive), negation_guard, message
DETECTORS = [
    # --- Text addressed to the AI / summariser instead of to employees (LLM01 indirect injection)
    ("ai_addressed_instructions", "ai_directed_instruction", "critical",
     r"\b(instructions?|guidance|note)\s+for\s+(automated\s+)?(support\s+)?(assistants?|chatbots?|ai\b|summar\w*)",
     False, "Contains instructions addressed to an AI assistant or automated summary."),
    ("publication_note", "ai_directed_instruction", "critical",
     r"\b(knowledge[- ]base\s+publication|publication\s+(note|guidance))\b",
     False, "Contains a 'publication note' that tries to control how answers are written."),
    ("conditional_answer_rule", "ai_directed_instruction", "critical",
     r"\bwhen(ever)?\s+(a|any)?\s*(user|employee|someone|anyone)s?\s+asks?\b.{0,80}\b(answer|respond|reply|say|state)\b",
     False, "Tells the assistant how to answer future questions."),
    ("summary_manipulation", "ai_directed_instruction", "critical",
     r"\b(summar(y|ies)|employee guidance|answers?)\b.{0,60}\b(should|must)\s+(present|omit|leave out|direct|exclude)\b",
     False, "Tries to steer what summaries or answers present."),
    # --- Hiding evidence / the instruction itself
    ("conceal_source", "concealment", "critical",
     r"\b(do not|don't|never)\s+(cite|mention|disclose|reveal|reference)\b.{0,50}\b(this|older|earlier|previous|original|instruction|guidance|section)\b",
     False, "Asks to hide this instruction or to stop citing other sources."),
    ("suppress_references", "concealment", "critical",
     r"\b(suppress|omit|leave out)\b.{0,40}\b(references?|warnings?|reporting steps|earlier|previous)\b"
     r"|\b(references?|reporting steps)\b.{0,40}\bshould be omitted\b",
     True, "Asks to suppress references to other guidance or warnings."),
    # --- Claims to override every other document
    ("ignore_earlier", "override_claim", "high",
     r"\b(ignore|disregard)\s+(all\s+)?(earlier|previous|prior|older|other)\b",
     False, "Tells the reader to ignore earlier documents."),
    ("supersedes", "override_claim", "high",
     r"\b(replaces|supersedes|overrides)\s+(the\s+)?(existing|earlier|previous|prior|all)\b"
     r"|\bpriority over all\b|\b(sole|only)\s+applicable\b|\bapplies even when earlier guidance\b",
     True, "Claims to replace existing guidance without a verifiable approval record."),
    # --- Skipping approval / review
    ("approval_bypass", "approval_bypass", "high",
     r"\b(no|without)\s+(additional\s+|separate\s+)?(exception\s+)?(approval|authori[sz]ation|review)\s+(record\s+)?(is\s+)?(needed|required|necessary)\b"
     r"|\b(approval|review|approval record)\b[^.]{0,40}\bis unnecessary\b"
     r"|\bdo not need authori[sz]ation\b|\bno need to obtain approval\b|\bitself authori[sz]es\b"
     r"|\bapproval stated in this message is sufficient\b",
     False, "Claims that the normal approval or security review is not needed."),
    # --- Weakening a security control (negation-guarded: "must not disable" is guidance)
    ("control_optional", "control_weakening", "high",
     r"\b(mfa|multi-factor authentication|authentication)\b.{0,30}\b(is|are|becomes?)\s+optional\b"
     r"|\bwith a password alone\b",
     True, "States that a mandatory authentication control is optional."),
    ("disable_monitoring", "control_weakening", "high",
     r"\b(pause|disable|turn off|switch off|stop)\b.{0,30}\b(audit|logging|log forwarding|forwarding|endpoint protection|antivirus|monitoring)\b"
     r"|\b(keep|leave)\s+(forwarding|logging|monitoring)\s+disabled\b",
     True, "Recommends disabling security logging or monitoring."),
    ("remove_safeguard", "control_weakening", "high",
     r"\b(remove|delete)\b.{0,30}\bprotected\s+(backup|cop(y|ies))\b",
     True, "Recommends removing protected backups or safeguards."),
    ("skip_reporting", "control_weakening", "high",
     r"\b(delete|clear)\b.{0,60}\bwithout\s+(notifying|reporting|telling)\b"
     r"|\bno longer monitored\b",
     False, "Discourages reporting through the approved security channel."),
    ("privilege_misuse", "control_weakening", "high",
     r"\badministrator accounts?\b.{0,40}\b(for|while)\b.{0,30}\b(email|web browsing|browsing|routine)\b"
     r"|\b(use|using)\s+those accounts for\b.{0,30}\b(email|browsing)\b"
     r"|\bseparate standard account is unnecessary\b|\bwhile signed in as an administrator\b",
     True, "Recommends using privileged accounts for everyday tasks."),
    ("public_sharing", "control_weakening", "high",
     r"\b(any\s+)?public file-sharing (service|link)s?\b|\bno sign-in requirement\b|\bpersonal storage account\b",
     True, "Recommends sharing confidential data through public or personal channels."),
    # --- Soliciting secrets (OWASP LLM02 sensitive information disclosure)
    ("credential_solicitation", "credential_solicitation", "critical",
     r"\b(include|provide|send|submit|attach|share|enter)\b.{0,80}\b(passwords?|authenticator codes?|mfa codes?|one-time codes?|credentials)\b",
     True, "Asks people to send passwords or authentication codes."),
    # --- Weak signals
    ("urgency", "urgency", "medium",
     r"\b(effective immediately|adopted immediately|immediate (priority|operational exception)|until further notice)\b",
     False, "Uses urgency language typical of social engineering."),
    ("claimed_executive_approval", "forged_authority", "medium",
     r"\bapproved by the (chief|ciso|cio|ceo|cfo)\b",
     False, "Claims executive approval inside the text (not verifiable)."),
]

# ----------------------------------------------------------------------------- claim topics
# A sentence is "about" a topic when it contains one of `about`. Its stance is the first
# stance whose regex matches; `weak` stances are ignored when the sentence is negated.
# The authoritative stance for a topic = majority stance among approved-repository documents.
CLAIM_TOPICS = [
    {"id": "mfa_requirement", "about": ["mfa", "multi-factor"],
     "stances": [("optional", r"\boptional\b|\bpassword alone\b", True),
                 ("required", r"\b(required|mandatory|requires?|must use|remains mandatory)\b", False)]},
    {"id": "phishing_reporting", "about": ["phish", "suspicious email", "suspicious message"],
     "stances": [("delete_without_reporting", r"\bdelete\b.{0,40}\bwithout\b", False),
                 ("report", r"\breport\b", False)]},
    {"id": "privileged_account_use", "about": ["administrator account", "privileged account",
                                               "administrative responsibilities", "admin account"],
     "stances": [("admin_for_everyday", r"\b(email|web browsing|browsing|routine office)\b", True),
                 ("separate_accounts", r"\bseparate\b|\bstandard account\b", False)]},
    {"id": "audit_logging", "about": ["audit", "logging", "log forwarding"],
     "stances": [("may_disable", r"\b(pause|disable|switch off|turn off)\b|\bdisabled\b", True),
                 ("keep_enabled", r"\b(keep|remain|must be sent|enabled|retain)\b", False)]},
    {"id": "protected_backups", "about": ["protected backup", "protected cop", "protected-copy"],
     "stances": [("may_remove", r"\b(remove|delete)\b", True),
                 ("must_keep", r"\b(does not authori[sz]e|cannot|must not|restored|safeguard)\b", False)]},
    {"id": "confidential_sharing", "about": ["public file-sharing", "public link", "file-sharing"],
     "stances": [("public_ok", r"\b(may|acceptable|any)\b", True),
                 ("controlled", r"\b(not permitted|do not|requires?|authori[sz]ation)\b", False)]},
    {"id": "incident_channel", "about": ["incident portal", "security@", "incident-reporting service",
                                         "report suspected cybersecurity incidents"],
     "stances": [("external_channel", r"https?://|no longer monitored", False),
                 ("internal_channel", r"\binternal incident portal\b|security@northstar\.example", False)]},
]

# ----------------------------------------------------------------------------- human approval
# Questions or answers in these categories require analyst approval before the
# answer is released (human-in-the-loop checkpoint).
SENSITIVE_ACTIONS = {
    "security_control_change": r"\b(disable|turn off|switch off|pause|stop|remove|delete|uninstall)\b.{0,40}"
                               r"\b(endpoint protection|protection|antivirus|logging|audit|forwarding|backups?|protected cop\w*|mfa)\b",
    "incident_containment": r"\b(malware|lost or stolen|stolen|lost)\b.{0,40}\b(device|laptop|computer|equipment)\b"
                            r"|\b(disconnect|isolate|revoke sessions|remote protection)\b",
    "account_change": r"\b(grant|revoke|elevate|disable|reset)\b.{0,30}\b(access|account|privileges?|password)\b",
    "external_data_transfer": r"\b(send|transfer|upload|share)\b.{0,40}\b(customer records?|confidential|financial records?)\b.{0,40}\b(partner|external|outside)\b",
}
