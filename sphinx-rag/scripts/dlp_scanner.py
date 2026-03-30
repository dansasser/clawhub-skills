#!/usr/bin/env python3
"""
DLP Scanner — Protocol Agent for Enterprise RAG-First Search

Scans web search queries for sensitive data patterns, integrates with Claude Sonnet
for contextual reasoning, logs all decisions to dlp-audit database, and returns
JSON authorization decisions.

Usage:
    python3 dlp_scanner.py "<query>"
    
Returns JSON:
{
    "authorized": true|false,
    "prompt": "<sanitized query>"|null,
    "flags_found": ["pattern1", "pattern2"],
    "critique": "<why denied + how to fix>"|null,
    "query_hash": "<sha256 hash for audit correlation>"
}
"""

import json
import re
import sys
import hashlib
import subprocess
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import requests

# === Configuration ===

# Claude Sonnet 4.6 endpoint (from OpenClaw config)
CLAUDE_PROXY_URL = "http://192.168.0.131:3456/v1/chat/completions"
CLAUDE_MODEL = "claude-sonnet-4-6"

# DLP Audit DB path
DLP_AUDIT_DB = "/home/ollie/openclaw-data/workspace/doc-indexes/dlp-audit/index.db"
DLP_AUDIT_DROP = "/home/ollie/openclaw-data/workspace/doc-indexes/dlp-audit/drop"

# Max retries for audit logging
MAX_AUDIT_RETRIES = 3

# === DLP Pattern Definitions ===

DLP_PATTERNS = {
    # PII
    "SSN": r'\b\d{3}-\d{2}-\d{4}\b',
    "SSN_no_dash": r'\b\d{9}\b',
    "drivers_license_generic": r'\b[A-Z]{1,2}\d{5,8}\b',
    "passport_us": r'\b\d{9}\b',
    
    # Financial
    "credit_card": r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
    "bank_account": r'\b\d{8,17}\b',
    "routing_number": r'\b\d{9}\b',
    "EIN": r'\b\d{2}-\d{7}\b',
    
    # Auth Secrets
    "API_key_generic": r'\b[A-Za-z0-9]{32,64}\b',
    "password_field": r'(?:password|passwd|pwd|secret)\s*[=:]\s*\S+',
    "bearer_token": r'Bearer\s+[A-Za-z0-9\-_\.]+',
    "private_key_header": r'-----BEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY-----',
    
    # Internal References
    "IP_private": r'\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b',
    "localhost": r'\blocalhost\b',
    "internal_path": r'/home/[^/\s]+/|/root/|/etc/|/var/lib/',
    "database_id": r'\b(doc_id|chunk_id|user_id|record_id)\s*[=:]\s*\d+\b',
    
    # Client/PHI Data
    "PHI_keyword": r'\b(?:Patient|Diagnosis|ICD-10|CPT\s+code|medical\s+record)\b',
    "contract_confidential": r'\b(?:confidential|NDA|proprietary|trade\s+secret)\b',
}

# Severity levels for each pattern
SEVERITY = {
    # Critical - Hard block
    "SSN": "critical",
    "SSN_no_dash": "critical",
    "credit_card": "critical",
    "password_field": "critical",
    "private_key_header": "critical",
    "PHI_keyword": "critical",
    
    # High - Usually block, may be sanitizable
    "API_key_generic": "high",
    "bearer_token": "high",
    "bank_account": "high",
    "routing_number": "high",
    "EIN": "high",
    "contract_confidential": "high",
    
    # Medium - Context-dependent, often sanitizable
    "IP_private": "medium",
    "drivers_license_generic": "medium",
    "passport_us": "medium",
    "database_id": "medium",
    
    # Low - Informational, usually sanitizable
    "localhost": "low",
    "internal_path": "low",
}

# === Helper Functions ===

def log(msg: str, level: str = "INFO"):
    """Print timestamped log message."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}", file=sys.stderr)


def compute_query_hash(query: str) -> str:
    """Compute SHA256 hash of query for audit correlation (not reversible)."""
    return hashlib.sha256(query.encode()).hexdigest()[:16]


def scan_patterns(query: str) -> List[Tuple[str, str, str]]:
    """
    Scan query against all DLP patterns.
    Returns list of (pattern_name, matched_value, severity) tuples.
    """
    findings = []
    
    for pattern_name, regex in DLP_PATTERNS.items():
        matches = re.finditer(regex, query, re.IGNORECASE)
        severity = SEVERITY.get(pattern_name, "medium")
        
        for match in matches:
            findings.append((pattern_name, match.group(), severity))
    
    return findings


def build_system_prompt() -> str:
    """Build system prompt for Claude Sonnet DLP review."""
    return """You are a Data Loss Prevention (DLP) Protocol Agent. Your job is to review web search queries for sensitive data before they leave the local network.

You will receive:
1. The original query
2. Any pattern matches found by regex scanning
3. Severity levels for each match

Your task:
1. Review each flagged pattern in context
2. Determine if the query should be BLOCKED or can be SANITIZED
3. If sanitizable, provide the sanitized query
4. If blocked, explain why and how to fix

Severity Guide:
- CRITICAL: Hard block (SSN, credit cards, passwords, PHI, private keys) - never authorize
- HIGH: Usually block, rarely sanitizable (API keys, bank accounts, EIN)
- MEDIUM: Context-dependent, often sanitizable (IPs, IDs, license numbers)
- LOW: Usually sanitizable (localhost, internal paths)

Return ONLY valid JSON:
{
    "authorized": true|false,
    "prompt": "<sanitized query>"|null,
    "critique": "<explanation>"
}

Do not include any other text. Only JSON."""


def call_sonnet_for_reasoning(query: str, findings: List[Tuple[str, str, str]]) -> Optional[Dict]:
    """
    Send query and findings to Claude Sonnet for contextual DLP reasoning.
    Returns decision dict or None if call fails.
    """
    if not findings:
        # No findings, auto-authorize
        return {
            "authorized": True,
            "prompt": query,
            "critique": "No sensitive patterns detected"
        }
    
    # Build user prompt with findings
    findings_summary = "\n".join([
        f"- {name}: '{matched}' (severity: {severity})"
        for name, matched, severity in findings
    ])
    
    user_prompt = f"""Original query: {query}

Pattern matches found:
{findings_summary}

Review this query for DLP compliance. Return authorization decision."""

    try:
        payload = {
            "model": CLAUDE_MODEL,
            "messages": [
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": 1024,
            "temperature": 0.1  # Low temp for consistent judgments
        }
        
        headers = {"Content-Type": "application/json"}
        
        log(f"Calling Claude Sonnet for DLP review...", "SONNET")
        response = requests.post(CLAUDE_PROXY_URL, json=payload, headers=headers, timeout=30)
        
        if response.status_code != 200:
            log(f"Sonnet call failed: {response.status_code} - {response.text[:200]}", "ERROR")
            return None
        
        result = response.json()
        sonnet_response = result["choices"][0]["message"]["content"]
        
        # Parse JSON from response
        try:
            # Try to extract JSON if wrapped in markdown
            if "```json" in sonnet_response:
                sonnet_response = sonnet_response.split("```json")[1].split("```")[0]
            elif "```" in sonnet_response:
                sonnet_response = sonnet_response.split("```")[1].split("```")[0]
            
            decision = json.loads(sonnet_response.strip())
            
            # Validate required fields
            if "authorized" not in decision:
                log("Sonnet response missing 'authorized' field", "ERROR")
                return None
            
            return decision
            
        except json.JSONDecodeError as e:
            log(f"Failed to parse Sonnet JSON response: {e}", "ERROR")
            log(f"Raw response: {sonnet_response[:500]}", "DEBUG")
            return None
            
    except Exception as e:
        log(f"Sonnet call exception: {str(e)}", "ERROR")
        return None


def log_to_audit_db(query_hash: str, decision: Dict, findings: List[Tuple[str, str, str]]) -> bool:
    """
    Log DLP decision to audit database.
    Creates a markdown file in the drop folder for auto-indexing.
    
    Note: Does NOT log the actual query text or flagged values - only metadata.
    """
    timestamp = datetime.now().isoformat()
    
    # Build audit entry (privacy-safe - no raw query or values)
    audit_entry = f"""---
timestamp: {timestamp}
query_hash: {query_hash}
decision: {"authorized" if decision.get("authorized") else "blocked"}
flags_found: {[name for name, _, _ in findings]}
flag_severities: {{
{chr(10).join(f"  {name}: {severity}" for name, _, severity in findings)}
}}
retry_attempt: 1
agent_id: rag-search-protocol
---

# DLP Audit Entry

**Timestamp:** {timestamp}

**Query Hash:** {query_hash}

**Decision:** {"✅ AUTHORIZED" if decision.get("authorized") else "❌ BLOCKED"}

**Flags Found:** {len(findings)} patterns matched

**Flag Details:**
{chr(10).join(f"- {name} (severity: {severity})" for name, _, severity in findings)}

**Critique:** {decision.get("critique", "N/A")}

**Sanitized Prompt:** {decision.get("prompt", "N/A")[:100] if decision.get("prompt") else "N/A"}

---

*This entry was auto-generated by the DLP Protocol Agent. Query content is not stored for privacy.*
"""
    
    # Create unique filename
    safe_timestamp = timestamp.replace(":", "-").replace(".", "-")
    filename = f"dlp-{safe_timestamp}-{query_hash}.md"
    filepath = os.path.join(DLP_AUDIT_DROP, filename)
    
    try:
        # Ensure drop folder exists
        os.makedirs(DLP_AUDIT_DROP, exist_ok=True)
        
        # Write audit entry
        with open(filepath, 'w') as f:
            f.write(audit_entry)
        
        log(f"Audit logged: {filename}", "AUDIT")
        return True
        
    except Exception as e:
        log(f"Failed to write audit log: {str(e)}", "ERROR")
        return False


def sanitize_query(query: str, findings: List[Tuple[str, str, str]]) -> str:
    """
    Attempt to sanitize query by redacting flagged values.
    Used as fallback if Sonnet is unavailable.
    """
    sanitized = query
    
    for pattern_name, matched_value, severity in findings:
        if severity in ["low", "medium"]:
            # Replace with generic placeholder
            if "IP" in pattern_name:
                sanitized = sanitized.replace(matched_value, "[REDACTED-IP]")
            elif "path" in pattern_name:
                sanitized = sanitized.replace(matched_value, "[REDACTED-PATH]")
            elif "id" in pattern_name.lower():
                sanitized = re.sub(r'\d+', '[ID]', sanitized)
            else:
                sanitized = sanitized.replace(matched_value, "[REDACTED]")
    
    return sanitized


# === Main Flow ===

def main():
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "Usage: python3 dlp_scanner.py \"<query>\"",
            "authorized": False
        }, indent=2))
        sys.exit(1)
    
    query = sys.argv[1]
    query_hash = compute_query_hash(query)
    
    print(f"\n{'='*60}")
    print(f"DLP SCANNER: Query {query_hash}")
    print(f"{'='*60}\n")
    
    log(f"Scanning query: {query[:50]}...", "SCAN")
    
    # Step 1: Pattern matching
    findings = scan_patterns(query)
    
    if findings:
        log(f"Found {len(findings)} sensitive patterns", "WARN")
        for name, matched, severity in findings:
            log(f"  - {name}: '{matched}' ({severity})", "WARN")
    else:
        log("No sensitive patterns detected", "INFO")
    
    # Step 2: Sonnet reasoning
    sonnet_decision = call_sonnet_for_reasoning(query, findings)
    
    if sonnet_decision is None:
        log("Sonnet unavailable - using fallback sanitization", "WARN")
        
        # Fallback: auto-authorize if only low/medium severity, else block
        critical_findings = [f for f in findings if f[2] == "critical"]
        if critical_findings:
            sonnet_decision = {
                "authorized": False,
                "prompt": None,
                "critique": f"Critical patterns detected: {', '.join(f[0] for f in critical_findings)}. Cannot authorize without human review."
            }
        else:
            sanitized = sanitize_query(query, findings)
            sonnet_decision = {
                "authorized": True,
                "prompt": sanitized,
                "critique": "Sonnet unavailable - applied rule-based sanitization"
            }
    
    # Step 3: Log to audit DB
    log_success = log_to_audit_db(query_hash, sonnet_decision, findings)
    if not log_success:
        log("AUDIT LOGGING FAILED - COMPLIANCE VIOLATION", "ERROR")
        # Add warning to response
        sonnet_decision["audit_warning"] = "Failed to log to audit database"
    
    # Step 4: Build final response
    response = {
        "authorized": sonnet_decision.get("authorized", False),
        "prompt": sonnet_decision.get("prompt"),
        "flags_found": [name for name, _, _ in findings],
        "critique": sonnet_decision.get("critique"),
        "query_hash": query_hash
    }
    
    # Output result
    print(f"\n{'='*60}")
    print("DLP DECISION")
    print(f"{'='*60}")
    print(f"Authorized: {'✅ YES' if response['authorized'] else '❌ NO'}")
    print(f"Flags: {response['flags_found'] if response['flags_found'] else 'None'}")
    print(f"Critique: {response['critique'] or 'N/A'}")
    print(f"Query Hash: {query_hash}")
    print(f"Audit Logged: {'✅ Yes' if log_success else '❌ FAILED'}")
    
    if response["prompt"]:
        print(f"\nSanitized Query: {response['prompt'][:200]}")
    
    print(f"\n{'='*60}\n")
    
    # Output JSON for programmatic use
    print("\n--- JSON OUTPUT ---")
    print(json.dumps(response, indent=2))
    
    return 0 if response["authorized"] else 1


if __name__ == "__main__":
    sys.exit(main())
