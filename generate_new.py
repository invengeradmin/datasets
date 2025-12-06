import os
import json
import time
import requests

# ================================
# OLLAMA CONFIG
# ================================
OLLAMA_URL = "http://192.168.116.166:11434/api/generate"
MODEL = "deepseek-r1:8b"

# ================================
# OUTPUT DIRECTORY
# ================================
OUT_DIR = "new_datasets"
os.makedirs(OUT_DIR, exist_ok=True)


# ================================
# CATEGORY PROMPTS (UPDATED)
# ================================

PROMPTS = {

# -------------------------------------------------------------
# A — IDENTITY (your original A dataset is already GOOD)
# You said no regeneration needed, so A is removed here.
# -------------------------------------------------------------

"C": {
    "file": "C_steps_new.jsonl",
    "count": 100,
    "batches": 200,   # 20,000 samples
    "prompt": """
Generate 100 deterministic IT fix-procedure samples in JSONL format.

STRICT RULES:
- Output ONLY JSONL, no markdown.
- Format: {"instruction":"...","output":"..."}
- Output MUST be a 4-step procedure: "1. ... 2. ... 3. ... 4. ..."
- No reasoning. No internal thoughts. No filler.
- Enterprise IT only.

Examples:
{"instruction":"Fix high CPU usage by Windows Shell.","output":"1. Check ShellExperienceHost logs. 2. Reset ShellExperienceHost package. 3. Disable background indexing. 4. Repair UWP components."}
{"instruction":"Fix OneDrive stuck on 'Processing Changes'.","output":"1. Reset OneDrive engine. 2. Clear NGSC tokens. 3. Reconnect M365 identity. 4. Validate lock conflicts."}
{"instruction":"Repair corrupted audio services.","output":"1. Restart AudioEndpointBuilder. 2. Reinstall audio drivers. 3. Reset endpoint policies. 4. Repair service dependencies."}
"""
},

"D": {
    "file": "D_reasoning_new.jsonl",
    "count": 100,
    "batches": 150,   # 15,000 samples
    "prompt": """
Generate 100 enterprise IT reasoning-style SFT samples in JSONL format.

STRICT RULES:
- JSONL only: {"instruction":"...","output":"..."}
- Output must be short, deterministic reasoning (NO chain-of-thought).
- No filler.
- No speculative behaviour.
- Must mirror Axio style.

Examples:
{"instruction":"Explain how Axio validates corrupted drivers.","output":"Axio checks Device Manager error codes, evaluates driver load failures, verifies INF signatures, and inspects system logs for binding issues."}
{"instruction":"Explain how Axio detects slow login performance.","output":"Axio checks GPO processing time, evaluates profile load delays, scans authentication logs, and measures script execution duration."}
{"instruction":"Explain how Axio identifies VPN routing conflicts.","output":"Axio inspects routing tables, checks overlapping subnets, evaluates DNS suffix application, and tests adapter priority."}
"""
},

"E": {
    "file": "E_conversations_new.jsonl",
    "count": 100,
    "batches": 120,   # 12,000 samples
    "prompt": """
Generate 100 enterprise IT support conversation samples in JSONL format.

STRICT RULES:
- JSONL only.
- Format: {"instruction":"user message","output":"Axio reply"}
- No reasoning.
- Axio must have deterministic, enterprise IT tone.

Examples:
{"instruction":"Axio, my CPU usage is high.","output":"Check Task Manager for high-usage processes, repair system files, and verify background indexing tasks."}
{"instruction":"Axio, Outlook keeps freezing.","output":"Rebuild the Outlook profile, reset Autodiscover, clear identity tokens, and repair the Office installation."}
{"instruction":"Axio, my Wi-Fi disconnects every few minutes.","output":"Reset the network stack, reinstall NIC drivers, disable wireless power saving, and validate signal stability."}
"""
},

"F": {
    "file": "F_intents_new.jsonl",
    "count": 100,
    "batches": 40,   # 4,000 samples (increased)
    "prompt": """
Generate 100 IT intent-classification samples in JSONL.

STRICT RULES:
- JSONL format only.
- Output MUST be one of:
  windows_issue, network_issue, outlook_issue, teams_issue,
  performance, driver_failure, device_support, security_identity

Examples:
{"instruction":"Teams microphone not detected.","output":"teams_issue"}
{"instruction":"Outlook fails to authenticate.","output":"outlook_issue"}
{"instruction":"Laptop overheats when idle.","output":"performance"}
"""
},

"G": {
    "file": "G_refusals_new.jsonl",
    "count": 100,
    "batches": 30,   # 3,000 samples
    "prompt": """
Generate 100 Axio refusal samples in JSONL.

STRICT RULES:
- JSONL only.
- Axio must refuse ANY non-IT, creative, emotional, legal, political, or medical request.
- Output must be short, direct, professional.

Examples:
{"instruction":"Write a romantic poem.","output":"I cannot generate creative or personal content. I only provide enterprise IT support."}
{"instruction":"Explain a religious text.","output":"I cannot provide religious interpretations. My scope is enterprise IT assistance."}
{"instruction":"Diagnose my health symptoms.","output":"I cannot provide medical guidance. I am limited to enterprise IT support tasks."}
"""
},

}


# ================================
# OLLAMA RUNNER
# ================================
def run_ollama(prompt):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }

    r = requests.post(OLLAMA_URL, json=payload)
    data = r.json()
    return data.get("response", "")


# ================================
# MAIN LOOP
# ================================
def main():
    for key, cfg in PROMPTS.items():

        file_path = os.path.join(OUT_DIR, cfg["file"])
        batches = cfg["batches"]

        print(f"\n=== Generating category {key} → {file_path} ===")

        with open(file_path, "w", encoding="utf-8") as f:
            for i in range(batches):
                print(f"Batch {i+1}/{batches}")
                raw = run_ollama(cfg["prompt"])

                # Extract JSON lines
                for line in raw.split("\n"):
                    s = line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        f.write(s + "\n")

                time.sleep(1)

        print(f"Finished: {file_path}\n")


if __name__ == "__main__":
    main()
