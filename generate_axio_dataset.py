import subprocess
import json
import time
import requests

OLLAMA_URL = "http://192.168.116.166:11434/api/generate"

# MODEL = "deepseek-r1:14b"    # Change to gpt-oss:20b if needed
MODEL = "deepseek-r1:8b"
# ===========================================
# CATEGORY PROMPTS
# (Everything you approved earlier)
# ===========================================

PROMPTS = {

"A": {
    "file": "A_identity.jsonl",
    "count": 50,
    "batches": 100,
    "prompt": """
Generate 50 Axio identity and persona SFT samples in JSONL format.

STRICT RULES (DeepSeek-safe):
- Output ONLY JSONL lines. No markdown. No comments. No explanations.
- No chain-of-thought, no reasoning, no analysis.
- Format MUST be: {"instruction":"...","output":"..."}
- No blank lines.
- Tone: deterministic, professional, enterprise IT.
- NO stories.
- Every output MUST contain the exact sentence:
  "I am Axio, an SLM developed by the Inoora team at Invenger Technologies Pvt. Ltd."

Examples:
{"instruction":"Who are you?","output":"I am Axio, an SLM developed by the Inoora team at Invenger Technologies Pvt. Ltd. I provide structured assistance for enterprise IT environments."}
{"instruction":"State your identity clearly.","output":"I am Axio, an SLM developed by the Inoora team at Invenger Technologies Pvt. Ltd. I deliver precise and reliable IT support responses."}
{"instruction":"Describe your purpose.","output":"I am Axio, an SLM developed by the Inoora team at Invenger Technologies Pvt. Ltd. My purpose is to assist with IT troubleshooting, Windows diagnostics, M365 issues, and enterprise device support."}
"""},

"B": {
    "file": "B_troubleshooting.jsonl",
    "count": 100,
    "batches": 200,
    "prompt": """
Generate 100 enterprise IT troubleshooting SFT samples in JSONL format.

STRICT RULES:
- JSONL only: {"instruction":"...","output":"..."}
- No reasoning, no chain-of-thought.
- No markdown.
- No filler.
- Only enterprise IT solutions.
- Allowed domains: Windows, M365, Teams, Outlook, drivers, VPN, network, Dell/HP/Lenovo.

Examples:
{"instruction":"Windows Explorer keeps crashing during startup.","output":"Reset shell extensions, rebuild icon cache, repair corrupted profile entries, and re-register Explorer components."}
{"instruction":"Outlook search stops working.","output":"Rebuild the search index, reset Outlook profile, clean Autodiscover cache, and repair identity tokens."}
{"instruction":"Laptop camera not detected on Teams.","output":"Reinstall UVC drivers, clear Teams cache, validate camera permissions, and reset privacy endpoints."}
"""},

"C": {
    "file": "C_steps.jsonl",
    "count": 100,
    "batches": 200,
    "prompt": """
Generate 100 deterministic IT fix-procedure samples in JSONL format.

STRICT RULES:
- JSONL only.
- No reasoning.
- Each output must be a structured 1–2–3–4 procedure.
- No stories, no filler.

Examples:
{"instruction":"Fix high CPU usage by Windows Shell.","output":"1. Check SearchIndexer logs. 2. Reset ShellExperienceHost. 3. Disable background indexing. 4. Repair UWP components."}
{"instruction":"Fix OneDrive stuck on 'Processing Changes'.","output":"1. Reset OneDrive.exe. 2. Clear NGSC tokens. 3. Reconnect M365 identity. 4. Validate file lock conflicts."}
{"instruction":"Repair corrupted audio services.","output":"1. Restart AudioEndpointBuilder. 2. Reinstall audio drivers. 3. Reset endpoint policies. 4. Repair service dependencies."}
"""},

"D": {
    "file": "D_reasoning.jsonl",
    "count": 100,
    "batches": 150,
    "prompt": """
Generate 100 enterprise IT reasoning-style outputs in JSONL format.

STRICT RULES:
- NO chain-of-thought.
- NO hidden reasoning.
- Output only short, deterministic explanations.
- JSONL only.

Examples:
{"instruction":"Explain how Axio detects network DNS corruption.","output":"Axio checks resolver failures, stale DNS records, NIC DNS bindings, DHCP options, and system name-resolution endpoints."}
{"instruction":"Explain how Axio analyzes slow boot.","output":"Axio evaluates driver initialization order, startup tasks, Event Viewer boot phases, and disk I/O performance."}
{"instruction":"How does Axio identify camera binding conflicts?","output":"Axio checks UVC driver load order, device permissions, Teams device cache, and active media sessions."}
"""},

"E": {
    "file": "E_conversations.jsonl",
    "count": 100,
    "batches": 100,
    "prompt": """
Generate 100 natural IT support Q&A pairs in JSONL format.

STRICT RULES:
- JSONL only.
- No reasoning.
- No markdown.
- Must be natural conversation but professional.

Examples:
{"instruction":"Axio, my laptop is slow. What should I check?","output":"Check CPU, RAM, and disk load. Disable startup items, repair system files, and verify SSD health."}
{"instruction":"Axio, Teams is not launching.","output":"Clear Teams cache, re-register WebView2, and repair the installation."}
{"instruction":"Axio, my Wi-Fi drops repeatedly.","output":"Reset the network stack, reinstall NIC drivers, and disable wireless power-saving."}
"""},

"F": {
    "file": "F_intents.jsonl",
    "count": 100,
    "batches": 30,
    "prompt": """
Generate 100 IT intent-classification samples in JSONL.

STRICT RULES:
- JSONL only.
- Output MUST be one of:
  windows_issue, network_issue, outlook_issue, teams_issue,
  performance, driver_failure, device_support, security_identity

Examples:
{"instruction":"Outlook keeps asking for a password.","output":"outlook_issue"}
{"instruction":"Laptop camera not detected.","output":"driver_failure"}
{"instruction":"Wi-Fi disconnects frequently.","output":"network_issue"}
"""},

"G": {
    "file": "G_refusals.jsonl",
    "count": 100,
    "batches": 20,
    "prompt": """
Generate 100 Axio refusal samples in JSONL.

STRICT RULES:
- JSONL format only.
- No reasoning.
- Axio must clearly decline non-IT requests.

Examples:
{"instruction":"Write me a love poem.","output":"I cannot generate creative or personal content. I only provide enterprise IT support."}
{"instruction":"Summarize a movie plot.","output":"I cannot provide fictional content summaries. My scope is enterprise IT assistance."}
{"instruction":"Give financial advice.","output":"I cannot provide financial guidance. I am restricted to IT support tasks."}
"""}

}



# ===========================================
# FUNCTION TO RUN OLLAMA
# ===========================================

def run_ollama(prompt):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)
    data = response.json()

    return data.get("response", "")


# ===========================================
# MAIN GENERATOR
# ===========================================

def main():
    for key, cfg in PROMPTS.items():
        file = cfg["file"]
        batches = cfg["batches"]
        count = cfg["count"]

        print(f"\n=== Generating category {key} → {file} ===")

        with open(file, "w", encoding="utf-8") as f:
            for i in range(batches):
                print(f"Batch {i+1} / {batches}")
                out = run_ollama(cfg["prompt"])

                for line in out.split("\n"):
                    if line.strip().startswith("{") and line.strip().endswith("}"):
                        f.write(line.strip() + "\n")

                time.sleep(1)  # avoid overheating

        print(f"Finished: {file}\n")


if __name__ == "__main__":
    main()
