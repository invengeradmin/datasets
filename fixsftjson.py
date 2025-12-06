import json

input_path = "data/sft_axio.jsonl"
output_path = "data/sft_axio_fixed.jsonl"

with open(input_path, "r", encoding="utf-8") as fin, \
     open(output_path, "w", encoding="utf-8") as fout:

    for line in fin:
        line = line.strip()
        if not line:
            continue

        try:
            j = json.loads(line)
        except:
            continue

        instr = j.get("instruction", "").strip()
        out = j.get("output", "").strip()

        if not instr or not out:
            continue

        cleaned = {
            "instruction": instr,
            "output": out
        }

        fout.write(json.dumps(cleaned, ensure_ascii=False) + "\n")

print("DONE — wrote cleaned file to:", output_path)
