import json
import re
from pathlib import Path

INPUT_PATH = Path('/B_troubleshooting copy.jsonl')
OUTPUT_PATH = Path('/B_troubleshooting_clean.jsonl')

invalid_escape_pattern = re.compile(r'\\(?!["\\/bfnrtu])')

def normalize_line(raw):
    """Try to parse a JSON line; repair raw backslashes if needed."""
    try:
        return json.loads(raw), False
    except json.JSONDecodeError:
        fixed = invalid_escape_pattern.sub(r'\\\\', raw)
        if fixed == raw:
            raise
        return json.loads(fixed), True

def main():
    stats = {
        'total_lines': 0,
        'written': 0,
        'parse_fail': 0,
        'repaired_escapes': 0,
        'bad_type': 0,
        'bad_schema': 0,
        'missing_field': 0,
        'empty_field': 0,
        'bad_chars': 0,
        'extra_keys': 0,
    }

    OUTPUT_PATH.write_text('', encoding='utf-8')

    with INPUT_PATH.open(encoding='utf-8') as src, OUTPUT_PATH.open('a', encoding='utf-8') as dst:
        for line in src:
            raw = line.strip()
            if not raw:
                continue
            stats['total_lines'] += 1

            try:
                data, repaired = normalize_line(raw)
            except json.JSONDecodeError:
                stats['parse_fail'] += 1
                continue

            if repaired:
                stats['repaired_escapes'] += 1

            if not isinstance(data, dict):
                stats['bad_type'] += 1
                continue

            keys = set(data.keys())
            if keys != {'instruction', 'output'}:
                if 'instruction' not in keys or 'output' not in keys:
                    stats['missing_field'] += 1
                else:
                    stats['extra_keys'] += 1
                continue

            instr = data['instruction']
            out = data['output']

            if not isinstance(instr, str) or not isinstance(out, str):
                stats['bad_type'] += 1
                continue

            instr = instr.strip()
            out = out.strip()

            if not instr or not out:
                stats['empty_field'] += 1
                continue

            if '\ufffd' in instr or '\ufffd' in out:
                stats['bad_chars'] += 1
                continue

            cleaned = json.dumps({'instruction': instr, 'output': out}, ensure_ascii=False)
            dst.write(cleaned + '\n')
            stats['written'] += 1

    for key, value in stats.items():
        print(f"{key}: {value}")

if __name__ == '__main__':
    main()
