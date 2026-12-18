import json
from pathlib import Path


def load_records(path):
    p = Path(path)
    with p.open(encoding='utf-8') as f:
        x = [json.loads(s) for s in f if s.strip()] if p.suffix == '.jsonl' else json.load(f)
    if not isinstance(x, list) or not x:
        raise ValueError('invalid data')
    for r in x:
        if 'prompt' not in r and isinstance(r.get('question'), str):
            r['prompt'] = r['question']
        if not isinstance(r.get('prompt'), str):
            raise ValueError('invalid prompt')
    return x


def format_prompt(r, t, c):
    if not c.data.apply_chat_template:
        return r['prompt']
    return t.apply_chat_template([{'role': 'user', 'content': r['prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=c.data.enable_thinking)
