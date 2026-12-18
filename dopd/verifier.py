import ast
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait


def _tests(x):
    if x is None or x == 'N/A':
        return '', None
    if not isinstance(x, (dict, list)):
        try:
            x = json.loads(x)
        except Exception:
            try:
                x = ast.literal_eval(x)
            except Exception:
                return '', None
    if isinstance(x, list):
        return 'assert', x
    if isinstance(x, dict):
        if x.get('type') == 'pytest' or 'test_code' in x:
            return 'pytest', x
        if x.get('type') in ('stdio', 'fn_call'):
            return x['type'], x
    return '', x


def _code(s, r):
    f, x = _tests(r.get('tests_json'))
    n = r.get('fn_name') or (x or {}).get('fn_name') if isinstance(x, dict) else r.get('fn_name')
    b = re.findall(r'```(?:python)?\s*\n?(.*?)```', s or '', re.S | re.I)
    if not b:
        return ''
    if n:
        p = re.compile(rf'\bdef\s+{re.escape(n)}\s*\(')
        for v in b:
            if p.search(v):
                return v.strip()
    return '\n\n'.join(v.strip() for v in b)


def _run(src, runner, c):
    d = tempfile.mkdtemp(prefix='dopd_')
    try:
        open(os.path.join(d, 'solution.py'), 'w').write(src)
        open(os.path.join(d, 'test_runner.py'), 'w').write(runner)
        a = ['docker', 'run', '--rm', '--network', 'none', '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--pids-limit', '64', '--memory', '512m', '--cpus', '1', '--user', f'{os.getuid()}:{os.getgid()}', '--tmpfs', '/tmp:rw,noexec,nosuid,size=64m', '-v', f'{d}:/work:ro', '-w', '/work', c.image, 'python', 'test_runner.py']
        p = subprocess.run(a, capture_output=True, timeout=float(c.timeout))
        return (p.returncode == 0, 'passed' if p.returncode == 0 else 'failed')
    except subprocess.TimeoutExpired:
        return False, 'timeout'
    except Exception:
        return False, 'runner_error'
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _vc(r, s, c):
    f, x = _tests(r.get('tests_json'))
    z = _code(s, r)
    if not z:
        return False, 'empty_code'
    n = int(c.max_tests)
    if f == 'pytest':
        q = x.get('test_code', '')
        fs = re.findall(r'^def (test_\w+)\s*\(', q, re.M)[:n]
        u = 'from solution import *\n' + q + '\n' + '\n'.join(f'{v}()' for v in fs)
    elif f == 'assert':
        u = 'from solution import *\n' + '\n'.join([v for v in x if isinstance(v, str)][:n])
    elif f == 'fn_call':
        cs = (x.get('cases') or [])[:n]
        u = "from solution import *\nimport json\nC=json.loads(" + repr(json.dumps(cs)) + ")\nfor c in C:\n a=" + x.get('fn_name', '') + "(*c['args']);e=c['expected'];e=e[0] if isinstance(e,list) and len(e)==1 and not isinstance(a,(list,tuple)) else e;assert a==e\n"
    elif f == 'stdio':
        cs = (x.get('cases') or [])[:n]
        u = "import subprocess,sys,json\nC=json.loads(" + repr(json.dumps(cs)) + ")\nfor c in C:\n p=subprocess.run([sys.executable,'solution.py'],input=c.get('input',''),capture_output=True,text=True,timeout=3);assert p.returncode==0 and p.stdout.strip()==(c.get('output') or '').strip()\n"
    else:
        return False, 'missing_tests'
    return _run(z, u, c)


def _vm(r, s):
    try:
        from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
        a = parse(s, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
        b = parse('\\boxed{' + str(r.get('ground_truth_answer', '')) + '}', extraction_config=[LatexExtractionConfig()])
        q = bool(a and verify(b, a))
        return q, 'passed' if q else 'failed'
    except Exception:
        return False, 'failed'


def _vs(r, s):
    a = re.findall(r'(?i)(?:answer\s*[:：]?|\\boxed\s*\{)\s*([A-P])', s or '')
    b = re.findall(r'[A-P]', str(r.get('ground_truth_answer', '')).upper())
    q = bool(a and b and a[-1].upper() == b[-1])
    return q, 'passed' if q else 'failed'


def _tok(s):
    return re.findall(r'[^\W_]+', re.sub(r'<think>.*?</think>', ' ', str(s), flags=re.S | re.I).casefold())


def _f(a, b):
    if not a or not b:
        return 0.
    x = sum((Counter(a) & Counter(b)).values())
    if not x:
        return 0.
    p, r = x / len(a), x / len(b)
    return 1.25 * p * r / (.25 * p + r)


def _vh(r, s, c):
    a, b = _tok(s), _tok(r.get('ground_truth_answer', ''))
    q = .65 * _f(a, b) + .35 * _f(list(zip(a, a[1:])), list(zip(b, b[1:]))) >= float(c.chat_threshold)
    return q, 'passed' if q else 'failed'


def verify(x, c):
    r, s = x
    d = str(r.get('domain', '')).lower()
    if d == 'code':
        return _vc(r, s, c)
    if d == 'math':
        return _vm(r, s)
    if d in ('science', 'mc'):
        return _vs(r, s)
    if d == 'chat' and c.chat:
        return _vh(r, s, c)
    return False, 'disabled'


def verify_many(x, c):
    if not x:
        return []
    p = ThreadPoolExecutor(max_workers=min(int(c.workers), len(x)))
    m = {p.submit(verify, v, c): i for i, v in enumerate(x)}
    d, n = wait(m, timeout=float(c.timeout) + 1)
    z = [(False, 'timeout')] * len(x)
    for f in d:
        try:
            z[m[f]] = f.result()
        except Exception:
            z[m[f]] = (False, 'checker_error')
    for f in n:
        f.cancel()
    p.shutdown(wait=False, cancel_futures=True)
    return z
