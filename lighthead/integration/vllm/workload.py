"""Disjoint capture and live prompt banks; no random token input by default."""
import json,random
from pathlib import Path
CAPTURE_PROMPTS=[
 'Write a detailed technical guide to operating a distributed Linux inference service, with practical examples and troubleshooting.',
 '日本語で、海辺の町を舞台にした長い推理小説を書いてください。会話と情景描写を交えてください。',
 'Solve several number theory and probability exercises step by step, checking each calculation.',
 '编写一篇关于计算机系统和人工智能的详细中文文章，并给出具体例子。',
 'Write a Python module for parsing CSV files, with tests, error handling and explanations.',
 'Explain the history of astronomy in Spanish, including observations and mathematical models.',
 '日本語で分散システムの耐障害性、レプリケーション、整合性を詳しく解説してください。',
 'Describe an imaginary expedition in the Antarctic as a detailed narrative with dialogue.',
 'Explain matrix multiplication and numerical rounding errors using examples in Python and C++.',
 '用中文一步一步地解答组合数学问题，并解释每个结论。',
 'Write a long structured essay comparing renewable energy technologies and their limitations.',
 '日本語で架空の博物館の展示物について、それぞれ詳しく説明してください。',
 'Implement a small HTTP server in Python and discuss security, testing, and performance.',
 'Erkläre ausführlich die Grundlagen der Wahrscheinlichkeitsrechnung mit Beispielen.',
 'Prove several elementary inequalities and discuss counterexamples to related statements.',
 'Write a dialogue between two engineers debugging a GPU kernel, with concrete technical reasoning.',
]
LIVE_PROMPTS=[
 'Explain how database transactions work, including isolation levels and examples of anomalies.',
 '日本語で、山間の温泉街を舞台にした長編の物語を書いてください。',
 '设计一个中文教程，解释网络路由、拥塞控制和实际故障诊断。',
 'Solve a collection of algebra, geometry and combinatorics problems, showing the reasoning.',
 'Write Rust and Python examples for implementing a bounded queue with concurrent producers.',
 'Explica la evolución de los sistemas operativos en español, con ejemplos técnicos.',
 '日本語でGPUメモリ階層、キャッシュ、並列処理を具体例付きで説明してください。',
 'Write a detailed fictional travel diary of an expedition through a desert landscape.',
]

def prompts(path,default):
    x=json.loads(path.read_text()) if path else list(default)
    if not isinstance(x,list) or not x or any(not isinstance(p,str) or not p.strip() for p in x):raise ValueError('prompts must be JSON list of nonempty strings')
    return x

def load_tokenizer(model, *, trust_remote_code=False):
    # Keep model-supplied Python execution strictly opt-in.
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model),local_files_only=True,
                                         trust_remote_code=trust_remote_code)


def tokenize(tok,p,*,native_chat=False):
    if native_chat:
        # Qwen4 implements chat encoding in Python, independent of a Jinja
        # chat_template attribute. Preserve its control-token semantics.
        z=tok.apply_chat_template([{'role':'user','content':p}],tokenize=True,
                                  add_generation_prompt=True,return_dict=True)
    elif getattr(tok,'chat_template',None):
        z=tok.apply_chat_template([{'role':'user','content':p}],tokenize=True,add_generation_prompt=True)
    else:z=tok.encode(p,add_special_tokens=True)
    if hasattr(z,'input_ids'):z=z.input_ids
    if isinstance(z,dict):z=z['input_ids']
    if native_chat:
        if hasattr(z,'tolist'):z=z.tolist()
        if isinstance(z,list) and len(z)==1 and isinstance(z[0],list):z=z[0]
    if not isinstance(z,list) or not z or any(type(i)!=int for i in z):raise ValueError('tokenizer contract')
    return z

def bank_tokens(a,c,count):
    if a.random_input:
        from lighthead.integration.vllm.contract import text_config
        rng=random.Random(a.seed);return [[rng.randrange(100,min(text_config(c,performance=True)['vocab_size'],10000)) for _ in range(a.input_len)] for _ in range(count)]
    from lighthead.integration.vllm.contract import QWEN4_TYPES
    native_chat=(Path(a.model)/'tiktoken.model').is_file() and c.get('model_type') in QWEN4_TYPES
    trusted=bool(getattr(a,'trust_remote_code',False))
    if native_chat and not trusted:
        raise ValueError('Native tiktoken tokenizer requires --trust-remote-code (only for trusted checkpoints) and the tiktoken package')
    tok=load_tokenizer(a.model,trust_remote_code=trusted)
    # Native Python chat encoding may exist without a Jinja template. Do not
    # make arbitrary tiktoken vocabularies require remote-code execution.
    if not native_chat and (Path(a.model)/'tiktoken.model').is_file():
        native_chat=bool(getattr(tok,'chat_template',None))
    ps=prompts(a.prompts,LIVE_PROMPTS);bank=[]
    for i in range(count):
        text=ps[i%len(ps)]
        # Fit without inserting invalid token IDs or padding. Preserve complete chat template
        # if it fits; trim content and re-template when necessary.
        z=tokenize(tok,text,native_chat=native_chat)
        while len(z)>a.input_len and len(text)>1:
            text=text[:max(1,len(text)*3//4)];z=tokenize(tok,text,native_chat=native_chat)
        if len(z)>a.input_len:raise ValueError('input-len too small for model chat template')
        bank.append(z)
    return bank
