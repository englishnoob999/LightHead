"""Live E2E output from the synchronous vLLM engine, not replayed text."""
import json
from pathlib import Path


def generate_stream(engine, prompts, params, emit, cumulative_kind):
    """Submit the whole wave before stepping, preserving concurrent scheduling.

    The final objects are the actual cumulative vLLM RequestOutputs; callers
    retain the usual prompt/length/trace checks. No text is re-tokenized.
    """
    if len(prompts) != len(params) or not prompts or engine.has_unfinished_requests():
        raise RuntimeError('streaming requires an idle engine and aligned requests')
    ids = [f'lighthead-demo-{i}' for i in range(len(prompts))]
    indices = {rid: i for i, rid in enumerate(ids)}
    for rid, prompt, param in zip(ids, prompts, params):
        param.output_kind = cumulative_kind
        # vLLM V1 returns external request IDs in RequestOutput, even when
        # internally assigning a separate randomized engine ID.
        engine.add_request(rid, dict(prompt_token_ids=prompt), param)
    previous = [''] * len(ids)
    final = {}
    for i in range(len(ids)):
        emit(dict(kind='start', request=i, count=len(ids)))
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.request_id not in indices or len(out.outputs) != 1:
                raise RuntimeError('unexpected streaming request/output')
            i = indices[out.request_id]
            if i in final:
                raise RuntimeError('output received after request finished')
            text = out.outputs[0].text
            old = previous[i]
            if text != old:
                if text.startswith(old):
                    emit(dict(kind='delta', request=i, text=text[len(old):]))
                else:
                    # Do not misrepresent a detokenizer revision as an append.
                    emit(dict(kind='revision', request=i, text=text))
                previous[i] = text
            if out.finished:
                final[i] = out
                emit(dict(kind='finish', request=i, tokens=len(out.outputs[0].token_ids)))
    if len(final) != len(ids):
        raise RuntimeError('stream ended before every request completed')
    return [final[i] for i in range(len(ids))]


def append_event(path, event):
    # Separate from worker stdout so spawned worker logging cannot corrupt text.
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(event, ensure_ascii=True)+'\n')
        f.flush()


class ConsoleStream:
    def __init__(self, label, escape):
        self.label, self.escape = label, escape
        self.active = None
        self.line_open = False

    def break_line(self):
        if self.line_open:
            print(flush=True)
            self.line_open = False
        self.active = None

    def log(self, line):
        self.break_line()
        print(self.escape(line.rstrip('\r\n')), flush=True)

    def event(self, e):
        i = e['request'] + 1
        k = e['kind']
        if k == 'start':
            self.log(f'[{self.label}] Request {i}/{e["count"]}: generation started')
        elif k in ('delta', 'revision'):
            if self.active != i or k == 'revision':
                self.break_line()
                print(f'[{self.label} / Request {i}]' + (' (revised text)' if k == 'revision' else ''), flush=True)
                self.active = i
            text = self.escape(e['text'])
            print(text, end='', flush=True)
            self.line_open = not text.endswith('\n')
        elif k == 'finish':
            self.log(f'[{self.label}] Request {i} complete ({e["tokens"]} tokens)')
        else:
            raise ValueError('invalid streaming event')


class OrderedConsoleStream:
    """Display one request at a time without changing concurrent decoding.

    The first request streams live; other requests accumulate their actual
    deltas until their turn. A completed buffered request is printed at once,
    never replayed with artificial delays. No logs interrupt a text block.
    """
    def __init__(self, label, escape, heading_printed=False):
        self.label, self.escape = label, escape
        self.rows = []
        self.next = 0
        self.started = False
        self.line_open = False
        self.displaying = False
        self.heading_printed = heading_printed

    def break_line(self):
        if self.line_open:
            print(flush=True)
        self.line_open = False

    def _text(self, text):
        if text:
            print(self.escape(text), end='', flush=True)
            self.line_open = not text.endswith('\n')

    def _advance(self):
        while self.next < len(self.rows):
            r = self.rows[self.next]
            if not r['started']:
                return
            if not self.displaying:
                if not self.heading_printed:
                    print(f'\n--- {self.label}' + (f' | Request {self.next+1}/{len(self.rows)}' if len(self.rows)>1 else '') + ' ---', flush=True)
                self.heading_printed = False
                self.displaying = True
                self._text(r['text'])
                r['shown'] = r['text']
            elif r['text'] != r['shown']:
                if r['text'].startswith(r['shown']):
                    self._text(r['text'][len(r['shown']):])
                else:
                    self.break_line()
                    print('[Revised output]', flush=True)
                    self._text(r['text'])
                r['shown'] = r['text']
            if not r['done']:
                return
            self.break_line()
            self.next += 1
            self.displaying = False

    def event(self, e):
        i, k = e['request'], e['kind']
        if k == 'start' and i == 0:
            if self.next != len(self.rows):
                raise RuntimeError('new wave before previous stream completed')
            self.rows = [dict(started=False, text='', shown='', done=False) for _ in range(e['count'])]
            self.next = 0
        if not 0 <= i < len(self.rows):
            raise RuntimeError('invalid stream request index')
        r = self.rows[i]
        if k == 'start':
            if r['started']:raise RuntimeError('duplicate stream start')
            r['started'] = True
            self.started = True
        elif not r['started'] or r['done']:
            raise RuntimeError('stream event outside active request')
        elif k == 'delta':
            r['text'] += e['text']
        elif k == 'revision':
            r['text'] = e['text']
        elif k == 'finish':
            r['done'] = True
        else:
            raise ValueError('invalid streaming event')
        self._advance()


def drain_lines(f, callback, final=False):
    """Tail append-only files without consuming partially written records."""
    n = 0
    while True:
        pos = f.tell()
        line = f.readline()
        if not line:
            break
        if not line.endswith('\n') and not final:
            f.seek(pos)
            break
        callback(line)
        n += 1
    return n
