"""Regression tests for readable live output, independent of GPU/vLLM."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .stream_demo import OrderedConsoleStream
from .e2e_accuracy import display_text, print_verdict, run_worker, quiet_workloads


def events():
    return [dict(kind='start',request=0,count=2),dict(kind='start',request=1,count=2),
            dict(kind='delta',request=0,text='Hello'),dict(kind='delta',request=1,text='日'),
            dict(kind='delta',request=0,text=' world'),dict(kind='delta',request=1,text='本語'),
            dict(kind='finish',request=1,tokens=2),dict(kind='delta',request=0,text='!'),
            dict(kind='finish',request=0,tokens=3)]


class CleanConsoleTests(unittest.TestCase):
    def test_ordered_live_and_buffered_text(self):
        out=io.StringIO();c=OrderedConsoleStream('LightHead',display_text)
        with contextlib.redirect_stdout(out):
            for e in events()[:6]:c.event(e)
            self.assertIn('Hello world',out.getvalue())
            self.assertNotIn('日本語',out.getvalue())
            for e in events()[6:]:c.event(e)
        s=out.getvalue()
        self.assertIn('Hello world!\n',s)
        self.assertIn('日本語\n',s)
        self.assertLess(s.index('Hello world!'),s.index('日本語'))
        self.assertEqual(s.count('Request 1/2'),1)
        self.assertEqual(s.count('Request 2/2'),1)
        self.assertEqual(c.next,2)
    def test_multiple_waves(self):
        out=io.StringIO();c=OrderedConsoleStream('Stock',display_text)
        with contextlib.redirect_stdout(out):
            for _ in range(2):
                for e in events():c.event(e)
        self.assertEqual(out.getvalue().count('Hello world!'),2)
        self.assertEqual(out.getvalue().count('日本語'),2)
    def test_heading_before_start_not_repeated(self):
        out=io.StringIO();c=OrderedConsoleStream('Stock',display_text,heading_printed=True)
        with contextlib.redirect_stdout(out):
            print('--- Stock ---')
            for e in [dict(kind='start',request=0,count=1),dict(kind='delta',request=0,text='Hello'),dict(kind='finish',request=0,tokens=1)]:c.event(e)
        self.assertEqual(out.getvalue(),'--- Stock ---\nHello\n')
    def test_quiet_worker_keeps_actual_stream_and_hides_logs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=root/'config.json';log=root/'worker.log';ev=root/'stream.jsonl'
            config.write_text('{"mode":"speed"}')
            # Use a real subprocess; substitute only the worker command with a
            # tiny CPU event producer exercising mixed stdout/stderr and JSONL.
            code='import sys,time\nfrom pathlib import Path\n'+ \
                'print("MODEL LOAD LOG",flush=True)\n'+ \
                'with Path('+repr(str(ev))+').open("a") as f:\n'+ \
                ' for line in '+repr([json.dumps(e)+'\n' for e in events()])+':\n'+ \
                '  f.write(line);f.flush();time.sleep(.01)\n'+ \
                '  print("INTERNAL LOG",file=sys.stderr,flush=True)\n'+ \
                'print("SHUTDOWN LOG",flush=True)\n'
            popen=subprocess.Popen
            def fake(cmd,**kw):return popen([sys.executable,'-u','-c',code],**kw)
            out=io.StringIO()
            with patch('lighthead.research.e2e_accuracy.subprocess.Popen',side_effect=fake),contextlib.redirect_stdout(out):
                rc=run_worker(config,log,show_progress=False,stream=True)
            self.assertEqual(rc,0)
            self.assertIn('Hello world!',out.getvalue());self.assertIn('日本語',out.getvalue())
            self.assertNotIn('LOG',out.getvalue());self.assertNotIn('Worker log',out.getvalue())
            self.assertIn('MODEL LOAD LOG',log.read_text());self.assertIn('INTERNAL LOG',log.read_text());self.assertIn('SHUTDOWN LOG',log.read_text())
    def test_setup_logs_redirected(self):
        def source():
            print('setup stdout');print('setup stderr',file=sys.stderr);yield 1
        with tempfile.TemporaryDirectory() as d:
            log=Path(d)/'setup.log';out=io.StringIO();err=io.StringIO()
            with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):self.assertEqual(list(quiet_workloads(source(),log)),[1])
            self.assertEqual(out.getvalue()+err.getvalue(),'');self.assertIn('setup stdout',log.read_text());self.assertIn('setup stderr',log.read_text())
    def verdict(self,status='PASS',a=None,b=None,fast=3):
        a=a or dict(texts=['hello','日本語'],tokens=[[1,2],[3,4]])
        b=b or a
        row=dict(status=status,mode='speed',total_tokens=4,matching_token_positions=sum(x==y for p,q in zip(a['tokens'],b['tokens']) for x,y in zip(p,q)),total_sequences=2,exact_text_sequences=sum(x==y for x,y in zip(a['texts'],b['texts'])),compact_fast_tokens=fast)
        out=io.StringIO()
        with contextlib.redirect_stdout(out):print_verdict(row,a,b)
        return out.getvalue()
    def test_clear_match_and_separate_acceleration(self):
        s=self.verdict()
        self.assertIn('RESULT: EXACT MATCH (PASS)',s);self.assertIn('2/2 responses identical (100.00%)',s);self.assertIn('4/4 positions identical (100.00%)',s);self.assertIn('3 accelerated tokens; separate from match count',s)
    def test_mismatch(self):
        s=self.verdict('MISMATCH',b=dict(texts=['hello','違う'],tokens=[[1,2],[3,9]]))
        self.assertIn('RESULT: NOT IDENTICAL (FAIL)',s);self.assertIn('First differing token (0-based): 1; Stock=4; LightHead=9',s)
        self.assertIn('3/4 positions identical (75.00%)',s)
    def test_incomplete_not_pass_even_when_text_identical(self):
        s=self.verdict('INCOMPLETE',fast=0)
        self.assertIn('RESULT: INCOMPLETE (NOT PASSED)',s);self.assertIn('NOT USED',s);self.assertNotIn('EXACT MATCH (PASS)',s)


if __name__=='__main__':unittest.main()
