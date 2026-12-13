import contextlib
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from .stream_demo import generate_stream, ConsoleStream, drain_lines
from .e2e_accuracy import aggregate_status, display_text

class Engine:
    def __init__(self, batches):
        self.batches=list(batches);self.added=[];self.running=False
    def has_unfinished_requests(self):return bool(self.batches) if self.running else False
    def add_request(self,rid,prompt,param):self.added.append((rid,prompt,param));self.running=True
    def step(self):return self.batches.pop(0)

def output(i,text,ids,done=False):
    return NS(request_id=f'lighthead-demo-{i}',outputs=[NS(text=text,token_ids=ids)],finished=done)

class StreamTests(unittest.TestCase):
    def test_real_incremental_outputs_and_final_order(self):
        e=Engine([[output(0,'Hel',[1]),output(1,'日',[2])],[output(1,'日本',[2,3],True)],[output(0,'Hello',[1,4],True)]])
        ev=[];params=[NS(),NS()]
        def emit(x):
            self.assertEqual(len(e.added),2)
            ev.append((len(e.batches),x))
        r=generate_stream(e,[[9],[8]],params,emit,'CUMULATIVE')
        self.assertEqual([x.outputs[0].text for x in r],['Hello','日本'])
        self.assertEqual([x[1]['text'] for x in ev if x[1]['kind']=='delta'],['Hel','日','本','lo'])
        self.assertEqual(next(x[0] for x in ev if x[1]['kind']=='delta'),2)
        self.assertTrue(all(p.output_kind=='CUMULATIVE' for p in params))
    def test_revision_not_appended(self):
        e=Engine([[output(0,'x',[1])],[output(0,'y',[1,2],True)]]);ev=[]
        generate_stream(e,[[9]],[NS()],ev.append,'C')
        self.assertEqual([x['text'] for x in ev if x['kind']=='revision'],['y'])
    def test_missing_finish_rejected(self):
        e=Engine([[output(0,'x',[1])]])
        with self.assertRaises(RuntimeError):generate_stream(e,[[9]],[NS()],lambda x:None,'C')
    def test_unknown_request_rejected(self):
        e=Engine([[output(1,'x',[1],True)]])
        with self.assertRaises(RuntimeError):generate_stream(e,[[9]],[NS()],lambda x:None,'C')
    def test_console_contiguous(self):
        s=io.StringIO();c=ConsoleStream('Stock',display_text)
        with contextlib.redirect_stdout(s):
            for text in ['Hello',' world','!']:
                c.event(dict(kind='delta',request=0,text=text))
            c.event(dict(kind='finish',request=0,tokens=3))
        self.assertIn('Hello world!\n',s.getvalue())
    def test_partial_line_not_consumed(self):
        f=io.StringIO('one\npartial');seen=[]
        self.assertEqual(drain_lines(f,seen.append),1)
        self.assertEqual(seen,['one\n']);self.assertEqual(f.read(),'partial')
    def test_single_pair_status(self):
        self.assertEqual(aggregate_status([dict(mode='speed',status='PASS')],1),'PASS_SINGLE_PAIR')
        self.assertEqual(aggregate_status([dict(mode='speed',status='PASS')],2),'INCOMPLETE')
        self.assertEqual(aggregate_status([dict(mode='speed',status='MISMATCH')],1),'MISMATCH')
    def test_full_repeat_status(self):
        self.assertEqual(aggregate_status([dict(mode='stock',status='PASS'),dict(mode='speed',status='PASS')],2),'PASS')
    def test_demo_defaults(self):
        import runpy
        mod=runpy.run_path('scripts/demo_match.py');fn=mod['demo']
        with patch.dict(fn.__globals__,{'main':lambda argv,demo:(argv,demo)}):args,demo=fn([])
        self.assertTrue(demo);self.assertIn('--stream',args)
        for key in ['--stock-repeats','--speed-repeats','--batch-sizes','--max-m']:
            self.assertEqual(args[args.index(key)+1],'1')

if __name__=='__main__':unittest.main()
