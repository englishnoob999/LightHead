"""CPU-only tests for the console display, without generation or GPU claims."""
import contextlib
import io
import unittest
import tempfile
from pathlib import Path
from lighthead.research.e2e_accuracy import display_text, print_generations, print_reference, last_log_line


class DemoDisplayTests(unittest.TestCase):
    def pair(self, text='Actual generated text.\n日本語。', tokens=None):
        return dict(requests=[dict(seed=44,prompt=[1,2])], texts=[text], tokens=[tokens or [3,4]])

    def render(self, base, actual, name='speed1', tokenizer=None):
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            print_generations(base,actual,name,2,1,tokenizer)
        return out.getvalue()

    def test_reference_is_visible_before_comparison(self):
        out=io.StringIO()
        with contextlib.redirect_stdout(out):print_reference(self.pair(),2,1)
        self.assertIn(self.pair()['texts'][0],out.getvalue())
        self.assertIn('not compared yet',out.getvalue())
        self.assertNotIn('MATCH',out.getvalue())

    def test_last_log_line(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'worker.log';p.write_text('first\nlast\n\n')
            self.assertEqual(last_log_line(p),'last')
            p.write_text('');self.assertIn('no log yet',last_log_line(p))

    def test_actual_text_shown_twice(self):
        base=self.pair()
        out=self.render(base,base)
        self.assertEqual(out.count(base['texts'][0]),2)
        self.assertIn('Stock (reference)',out)
        self.assertIn('LightHead (speed1)',out)
        self.assertIn('Text: MATCH | Token IDs: MATCH (2/2)',out)

    def test_different_token_even_when_text_matches(self):
        out=self.render(self.pair(),self.pair(tokens=[3,9]))
        self.assertIn('Text: MATCH | Token IDs: DIFFERENT (1/2)',out)
        self.assertIn('zero-based): 1; Stock=4; LightHead=9',out)

    def test_text_not_normalized(self):
        out=self.render(self.pair('hello'),self.pair('hello '))
        self.assertIn('Text: DIFFERENT | Token IDs: MATCH',out)

    def test_terminal_controls_escaped(self):
        self.assertEqual(display_text('日本語\n\x1b[2J\r'), '日本語\n\\x1b[2J\\r')

    def test_request_alignment(self):
        a=self.pair();b=self.pair();b['requests'][0]['seed']=45
        with self.assertRaises(ValueError):self.render(a,b)

    def test_prompt_decoded_from_actual_ids(self):
        class Tokenizer:
            def decode(self, ids, **kw):
                assert ids==[1,2] and not kw['skip_special_tokens']
                return 'Prompt from IDs'
        a=self.pair()
        self.assertIn('Prompt from IDs',self.render(a,a,tokenizer=Tokenizer()))


if __name__=='__main__':unittest.main()
