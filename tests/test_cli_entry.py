"""Public CLI help and agent error handling."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from unittest import TestCase

from tinghua.draw_cli import main


class CliEntry(TestCase):
    def invoke(self, *args, status=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                main(args)
            except SystemExit as exc:
                self.assertEqual(exc.code, status, err.getvalue())
            else:
                self.assertEqual(status, 0)
        self.assertEqual(out.getvalue() if status else err.getvalue(), '')
        return err.getvalue() if status else out.getvalue()

    def test_agent_usage_errors(self):
        for args in [('--unknown',), ('--request',), ('--output',), ('--sch',),
                     ('--schema', '--allow'), ('--schema', '--allow-accep'),
                     ('--req', 'x.json'), ('--out', 'x.png'), ('work.th', 'extra'), ('--he',)]:
            with self.subTest(args=args):
                error = self.invoke('agent', *args, status=2)
                self.assertEqual(len(error.splitlines()), 1)
                data = json.loads(error)
                self.assertEqual(data['error'], 'UsageError')
                self.assertTrue(data['message'])

    def test_agent_accept_is_explicit(self):
        for flags in [(), ('--allow-accept',)]:
            response = json.loads(self.invoke('agent', '--schema', *flags))
            self.assertEqual('accept' in [t['name'] for t in response['tools']], bool(flags))

    def test_missing_work_stays_a_request_error(self):
        error = json.loads(self.invoke('agent', status=1))
        self.assertEqual(error['error'], 'ValueError')

    def test_help_and_non_agent_errors_stay_readable(self):
        help_text = self.invoke('--help')
        for example in ('tinghua demo', 'tinghua export', 'tinghua agent --schema', 'tinghua desk'):
            self.assertIn(example, help_text)
        self.assertIn('--allow-accept', self.invoke('agent', '--help'))
        self.assertIn('tinghua new', self.invoke('new', status=2))
