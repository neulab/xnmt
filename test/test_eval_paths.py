import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from xnmt import events
from xnmt.eval.tasks import AccuracyEvalTask, DecodingEvalTask


class TestEvalPaths(unittest.TestCase):
  def setUp(self):
    events.clear()

  def test_expand_hypothesis_path(self):
    with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}):
      for task_class in (AccuracyEvalTask, DecodingEvalTask):
        with self.subTest(task=task_class.__name__):
          kwargs = {"ref_file": "reference"} if task_class == AccuracyEvalTask else {}
          task = task_class(src_file="source", hyp_file="~/output/hyps",
                            model=SimpleNamespace(inference=None), **kwargs)
          self.assertEqual(os.path.normpath(task.hyp_file), os.path.join(home, "output", "hyps"))

  def test_preserve_literal_tilde_in_filename(self):
    task = DecodingEvalTask(src_file="source", hyp_file="out/hyp~", model=SimpleNamespace(inference=None))
    self.assertEqual(task.hyp_file, "out/hyp~")
