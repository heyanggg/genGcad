"""Stdlib checks: selection is real, strict and never overwrites primary data."""
import unittest
from tools.fr_mt_parameter_variant import choose, variant_name, fresh, inside, ROOT
import tempfile
from pathlib import Path


class VariantTests(unittest.TestCase):
    def row(self,p,f1):
        return dict(percentile=p,metrics=dict(f1_score=f1))

    def test_strict_interval(self):
        rows=[self.row(99,.99),self.row(98,.9836065573770492),self.row(95,.97),self.row(90,.9326)]
        self.assertEqual(choose(rows)['percentile'],95)

    def test_highest_actual_f1(self):
        self.assertEqual(choose([self.row(90,.95),self.row(95,.97)])['percentile'],95)

    def test_same_metric_smallest_change(self):
        self.assertEqual(choose([self.row(90,.97),self.row(95,.97)])['percentile'],95)

    def test_no_fit_no_invented_result(self):
        with self.assertRaises(ValueError): choose([self.row(99,.99)])

    def test_safe_name(self):
        self.assertEqual(variant_name(97.5),'p97-5')

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError): fresh(Path(folder))

    def test_no_escape(self):
        for value in ('../escape','C:/other','/tmp'):
            with self.assertRaises(ValueError): inside(ROOT,value)


if __name__=='__main__': unittest.main()
