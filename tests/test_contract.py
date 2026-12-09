import json
import tempfile
import unittest
from pathlib import Path

from closure_judge import contract
from closure_judge.families import toy


class Contract(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = toy.make_case(Path(self._tmp.name))

    def changed(self, edit):
        record = json.loads(self.path.read_text())
        edit(record)
        self.path.write_text(json.dumps(record))
        return self.path

    def test_valid_record_loads(self):
        self.assertEqual(contract.load_case(self.path)["name"], "toy_ring")

    def test_missing_top_level_key_is_refused(self):
        with self.assertRaises(contract.ContractError):
            contract.load_case(self.changed(lambda r: r.pop("group")))

    def test_unknown_top_level_key_is_refused(self):
        with self.assertRaises(contract.ContractError):
            contract.load_case(self.changed(lambda r: r.update(version=1)))

    def test_extra_key_inside_problem_is_accepted(self):
        case = contract.load_case(self.changed(lambda r: r["problem"].update(extra=1)))
        self.assertEqual(case["problem"]["extra"], 1)

    def test_zero_excursion_is_refused(self):
        with self.assertRaises(contract.ContractError):
            contract.load_case(self.changed(lambda r: r["scored"]["scale"].update(excursion=0)))

    def test_changed_reference_file_is_refused(self):
        case = contract.load_case(self.path)
        with open(contract.find_reference(case), "ab") as f:
            f.write(b"x")
        with self.assertRaises(contract.ContractError):
            contract.load_reference(case)


if __name__ == "__main__":
    unittest.main()
