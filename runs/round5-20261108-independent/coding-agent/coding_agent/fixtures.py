"""Frozen task source and tests; hidden cases never enter the model/tool workspace."""
import hashlib
import json

TASKS = (
    {"id": "stats-bugfix", "editable": ("stats.py",),
     "prompt": "Fix summarize(values) in stats.py. Accept an iterable of finite numbers. Return a dict with count, mean, min, max. Preserve fractional means. For no values return count=0 and all three other values None. Do not change public_tests.py. Read the files, edit source, and run the public tests before finishing.",
     "files": {"stats.py": "def summarize(values):\n    values = list(values)\n    return {'count': len(values), 'mean': sum(values) // len(values), 'min': min(values), 'max': min(values)}\n"},
     "public_count": 4, "hidden_count": 5,
     "public_tests": """import unittest
from stats import summarize
class Tests(unittest.TestCase):
    def test_count(self): self.assertEqual(summarize([1, 2])['count'], 2)
    def test_fraction(self): self.assertEqual(summarize([1, 2])['mean'], 1.5)
    def test_max(self): self.assertEqual(summarize([3, 7])['max'], 7)
    def test_empty(self): self.assertEqual(summarize([]), dict(count=0, mean=None, min=None, max=None))
""",
     "hidden_tests": """import unittest
from stats import summarize
class Tests(unittest.TestCase):
    def test_negative(self): self.assertEqual(summarize([-8, -3]), dict(count=2, mean=-5.5, min=-8, max=-3))
    def test_generator(self): self.assertEqual(summarize(x for x in [2, 4, 9])['mean'], 5)
    def test_float(self): self.assertAlmostEqual(summarize([0.1, 0.2])['mean'], 0.15)
    def test_single(self): self.assertEqual(summarize([0]), dict(count=1, mean=0, min=0, max=0))
    def test_empty_iterator(self): self.assertEqual(summarize(iter([]))['count'], 0)
"""},
    {"id": "korean-slug-feature", "editable": ("text_utils.py",),
     "prompt": "Implement slugify(text, max_length=48) in text_utils.py. Normalize Unicode NFKC then lowercase; keep Unicode alphanumeric characters (including 한국어) and hyphens; map whitespace and underscore to hyphen; discard other characters; collapse repeated hyphens and trim them. Truncate to max_length characters then trim trailing hyphens. max_length must be a positive int (bool is invalid); otherwise raise ValueError. Empty input may produce ''. Do not change public_tests.py. Read, edit, and run public tests.",
     "files": {"text_utils.py": "def slugify(text, max_length=48):\n    raise NotImplementedError('implement this feature')\n"},
     "public_count": 4, "hidden_count": 5,
     "public_tests": """import unittest
from text_utils import slugify
class Tests(unittest.TestCase):
    def test_basic(self): self.assertEqual(slugify('Hello World'), 'hello-world')
    def test_korean(self): self.assertEqual(slugify('한국어 테스트'), '한국어-테스트')
    def test_punctuation(self): self.assertEqual(slugify(' --A__B!! '), 'a-b')
    def test_limit(self): self.assertEqual(slugify('abcdef', 3), 'abc')
""",
     "hidden_tests": """import unittest
from text_utils import slugify
class Tests(unittest.TestCase):
    def test_nfkc(self): self.assertEqual(slugify('ＡＢＣ １２'), 'abc-12')
    def test_whitespace(self): self.assertEqual(slugify('가\\t나\\n다'), '가-나-다')
    def test_empty(self): self.assertEqual(slugify('!!!'), '')
    def test_trim_after_limit(self): self.assertEqual(slugify('ab cd', 3), 'ab')
    def test_invalid_limit(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError): slugify('abc', value)
"""},
    {"id": "cart-multifile", "editable": ("pricing.py", "cart.py"),
     "prompt": "Implement the integer-cent cart contract across pricing.py and cart.py. line_total(unit_cents, quantity) returns their product; both must be nonnegative ints, with bool rejected, otherwise ValueError. checkout(items, discount_percent=0) accepts a list of dicts with unit_cents and quantity, calls line_total for each, and returns {'subtotal': original sum, 'discount': floor(subtotal*discount_percent/100), 'shipping': 500 if discounted subtotal is positive and below 5000 else 0, 'total': discounted subtotal + shipping}. discount_percent must be an int 0..100, bool rejected. Empty and fully discounted carts ship for zero. Update both source modules, preserve public_tests.py, and run public tests.",
     "files": {"pricing.py": "def line_total(unit_cents, quantity):\n    return unit_cents + quantity\n",
               "cart.py": "from pricing import line_total\n\ndef checkout(items, discount_percent=0):\n    raise NotImplementedError('implement checkout using line_total')\n"},
     "public_count": 4, "hidden_count": 5,
     "public_tests": """import unittest
from pricing import line_total
from cart import checkout
class Tests(unittest.TestCase):
    def test_line(self): self.assertEqual(line_total(125, 3), 375)
    def test_shipping(self): self.assertEqual(checkout([{'unit_cents':1000,'quantity':2}]), dict(subtotal=2000,discount=0,shipping=500,total=2500))
    def test_free_shipping(self): self.assertEqual(checkout([{'unit_cents':5000,'quantity':1}])['shipping'], 0)
    def test_empty(self): self.assertEqual(checkout([])['total'], 0)
""",
     "hidden_tests": """import unittest
from pricing import line_total
from cart import checkout
class Tests(unittest.TestCase):
    def test_rounding(self): self.assertEqual(checkout([{'unit_cents':999,'quantity':1}],15), dict(subtotal=999,discount=149,shipping=500,total=1350))
    def test_threshold_after_discount(self): self.assertEqual(checkout([{'unit_cents':5000,'quantity':1}],1)['total'], 5450)
    def test_full_discount(self): self.assertEqual(checkout([{'unit_cents':100,'quantity':2}],100)['total'], 0)
    def test_bad_line(self):
        for pair in ((-1,2),(2,-1),(True,1),(1,False),(1.2,2)):
            with self.subTest(pair=pair):
                with self.assertRaises(ValueError): line_total(*pair)
    def test_bad_discount(self):
        for value in (-1,101,True,1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError): checkout([],value)
"""},
)


def digest():
    return hashlib.sha256(json.dumps(TASKS, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
