import json
import sys
import unittest

sys.path.append("/opt/tritonserver/backends/vllm/utils")
from vllm_backend_utils import TritonSamplingParams


class _Logger:
    def log_error(self, msg):
        raise AssertionError(msg)


class LogitBiasTest(unittest.TestCase):
    def _parse(self, params):
        return TritonSamplingParams.from_dict(json.dumps(params), _Logger())

    def test_logit_bias_keys_are_coerced(self):
        sp = self._parse({"logit_bias": {"42": "0.5"}})
        self.assertEqual(sp.logit_bias, {42: 0.5})
        (token,) = sp.logit_bias
        self.assertIsInstance(token, int)
        self.assertIsInstance(sp.logit_bias[token], float)

    def test_null_logit_bias_is_preserved(self):
        self.assertIsNone(self._parse({"logit_bias": None}).logit_bias)


if __name__ == "__main__":
    unittest.main()
