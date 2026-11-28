"""The settings writer must produce a .env that bash and python-dotenv read identically."""
import os
import stat
import subprocess
import tempfile
import unittest

from web.env_store import format_env_value, read_env_values, write_env_values

TRICKY_VALUES = {
    "PLAIN": "q8_0",
    "URL": "http://127.0.0.1:8080",
    "PATH_WITH_SPACE": "/home/user/story teller/models/model.gguf",
    "HASH": "abc#def",
    "DOLLAR": "pa$$word",
    "SINGLE_QUOTE": "it's here",
    "DOUBLE_QUOTE": 'say "hi"',
    "BACKSLASH": r"C:\models\x.gguf",
    "EQUALS": "a=b=c",
    "EMPTY": "",
    "BOOL": True,
    "INT": 999,
}


def _bash_values(path, keys):
    script = 'set -a; source "$1"; set +a; for k in "${@:2}"; do printf "%s\\0" "${!k}"; done'
    out = subprocess.run(["bash", "-c", script, "bash", path, *keys],
                         check=True, capture_output=True, text=True).stdout
    return dict(zip(keys, out.split("\0")[:-1]))


class EnvStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, ".env")

    def test_round_trip_matches_bash_and_dotenv(self):
        with open(self.path, "w") as f:
            f.write("# header comment\nKEEP=1\nPATH_WITH_SPACE=old\n")
        write_env_values(self.path, TRICKY_VALUES)
        expected = {k: ("true" if v is True else str(v)) for k, v in TRICKY_VALUES.items()}

        dotenv_side = read_env_values(self.path)
        bash_side = _bash_values(self.path, list(expected))
        for key, value in expected.items():
            self.assertEqual(dotenv_side[key], value, key)
            self.assertEqual(bash_side[key], value, key)

        text = open(self.path).read()
        self.assertTrue(text.startswith("# header comment\nKEEP=1\n"))
        self.assertEqual(text.count("PATH_WITH_SPACE="), 1)

    def test_file_is_private(self):
        write_env_values(self.path, {"GROQ_API_KEY": "secret"})
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_unsafe_values_are_rejected(self):
        for value in ("line\nbreak", "it's $HOME", "back\\slash `cmd`"):
            with self.assertRaises(ValueError):
                format_env_value(value)


if __name__ == "__main__":
    unittest.main()
