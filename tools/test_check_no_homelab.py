"""tools/check_no_homelab.py: the guard that keeps private addresses and site-specific names out of this public repository.

The words the guard refuses are stored only as hashes, so this test cannot name them.  It checks the mechanism (addresses,
GPU UUIDs, home directories, a word added through the hash set) and, when STRATA_HOMELAB_TERMS points at a private file with one
refused term per line, that every one of those terms is refused (the maintainers run it that way; CI skips that part).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_no_homelab as g  # noqa: E402


def diff(path, *added):
    return "diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -0,0 +1 @@\n" % (path, path, path, path) + "".join("+%s\n" % a for a in added)


class Guard(unittest.TestCase):
    def test_private_addresses_fail(self):
        for ip in ("192.168." + "1.20", "10.0.0.5", "172.16.4.9", "172.31.255.1", "169.254.1.1"):
            self.assertTrue(g.scan(diff("docs/x.md", "connect to %s:7840" % ip)), ip)

    def test_documentation_addresses_pass(self):
        for ip in ("192.0.2.10", "198.51.100.7", "203.0.113.9", "127.0.0.1"):
            self.assertEqual(g.scan(diff("docs/x.md", "connect to %s:7840" % ip)), [], ip)

    def test_real_gpu_uuid_fails_placeholder_passes(self):
        self.assertTrue(g.scan(diff("a.sh", "CUDA_VISIBLE_DEVICES=GPU-1a2b3c4d-1111-2222-3333-444455556666")))
        self.assertEqual(g.scan(diff("a.sh", "CUDA_VISIBLE_DEVICES=GPU-00000000-0000-0000-0000-000000000000")), [])

    def test_home_directory_of_a_named_user_fails(self):
        self.assertTrue(g.scan(diff("a.sh", "cd /home/alice/strata")))
        self.assertEqual(g.scan(diff("a.sh", "cd /home/<user>/strata")), [])

    def test_site_word_from_the_hash_set_fails(self):
        probe = "zzprobeword"
        g.SITE_HASHES = g.SITE_HASHES | {g.digest(probe)}
        try:
            self.assertEqual(g.scan(diff("docs/x.md", "the %s host" % probe.upper())), [("docs/x.md", "site-specific word", probe)])
        finally:
            g.SITE_HASHES = g.SITE_HASHES - {g.digest(probe)}

    def test_only_added_lines_count(self):
        removed = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +0,0 @@\n-old 10.1.2.3\n"
        self.assertEqual(g.scan(removed), [])

    def test_homelab_ok_marker_allows_a_line(self):
        self.assertEqual(g.scan(diff("docs/x.md", "fixture 10.1.2.3 homelab-ok")), [])

    def test_the_guard_files_are_skipped(self):
        self.assertEqual(g.scan(diff("tools/check_no_homelab.py", "10.1.2.3")), [])

    def test_clean_text_passes(self):
        self.assertEqual(g.scan(diff("docs/x.md", "Run `strata --expert-server --listen 192.0.2.10:7840` on <expert-host-1> with ~/models.")), [])

    def test_private_terms_file(self):
        path = os.environ.get("STRATA_HOMELAB_TERMS")
        if not path:
            self.skipTest("STRATA_HOMELAB_TERMS not set")
        terms = [t.strip() for t in open(path, encoding="utf-8") if t.strip()]
        self.assertGreaterEqual(len(terms), 10)
        for t in terms:
            self.assertTrue(g.scan(diff("docs/x.md", "we run it on the %s box" % t)), t)
            self.assertTrue(g.scan(diff("docs/x.md", "ssh user@%s" % t.replace(" ", "-"))), t)


if __name__ == "__main__":
    unittest.main()
