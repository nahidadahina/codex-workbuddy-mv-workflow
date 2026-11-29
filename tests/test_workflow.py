import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from workflow import MANIFEST, register, scan


class HandoffTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "paper-lantern"
        self.folder.mkdir()
        self.video = self.folder / "final_video.mp4"
        subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-nostdin",
                        "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=10",
                        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1",
                        "-c:v", "mpeg4", "-c:a", "aac", str(self.video)], check=True)
        self.log = self.folder / "check_log.txt"
        self.log.write_text("GENERATE_SUCCESS\n", encoding="utf-8")

    def song(self):
        return next(i for i in scan(self.root) if i["folder"] == self.folder.name)

    def test_unregistered_then_idempotent_registration(self):
        self.assertEqual(self.song()["result"], "OK")
        self.assertTrue(register(self.root, self.folder.name, "demo")["registered"])
        before = (self.root / MANIFEST).read_bytes()
        self.assertFalse(register(self.root, self.folder.name, "demo")["registered"])
        self.assertEqual(before, (self.root / MANIFEST).read_bytes())
        self.assertEqual(self.song()["video_generation_model"], "demo")

    def test_fingerprint_mismatch(self):
        register(self.root, self.folder.name, "demo")
        with self.video.open("ab") as f:
            f.write(b"changed")
        self.assertEqual(self.song()["result"], "MANUAL_REVIEW_FINGERPRINT")

    def test_corrupt_media_and_failure_marker(self):
        self.video.write_bytes(b"invalid mp4")
        self.assertEqual(self.song()["result"], "DECODE_OR_STREAM_FAILURE")
        self.log.write_text("GENERATE_SUCCESS\nGENERATE_FAILED", encoding="utf-8")
        self.assertEqual(self.song()["result"], "CHECK_LOG_INELIGIBLE")

    def test_platforms_are_independent(self):
        state = {"batch_id": "example", "platforms": {
            "douyin": {"status": "PUBLISHED"}, "xiaohongshu": {"status": "DRAFT"}}}
        (self.folder / "codex_multi_confirmation_state.json").write_text(json.dumps(state))
        row = self.song()
        self.assertEqual(row["batch_id"], "example")
        self.assertEqual(list(row["platforms"].values()), ["SKIP_PUBLISHED",
                         "RECONCILE_EXISTING_STATE", "CHECK_LEDGERS_ACCOUNT_AND_DRAFTS"])
