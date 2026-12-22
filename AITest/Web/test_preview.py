"""Regression checks for the standalone walkthrough (no browser required)."""
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from AITest.Integration.test_workflow import running
from tools.interior.preview import Preview
from tools.interior.frames import parse_view


class WalkthroughPreview(unittest.TestCase):
    def test_frame_validation(self):
        sample = "exLiving,8.68,1.6,4.82,2.31,-0.34,960,610,0"
        self.assertEqual(parse_view(sample)[-3:], (960, 610, 0))
        for value in ("missing", sample.replace("exLiving", "other"),
                      sample.replace("8.68", "nan"), sample.replace("960", "65536"),
                      sample.replace("610", "-1"), sample[:-1] + "2"):
            with self.assertRaises(ValueError):
                parse_view(value)

    @patch("tools.interior.preview.frame", return_value=b"test-frame")
    def test_frames_only_in_example_viewer(self, draw):
        with running(ThreadingHTTPServer(("127.0.0.1", 0), Preview)) as host:
            path = host + "/frame.jpg?exLiving,8,1.6,5,2,-0.3,800,500,0"
            for url, code in ((host + "/api/state", 404), (path, 403)):
                with self.assertRaises(HTTPError) as error:
                    urlopen(url)
                self.assertEqual(error.exception.code, code)
            draw.assert_not_called()
            with urlopen(Request(path, headers={"X-iRoom-Tour": "1"})) as reply:
                self.assertEqual(reply.headers.get_content_type(), "image/jpeg")
                self.assertEqual(reply.read(), b"test-frame")
            draw.assert_called_once()
