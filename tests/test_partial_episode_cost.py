import unittest
from unittest.mock import AsyncMock, patch

import httpx
import tinker

from studybench.train import episode


class PartialEpisodeCostTest(unittest.IsolatedAsyncioTestCase):
    async def test_failure_after_a_completed_search_preserves_known_usage(self):
        ep = episode.Episode(episode.opening("commerce", "When does the shop open?", 1))
        ep.calls.append(episode.Call([1] * 12, [2, 3, 4], [-1.0] * 3, False, True))
        ep.messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "one",
                            "type": "function",
                            "function": {"name": "glob", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "one", "content": "1 file"},
            ]
        )
        ep.tool_calls = 1
        sampler = AsyncMock()
        sampler.sample.side_effect = tinker.APIError(
            "unavailable", httpx.Request("POST", "https://example.invalid"), body=None
        )
        with patch.object(
            episode.render, "conversation", return_value=([1, 2, 3], None)
        ):
            args = (sampler, "commerce", "When does the shop open?", 1, 1000, 65536)
            actual = await episode.play(*args, prefix=ep, record_api_errors=True)
            with self.assertRaises(tinker.APIError):
                await episode.play(*args, prefix=ep)
        self.assertEqual(actual.failed, "APIError")
        self.assertEqual(actual.tool_calls, 1)
        self.assertEqual(actual.cost, 5)
        self.assertEqual(actual.answer, "")
