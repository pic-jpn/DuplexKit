import asyncio
import os
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer

from duplex_kit.agent import tools, vision
from duplex_kit.agent.coordinator import AgentSession
from duplex_kit.config import DuplexKitConfig
from server.app import create_app


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.send = AsyncMock()
        self.engine = Mock()
        self.engine._get_kv_state.return_value = SimpleNamespace(
            turn_active=False, overlap_active=False, speak_in_flight=False)
        session = SimpleNamespace(closed=False, generation_epoch=2, state_lock=Lock(),
                                  vocal_buffer=SimpleNamespace(is_speaking_turn=False, interrupt_barge_in=Mock()))
        self.a = AgentSession(self.engine, session, self.send)
        self.describe = AsyncMock(return_value="エラー")
        self.vision_patch = patch.object(vision, "describe", self.describe)
        self.vision_patch.start()
        self.addCleanup(self.vision_patch.stop)
        self.a.allowed = {"analyze"}
        self.a.plan = Mock(return_value=dict(tool="analyze", query="エラー原因"))

    def tearDown(self):
        self.a.close()

    def test_private_queries(self):
        for value in ["abc@example.net", "D:\\private", "sk-123456", "０９０１２３４５６７８",
                      "api_key", "https://example.com", "password"]:
            self.assertFalse(tools.public_query(value))
        self.assertEqual(tools.public_query("Python FileNotFoundError"), "Python FileNotFoundError")

    def test_gemma_tool_decision_after_channel_end(self):
        self.engine.kv_brain.think_chat_stream.return_value = iter([
            '{}<channel|>', '{"emotion":"smile","tool":"images","query":"富士山","comment":""}'])
        plan = AgentSession.plan(self.a, "富士山の画像を検索", "", ["images"], True)
        self.assertEqual(plan["tool"], "images")
        self.assertEqual(plan["emotion"], "smile")

    async def test_consent_bound_to_snapshot(self):
        with patch.object(tools, "ask_openai", AsyncMock(return_value="answer")) as call:
            self.a.start("調べて", "original")
            async with asyncio.timeout(3):
                while not self.a.pending:
                    await asyncio.sleep(.01)
            ids, future = self.a.pending
            event = dict(type="agent.consent.resolve", allow=True, **ids)
            await self.a.handle({**event, "request_id":"wrong"})
            self.assertFalse(future.done())
            await self.a.handle(event)
            await self.a.handle(event)
            await self.a.job
            call.assert_awaited_once_with("エラー原因", "original")
            self.engine._launch_kv_tool_followup.assert_called_once()

    async def test_deny_and_stop(self):
        with patch.object(tools, "ask_openai", AsyncMock()) as call:
            self.a.policy = "deny"
            self.a.start("見て", "original")
            await self.a.job
            self.a.policy = "ask"
            self.a.start("見て", "original")
            async with asyncio.timeout(3):
                while not self.a.pending:
                    await asyncio.sleep(.01)
            self.a.stop()
            await asyncio.gather(self.a.job, return_exceptions=True)
            self.assertIsNone(self.a.pending)
            call.assert_not_called()

    def test_primary_display_single_grab(self):
        from PIL import Image
        with patch.object(vision.ImageGrab, "grab", return_value=Image.new("RGB", (1280,720))) as grab:
            data = vision.capture_screen(640)
        grab.assert_called_once_with(all_screens=False)
        self.assertTrue(data.startswith("data:image/jpeg;base64,"))

    def test_screen_intent(self):
        for text in ("この画面に出ているのは何？", "画面を見て", "今の画面を説明して",
                     "この画面には何が表示されていますか？", "画面の内容を読んで"):
            self.assertTrue(vision.requests_screen(text), text)
        for text in ("今日の天気は？", "画面を見ないで", "昨日の画面を見て", "画面を見てって言ったらどうなる？",
                     "画面が暗いです", "この画面には何も出ていない", "画面を見ていたら", "スクショの撮り方を教えて", "画面を見て、いややめて"):
            self.assertFalse(vision.requests_screen(text), text)

    async def test_snapshot_only_for_committed_voice_request(self):
        await self.a.handle(dict(type="agent.configure", voice_screen=True, size=960))
        question = "この画面に出ているのは何？"
        with patch.object(vision, "capture_screen", return_value="still") as grab:
            self.a.start(question, capture=True)
            await self.a.job
            previews = [c.args[0]["image"] for c in self.send.call_args_list if c.args[0]["type"] == "agent.screenshot"]
            self.assertEqual(previews, ["still"])
            self.describe.assert_awaited_once_with("still", self.engine.kv_brain, question)
            self.engine._launch_kv_tool_followup.assert_called_once()
            self.assertEqual(self.engine._launch_kv_tool_followup.call_args.args[2]["質問"], question)
            await self.a.handle({"type":"agent.prompt", "text":question})
            await self.a.job
            self.a.start("次の質問")
            await self.a.job
            self.a.plan.assert_called_with("次の質問", "", [], False)
            grab.assert_called_once_with(960)
            self.describe.assert_awaited_once()

    async def test_disabled_voice_screen_and_untrusted_events(self):
        await self.a.handle(dict(type="agent.configure", voice_screen=False))
        with patch.object(vision, "capture_screen") as grab:
            self.a.start("画面を見て", capture=True)
            await self.a.job
            await self.a.handle({"type":"agent.snapshot", "text":"画面を見て"})
            await self.a.handle({"type":"agent.frame", "jpeg":"bad"})
            grab.assert_not_called()

    @patch.object(vision, "capture_screen", return_value="still")
    async def test_cancel_inflight_snapshot(self, grab):
        ready = asyncio.Event()
        async def wait(*args):
            ready.set()
            await asyncio.Event().wait()
        self.describe.side_effect = wait
        await self.a.handle(dict(type="agent.configure", voice_screen=True))
        self.a.start("画面を見て", capture=True)
        await asyncio.wait_for(ready.wait(), 2)
        self.a.cancel()
        await asyncio.gather(self.a.job, return_exceptions=True)
        self.engine.kv_brain.cancel_vision.assert_called_once()
        self.a.plan.assert_not_called()

    async def test_report_only_on_request(self):
        self.a.plan.return_value = {"tool":"none"}
        self.a.write_report = Mock(return_value="Details")
        self.a.start("こんにちは")
        await self.a.job
        self.a.write_report.assert_not_called()
        self.a.start("この仕組みをレポートにまとめて")
        await self.a.job
        self.a.write_report.assert_called_once()
        self.assertEqual(self.send.call_args.args[0]["type"], "agent.report")
        self.assertEqual(self.send.call_args.args[0]["text"], "Details")

    async def test_voice_panel_commands_and_references(self):
        from duplex_kit.agent.intent import panel_action
        session = self.a.session
        await self.a.handle(dict(type="agent.configure", web=True))
        self.assertEqual(panel_action(session, "元に戻して"), "")
        rows = [dict(title="山", summary="3776メートル", url="https://example.com")]
        data = dict(answer="3776メートル", rows=rows, parts=[])
        with patch.dict(os.environ, OPENAI_API_KEY="test"), patch.object(tools, "search", return_value=data) as search:
            text = "富士山の高さをネットで調べて"
            self.a.start(text, action=panel_action(session, text))
            await self.a.job
            search.assert_called_once_with("web", "富士山の高さ")
            self.assertTrue(session.panel_open)
            for negative in ["閉じないで", "ウィンドウを閉じて", "元に戻してほしくない",
                             "もう閉じていいよって言ったらどうなる？", "レポートを閉じないで"]:
                self.assertNotEqual(panel_action(session, negative), "dismiss")
            text = "その検索結果では何メートルですか？"
            self.assertEqual(panel_action(session, text), "followup")
            self.a.start(text, action="followup")
            await self.a.job
            args = self.engine._launch_kv_tool_followup.call_args.args
            self.assertEqual(args[1], "panel_question")
            self.assertIn("3776", str(args[2]))
            search.assert_called_once()
            for phrase in ["もう閉じていいよ。", "元に戻して", "元に戻る。", "パネルを閉じてください"]:
                self.assertEqual(panel_action(session, phrase), "dismiss")
            self.a.start("元に戻して", action="dismiss")
            await self.a.job
            self.assertFalse(session.panel_open)
            self.assertIsNone(self.a.material)
            self.assertEqual(self.send.call_args.args[0]["type"], "agent.panel.dismissed")
            self.assertEqual(panel_action(session, text), "")

    async def test_report_preserves_previous_material_until_dismissed(self):
        await self.a.handle(dict(type="agent.configure", voice_screen=True))
        with patch.object(vision, "capture_screen", return_value="fixture"):
            self.a.start("画面を見て", capture=True)
            await self.a.job
        old = self.a.panel_turn
        self.a.write_report = Mock(return_value="Report body")
        self.a.start("レポートにして", action="report")
        await self.a.job
        self.assertIn("エラー", str(self.a.write_report.call_args))
        await self.a.handle({"type":"agent.panel.dismiss", "turn_id": old})
        self.assertEqual(self.a.material["内容"], "Report body")
        await self.a.handle({"type":"agent.panel.dismiss", "turn_id": self.a.panel_turn})
        self.assertIsNone(self.a.material)

    async def test_new_report_does_not_reuse_unrelated_search(self):
        self.a.material = {"内容":"富士山の高さ"}
        self.a.write_report = Mock(return_value="太陽光発電の仕組み")
        text = "太陽光発電の仕組みをレポートにまとめて"
        self.a.start(text, action="report")
        await self.a.job
        self.a.write_report.assert_called_once_with(text, None)
        self.assertEqual(self.engine._launch_kv_tool_followup.call_args.args[1], "report")

    async def test_missing_key_is_spoken_without_search(self):
        from duplex_kit.agent.intent import panel_action
        with patch.dict(os.environ, OPENAI_API_KEY="  "), patch.object(tools, "search") as search:
            await self.a.handle(dict(type="agent.configure", web=True, images=True, openai=False))
            for text, expected in [("富士山の高さをネットで調べて。", "web"),
                                   ("最近のAIニュースを調べて", "web"),
                                   ("猫の画像を探して", "images"),
                                   ("火星について調べてレポートにまとめて", "web")]:
                action = panel_action(self.a.session, text)
                self.assertEqual(action, expected)
                self.a.start(text, action=action)
                await self.a.job
                args = self.engine._launch_kv_tool_followup.call_args.args
                self.assertEqual(args[1], "agent_notice")
                self.assertIn("APIキーが設定されていない", args[2])
            search.assert_not_called()
            self.a.plan.assert_not_called()
            self.assertFalse(self.a.session.panel_open)

    async def test_openai_web_search_and_citations(self):
        citation = dict(type="url_citation", url="https://example.org/page", title="Source",
                        start_index=4, end_index=7)
        payload = {"status":"completed", "output":[
            {"type":"web_search_call", "status":"completed"},
            {"type":"message", "content":[dict(type="output_text", text="3776[1]m", annotations=[citation])]}]}
        with patch.dict(os.environ, OPENAI_API_KEY="test"), patch.object(tools.aiohttp, "ClientSession") as factory:
            post = factory.return_value.__aenter__.return_value.post = Mock()
            post.return_value = AsyncMock()
            response = post.return_value.__aenter__.return_value
            response.raise_for_status = Mock()
            response.json.return_value = payload
            data = await tools.search("web", "富士山")
            self.assertEqual(post.call_args.args[0], "https://api.openai.com/v1/responses")
            self.assertEqual(post.call_args.kwargs["json"]["tools"], [{"type":"web_search"}])
            self.assertFalse(post.call_args.kwargs["json"]["store"])
            self.assertEqual(data["answer"], "3776m")
            self.assertEqual(data["parts"][1], {"source":0})
            self.assertEqual(data["rows"][0]["url"], citation["url"])
        citation["url"] = "javascript:alert(1)"
        with self.assertRaises(ValueError):
            tools.parse_search(payload)

    async def test_web_search_async(self):
        self.a.allowed = {"web"}
        self.a.plan.return_value = dict(tool="web", query="Python 入門", emotion="smile")
        rows = [dict(title="Python", summary="概要", url="https://example.com")]
        data = dict(answer="概要", rows=rows, parts=[])
        with patch.dict(os.environ, OPENAI_API_KEY="test"), patch.object(tools, "search", return_value=data):
            self.a.start("検索")
            await self.a.job
        self.assertEqual(self.send.call_args.args[0]["rows"], rows)
        self.engine._launch_kv_tool_followup.assert_called_once()

    async def test_spoken_result_and_cancelled_revision(self):
        from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine
        engine = StreamingKVDuplexEngine(DuplexKitConfig(mock=True))
        session = engine.start_session(persona_prompt="テスト")
        engine.kv_client = Mock()
        engine.kv_client.turn_tool_result_stream.return_value = [
            {"event":"token", "text":"調べた結果です。"}, {"event":"done"}]
        try:
            for revision in [1, 0]:
                engine._launch_kv_tool_followup(session, "web", ["資料"], session.generation_epoch,
                                                agent_revision=revision)
                session.active_gen_thread.join(3)
                self.assertFalse(session.active_gen_thread.is_alive())
                self.assertEqual(session.vocal_buffer.is_speaking_turn, revision == 0)
        finally:
            session.close()
            engine.close()

    async def test_vision_must_stay_local(self):
        self.vision_patch.stop()
        with patch.dict(os.environ, DUPLEX_VISION_URL="https://example.org", DUPLEX_VISION_MODEL="test"):
            with self.assertRaises(ValueError):
                await vision.describe("image", None, "質問")

    async def test_origin_and_no_stream_endpoint(self):
        config = DuplexKitConfig(mock=True)
        async with TestClient(TestServer(create_app(config))) as client:
            async with client.ws_connect("/v1/realtime", origin="https://example.org") as ws:
                await ws.receive_json()
                await ws.send_json({"type":"agent.configure"})
                self.assertEqual((await ws.receive_json())["type"], "agent.error")
            origin = f"http://127.0.0.1:{config.ui.port}"
            async with client.ws_connect("/v1/realtime", origin=origin) as ws:
                self.assertEqual((await ws.receive_json())["type"], "session.created")
                await ws.send_json({"type":"session.update", "session":{}})
                self.assertEqual((await ws.receive_json())["type"], "session.updated")
                await ws.send_json({"type":"agent.configure"})
                self.assertEqual((await ws.receive_json())["type"], "agent.ready")
                await ws.send_json({"type":"agent.prompt", "text":"質問"})
                self.assertEqual((await ws.receive_json())["type"], "agent.error")
            async with client.get("/v1/agent/frames") as response:
                self.assertEqual(response.status, 404)
