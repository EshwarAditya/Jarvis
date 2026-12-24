import asyncio
from unittest.mock import patch
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager
from app.tools.open_url import OpenUrlTool
from app.tools.search_web import SearchWebTool

settings = get_settings()
catalog = load_models_catalog(MODEL_CATALOG_PATH)
conv_mgr = ConversationManager(settings)
mem = MemoryManager()
reg = ToolRegistry()
reg.register(OpenUrlTool)
reg.register(SearchWebTool)
mgr = ToolManager(reg)

order = []
class FakeProvider:
    name = "fake"
    async def generate(self, messages, *, model, tools=None):
        print(f"\nGenerate called with {len(messages)} messages")
        for i,m in enumerate(messages):
            print(f"  {i}: {m.role}: {m.content[:100]!r}")
        has_tool = any("[Tool result:" in m.content for m in messages)
        print(f"  has_tool={has_tool}")
        if not has_tool:
            print("  -> returning 2 tool calls")
            return GenerateResponse(content="", tool_calls=(
                ToolCall(name="open_url", args={"url": "YouTube"}),
                ToolCall(name="search_web", args={"query": "Iron Man trailers"}),
            ), model=model)
        else:
            print("  -> checking order")
            tool_msgs = [m.content for m in messages if "[Tool result:" in m.content]
            print(f"  tool_msgs count {len(tool_msgs)}")
            for tm in tool_msgs:
                print(f"    {tm[:100]!r}")
            try:
                assert "open_url" in tool_msgs[0]
                print("  open_url in first PASS")
            except:
                print("  open_url in first FAIL")
                raise
            try:
                assert "search_web" in tool_msgs[1] if len(tool_msgs)>1 else True
                print("  search_web in second PASS")
            except:
                print("  search_web in second FAIL")
                raise
            order.extend(tool_msgs)
            return GenerateResponse(content="Done in order.", tool_calls=(), model=model)
    async def aclose(self): pass

agent, _, _ = make_agent_with_fake_provider(FakeProvider()) if False else (None,None,None)
# Actually need to use make_agent helper
from app.tests.test_phase6b import make_agent_with_fake_provider
agent2, _, _ = make_agent_with_fake_provider(FakeProvider())
async def run():
    with patch("app.tools.open_url.webbrowser.open", return_value=True), \
         patch("app.tools.search_web.webbrowser.open", return_value=True):
        resp = await agent2.handle_chat(ChatRequest(message="Open YouTube, then search for Iron Man trailers."))
        print(f"\nFinal reply: {resp.reply!r}")
        print(f"order: {order}")

asyncio.run(run())
