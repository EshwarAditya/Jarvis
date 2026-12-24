import sys
sys.path.insert(0, '.')
from app.main import create_app
from fastapi.testclient import TestClient

app = create_app()
with TestClient(app) as c:
    print("health", c.get("/api/v1/health").json()["default_model"])
    # Single tool still works
    r = c.post("/api/v1/chat", json={"message": "hello"})
    print("hello", r.status_code, r.json()["reply"][:60])
    # Multi-step via real LLM may be flaky, but we can test via direct AgentCore mock
    print("\n--- Multi-step via AgentCore mock ---")
    from unittest.mock import patch
    from app.tests.test_phase6b import make_agent_with_fake_provider
    from app.models.schemas import ChatRequest
    from app.providers.base import GenerateResponse, ToolCall
    import asyncio

    class FakeMulti:
        name = "fake"
        def __init__(self): self.calls=0
        async def generate(self, messages, *, model, tools=None):
            self.calls+=1
            if self.calls==1:
                return GenerateResponse(content="", tool_calls=(
                    ToolCall(name="open_url", args={"url": "YouTube"}),
                    ToolCall(name="search_web", args={"query": "Python tutorials"}),
                ), model=model)
            return GenerateResponse(content="Opening YouTube and searching for Python tutorials.", tool_calls=(), model=model)
        async def aclose(self): pass

    agent,_,_ = make_agent_with_fake_provider(FakeMulti())
    async def run():
        with patch("app.tools.open_url.webbrowser.open", return_value=True), patch("app.tools.search_web.webbrowser.open", return_value=True):
            resp = await agent.handle_chat(ChatRequest(message="Open YouTube and search for Python tutorials."))
            print(f"multi reply: {resp.reply}")
            assert "Opening YouTube" in resp.reply
            print("PASS multi-step")
    asyncio.run(run())
