import sys
sys.path.insert(0, '.')
from app.main import create_app
from fastapi.testclient import TestClient

app = create_app()
client = TestClient(app)

# Test health endpoint
resp = client.get('/api/v1/health')
print('Health status:', resp.status_code)
print('Health body:', resp.json())

# Test chat endpoint
resp = client.post('/api/v1/chat', json={'message': 'hello'})
print('Chat status:', resp.status_code)
print('Chat body:', resp.json())

# Test listing memories
resp = client.get('/api/v1/memories')
print('Memories status:', resp.status_code)
print('Memories body:', resp.json())

# Clear memories
resp = client.delete('/api/v1/memories')
print('Clear status:', resp.status_code)
print('Clear body:', resp.json())