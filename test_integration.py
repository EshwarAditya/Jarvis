import sys
sys.path.insert(0, 'backend')
sys.path.insert(0, 'backend/app')

# Test that the app can be created
from main import create_app
app = create_app()
print('FastAPI app created successfully')
print('Routers:', [r.path for r in app.routes if hasattr(r, 'path')])