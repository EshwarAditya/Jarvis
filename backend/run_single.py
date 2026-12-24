import sys
sys.path.insert(0, '.')
import app.tests.test_phase6b as t
import asyncio
from unittest.mock import patch

# Run test_preserve_order directly
test = t.TestMultiTool()
try:
    test.test_preserve_order()
    print("PASS")
except Exception as e:
    import traceback
    traceback.print_exc()
    print("FAIL", e)
