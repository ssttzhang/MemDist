"""Text-only WebShop environment.

The browser/Selenium environment from upstream WebShop is intentionally not
vendored because MemDist uses only the deterministic in-process simulator.
"""

from .web_agent_text_env import WebAgentTextEnv

__all__ = ["WebAgentTextEnv"]
