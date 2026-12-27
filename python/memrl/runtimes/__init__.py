"""Production adapters behind the AgentRuntime and ModelRuntime contracts."""

from memrl.runtimes.openai_model import (
    OpenAiHttpResponse,
    OpenAiHttpTransport,
    OpenAiModelRuntime,
    OpenAiModelRuntimeError,
    UrllibOpenAiTransport,
)
from memrl.runtimes.openai_profile import (
    CredentialBroker,
    CredentialBrokerError,
    OpenAiCompatibleProfile,
    PreparedCredential,
)
from memrl.runtimes.openai_sse_model import OpenAiSseModelRuntime, OpenAiSseModelRuntimeError

__all__ = [
    "CredentialBroker",
    "CredentialBrokerError",
    "OpenAiCompatibleProfile",
    "OpenAiHttpResponse",
    "OpenAiHttpTransport",
    "OpenAiModelRuntime",
    "OpenAiModelRuntimeError",
    "OpenAiSseModelRuntime",
    "OpenAiSseModelRuntimeError",
    "PreparedCredential",
    "UrllibOpenAiTransport",
]
