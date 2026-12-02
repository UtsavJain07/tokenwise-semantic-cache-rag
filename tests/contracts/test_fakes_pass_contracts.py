from tests.contracts.suites import llm_client_contract, request_log_contract, vector_store_contract
from tokenwise.testing.fakes import FakeLLMClient, InMemoryRequestLog, InMemoryVectorStore


async def test_fake_llm_contract():
    await llm_client_contract(FakeLLMClient(latency_ms=0), model="gpt-oss-20b")


async def test_memory_store_contract():
    await vector_store_contract(InMemoryVectorStore(), collection="c")


async def test_memory_log_contract():
    await request_log_contract(InMemoryRequestLog())
