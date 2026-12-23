# LLM calls: models, options, errors, async and tests

## Choose the model

`model=` takes `"provider/model"` or a `ModelOptions`. The shorthand splits at the first `/`.

| Provider | Key variable | Notes |
| --- | --- | --- |
| `openrouter` | `OPENROUTER_API_KEY` | `"openrouter/openai/gpt-4o-mini"` pins a model. |
| `openai` | `OPENAI_API_KEY` | |
| `anthropic` | `ANTHROPIC_API_KEY` | |
| `google` | `GOOGLE_API_KEY` | The Gemini API. |
| `ollama` | none | A local server at `http://localhost:11434/v1`. |
| `openai-generic` | none | Any OpenAI-compatible server. Needs `base_url`. |
| `azure` | `AZURE_OPENAI_API_KEY` | The model name is the name of the deployment. |
| `vertex`, `bedrock` | none | Use the credentials of the cloud. |

```python
from interpret.glassbox import ExplainableBoostingClassifier

from ebaml import DescribeEBMRequest, GraphMode, GraphOptions, ModelOptions, describe_ebm

ebm = ExplainableBoostingClassifier(interactions=0).fit(X, y)

gateway = ModelOptions(
    provider="openai-generic",
    model="my-model",
    base_url="https://llm.example.com/v1",
    api_key_env="MY_GATEWAY_KEY",  # the name of the variable, never the key
    temperature=0.2,
)
print(describe_ebm(DescribeEBMRequest(ebm, model=gateway, max_concurrency=2, progress_bar=True)).text)
```

`EBAML_MODEL=provider/model` sets the model of every call that passes none. Use it when the deployment, not the code,
chooses the model.

## Options

- `GraphOptions(classes=["young", "old"])` selects classes of a multiclass model, whose graph text is long otherwise.
- `GraphOptions(mode=GraphMode.VISION)` or `GraphMode.MIXED` sends an image of the graph. It needs `ebaml[vision]` and a
  model that reads images.
- `GraphOptions(max_tokens=...)` is the budget of one graph text, 3000 by default. ebaml simplifies a graph that is far
  over it, and raises `EBMGraphSimplificationError` if that is not enough.

## Errors

Every error that ebaml raises on purpose derives from `EBaMlError`. The message lists the steps that fix the cause, so
show it to the user and do not replace it with your own text.

| Error | Cause |
| --- | --- |
| `MissingAPIKeyError`, `APIKeyRejectedError` | No key in the environment, or a rejected key. |
| `RateLimitedError` | Lower `max_concurrency`, or pin a paid model. ebaml already retries. |
| `ProviderUnreachableError` | The network, the proxy, `base_url`, or a timeout. |
| `LLMReplyError` | The reply stayed cut off or did not parse. |
| `InvalidOptionError`, `OptionRangeError`, `InvalidInstanceError` | A bad argument. Also a `ValueError`. |
| `UnsupportedModelError` | The model is not fitted, or has a term of three or more features. Also a `ValueError`. |
| `MissingExtraError` | Install `ebaml[vision]` or `ebaml[mcp]`. |
| `SDKUnavailableError` | A source checkout with no generated SDK. The wheel of PyPI ships it. |

The first four derive from `LLMRequestError`. ebaml retries transient failures itself, so do not add a retry loop around
a call. `describe_ebm` survives the failure of single terms: check `failed_terms` before you publish the text.

## Async

Each LLM function has a twin with the suffix `_async` that takes the same request. Use it in a web server or to send
several calls at once, with a semaphore, because providers limit the rate:

```python
import asyncio

from ebaml import ExplainInstanceRequest, explain_instance_async


async def explain_rows(rows: list[dict], global_explanation: str) -> list[str]:
    limit = asyncio.Semaphore(4)

    async def explain(row: dict) -> str:
        async with limit:
            request = ExplainInstanceRequest(ebm, row, global_explanation)
            return (await explain_instance_async(request)).counterfactual

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(explain(row)) for row in rows]
    return [task.result() for task in tasks]


texts = asyncio.run(explain_rows(X.head(2).to_dict("records"), "The model predicts survival."))
```

## Test code that uses ebaml

- Test the facts, the graph text and the edits with the real library. They are deterministic and need no key.
- Replace the LLM function where your module looks it up: `monkeypatch.setattr("my_app.reports.describe_ebm", fake)`.
  Return a real `EBMDescription("text", [])`, so that the test sees the real type.
- Do not assert on the words of an LLM reply.
