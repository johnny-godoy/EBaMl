// Offline tests for model_spec.baml: building a client from a `ModelSpec` sends no request.

function spec_for(provider: string) -> ModelSpec {
    ModelSpec {
        provider: provider,
        model: "m",
        api_key_env: null,
        base_url: null,
        temperature: null,
        max_output_tokens: null,
        headers: null,
        max_retries: null,
        timeout_seconds: null,
    }
}

test "every provider of the table builds a client with no network access" {
    let providers = client_builders().keys().collect();
    assert.equal(providers.length(), 9);
    for (let provider in providers) {
        assert.equal(
            build_client(spec_for(provider), short_defaults()).requested_model(),
            "m",
        );
    }
}

test "the table lists the BAML provider prefixes" {
    let providers = supported_providers();
    for (
        let prefix in [
            "openai",
            "openai-generic",
            "azure",
            "openrouter",
            "ollama",
            "anthropic",
            "google",
            "vertex",
            "bedrock",
        ]
    ) {
        assert.is_true(providers.includes(prefix));
    }
}

test "a client with every optional field set builds" {
    let spec = ModelSpec {
        provider: "openai-generic",
        model: "m",
        api_key_env: "GATEWAY_KEY",
        base_url: "http://gateway.invalid/v1",
        temperature: 0.2,
        max_output_tokens: 100,
        headers: { "x-team": "ebm" },
        max_retries: null,
        timeout_seconds: null,
    };
    assert.equal(build_client(spec, short_defaults()).requested_model(), "m")
}

test "resolve_settings lets the user values win over the defaults of the call" {
    let spec = ModelSpec {
        provider: "openai",
        model: "m",
        api_key_env: null,
        base_url: null,
        temperature: 0.1,
        max_output_tokens: 50,
        headers: null,
        max_retries: null,
        timeout_seconds: null,
    };
    let settings = resolve_settings(spec, long_defaults());
    assert.equal(settings.temperature, 0.1);
    assert.equal(settings.max_output_tokens, 50)
}

test "resolve_settings takes the defaults of the call for null fields" {
    let settings = resolve_settings(spec_for("openai"), benchmark_defaults());
    assert.equal(settings.temperature, 0.0);
    assert.equal(settings.max_output_tokens, 16000)
}

// A reasoning model counts its hidden reasoning in the output limit. At 8000 tokens, live runs ended at the limit with
// no answer, so the limits are 12000 and 16000.
test "the call defaults differ by call as the declared clients do" {
    assert.equal(short_defaults().max_output_tokens, 12000);
    assert.equal(long_defaults().max_output_tokens, 16000);
    assert.equal(benchmark_defaults().max_output_tokens, 16000);
    assert.equal(short_defaults().temperature, 0.7);
    assert.equal(benchmark_defaults().temperature, 0.0)
}

// The message of the error that `build_client` throws, or "built" if it throws none.
function failure_message(provider: string) -> string {
    let built = build_client(spec_for(provider), short_defaults()) catch (e) {
        baml.errors.InvalidArgument => {
            return e.message;
        },
    };
    "built"
}

// The provider and the model that a client asks for, or "null".
function client_id(client: ai.Client?) -> string {
    if (client == null) {
        return "null";
    };
    `${client.provider()}/${client.requested_model()}`
}

test "an unknown provider throws InvalidArgument that lists the supported providers" {
    let message = failure_message("nope");
    assert.is_true(message.includes("nope"));
    assert.is_true(message.includes("anthropic"));
    assert.is_true(message.includes("openai-generic"))
}

test "a known provider throws no error" {
    assert.equal(failure_message("ollama"), "built")
}

test "check_model accepts a known provider and rejects an unknown one" {
    assert.is_true(check_model(spec_for("ollama")));
    let outcome = check_model(spec_for("nope")) catch (e) {
        baml.errors.InvalidArgument => false,
    };
    assert.equal(outcome, false)
}

test "select_client prefers the client over the model" {
    let scripted = ScriptedClient { calls: 0 };
    let selected = select_client(scripted, spec_for("ollama"), short_defaults());
    assert.equal(client_id(selected), "scripted/scripted")
}

test "select_client builds the client of the model" {
    let selected = select_client(null, spec_for("ollama"), short_defaults());
    assert.equal(client_id(selected), "ollama/m")
}

test "select_client returns null with no client and no model, so the declared client runs" {
    assert.equal(
        client_id(select_client(null, null, short_defaults())),
        "null",
    )
}

test "describe_graph_cot sends every turn to the client when both client and model are set" {
    let scripted = ScriptedClient { calls: 0 };
    let result = describe_graph_cot(
        "G",
        7,
        default_graph_options(),
        client = scripted,
        model = spec_for("ollama"),
    );
    assert.equal(result.text, "R");
    assert.equal(scripted.calls, 3)
}

test "an Azure client without base_url names the deployment after the model" {
    let azure = build_azure(spec_for("azure"), short_defaults());
    assert.equal(azure.deployment_id, "m")
}

// The part of a request body that carries the PNG "iVBORw0KGgo=", in the format that each provider documents: an
// OpenAI image_url with a data URL, an Anthropic base64 image source, a Gemini inlineData part and a Bedrock image block.
function image_wire_formats() -> map<string, string> {
    let openai =
        "\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgo=\"}";
    let gemini = "\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"iVBORw0KGgo=\"}";
    {
        "openai": openai,
        "openai-generic": openai,
        "azure": openai,
        "openrouter": openai,
        "ollama": openai,
        "anthropic": "\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"iVBORw0KGgo=\"}",
        "google": gemini,
        "vertex": gemini,
        "bedrock": "\"image\":{\"format\":\"png\",\"source\":{\"bytes\":\"iVBORw0KGgo=\"}}",
    }
}

// The client of a provider, built without the network. Azure needs its resource at render time, which a test sets in
// place of the AZURE_OPENAI_ENDPOINT variable; openai-generic needs an address.
function offline_client(provider: string) -> ai.Client {
    match (provider) {
        "azure" => {
            openai.AzureClient.new(
                model = "m",
                resource_name = "resource",
                deployment_id = "m",
                api_key = "unused",
            )
        },
        "openai-generic" => {
            build_openai_generic(
                ModelSpec {
                    ...spec_for(provider),
                    base_url: "http://localhost:1",
                },
                short_defaults(),
            )
        },
        _ => build_client(spec_for(provider), short_defaults()),
    }
}

test "the image of a graph reaches each provider in the format that the provider documents" {
    let formats = image_wire_formats();
    assert.equal(formats.keys().count(), client_builders().keys().count());
    for (let provider in client_builders().keys()) {
        let spec = GraphFirstPass@spec(null, default_graph_options(), png_base64 = "iVBORw0KGgo=");
        let body = spec.build_request(client = offline_client(provider)).body;
        assert.is_true(body.includes(formats[provider]));
    }
}

test "a spec with no retry count tries a request three times: the first attempt and two retries" {
    assert.equal(attempts_of(spec_for("openai")), 3)
}

test "max_retries counts the retries after the first attempt" {
    assert.equal(
        attempts_of(ModelSpec {
            ...spec_for("openai"),
            max_retries: 0,
        }),
        1,
    );
    assert.equal(
        attempts_of(ModelSpec {
            ...spec_for("openai"),
            max_retries: 5,
        }),
        6,
    )
}

test "a spec with no timeout leaves the limit of the client" {
    assert.equal(timeout_of(spec_for("openai")), null)
}

test "timeout_seconds is the time of one attempt" {
    let timeout = timeout_of(ModelSpec {
        ...spec_for("openai"),
        timeout_seconds: 90,
    });
    assert.equal(timeout, baml.time.Duration.from_seconds(90))
}

test "every provider builds a client with a timeout and a retry count" {
    for (let provider in client_builders().keys()) {
        let spec = ModelSpec {
            ...spec_for(provider),
            max_retries: 0,
            timeout_seconds: 30,
        };
        assert.equal(build_client(spec, short_defaults()).requested_model(), "m");
    }
}
