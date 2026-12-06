using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;

namespace Sole.SmartActions.Client;

public sealed class SmartActionsOptions
{
    /// <summary>Base address of the Python service, e.g. http://127.0.0.1:8000 locally (no trailing /api/v1).</summary>
    public Uri BaseAddress { get; set; } = new("http://127.0.0.1:8000");

    /// <summary>Per-request timeout. Agent turns that call an LLM usually take a few seconds; keep this above the
    /// service's SMART_ACTIONS_REQUEST_TIMEOUT_SECONDS (45 s by default).</summary>
    public TimeSpan Timeout { get; set; } = TimeSpan.FromSeconds(60);
}

/// <summary>Supplies the bearer token for the CURRENT customer (e.g. the signed-in user's access token, or a
/// delegated token minted by Sole's backend). Implemented by Sole; never a shared key alone.</summary>
public interface ISmartActionsTokenProvider
{
    ValueTask<string> GetAccessTokenAsync(CancellationToken cancellationToken);
}

/// <summary>Adds "Authorization: Bearer ..." and a correlation id to every request.</summary>
public sealed class SmartActionsAuthHandler(ISmartActionsTokenProvider tokens) : DelegatingHandler
{
    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        var token = await tokens.GetAccessTokenAsync(ct).ConfigureAwait(false);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        if (!request.Headers.Contains("X-Correlation-ID"))
            request.Headers.Add("X-Correlation-ID", System.Diagnostics.Activity.Current?.TraceId.ToString()
                                                    ?? Guid.NewGuid().ToString("N"));
        return await base.SendAsync(request, ct).ConfigureAwait(false);
    }
}

public sealed class SmartActionsException(HttpStatusCode status, ErrorResponse? error)
    : Exception(error?.Error.Message ?? $"Smart Actions returned {(int)status}")
{
    public HttpStatusCode Status { get; } = status;
    public string Code { get; } = error?.Error.Code ?? "HTTP_" + (int)status;
    public bool Retryable { get; } = error?.Error.Retryable ?? (int)status >= 500;
    public string? RequestId { get; } = error?.RequestId;
}

public interface ISmartActionsClient
{
    Task<SessionResponse> CreateSessionAsync(CreateSessionRequest request, CancellationToken ct = default);
    Task<SessionEnded> EndSessionAsync(string sessionId, CancellationToken ct = default);
    Task<ChatResponse> SendMessageAsync(ChatRequest request, CancellationToken ct = default);
    Task<ChatResponse> SubmitInteractionAsync(InteractionRequest request, CancellationToken ct = default);
    Task<TranscriptionResponse> TranscribeAsync(Stream audio, string contentType, string requestId,
        string language = "en", CancellationToken ct = default);
}

/// <summary>Typed HttpClient for /api/v1. Register with services.AddSoleSmartActions(...).</summary>
public sealed class SmartActionsClient(HttpClient http) : ISmartActionsClient
{
    public Task<SessionResponse> CreateSessionAsync(CreateSessionRequest request, CancellationToken ct = default) =>
        SendAsync<SessionResponse>(new HttpRequestMessage(HttpMethod.Post, "api/v1/sessions")
        { Content = JsonContent.Create(request, options: SmartActionsJson.Options) }, ct);

    public Task<SessionEnded> EndSessionAsync(string sessionId, CancellationToken ct = default) =>
        SendAsync<SessionEnded>(new HttpRequestMessage(HttpMethod.Delete,
            $"api/v1/sessions/{Uri.EscapeDataString(sessionId)}"), ct);

    public Task<ChatResponse> SendMessageAsync(ChatRequest request, CancellationToken ct = default) =>
        SendAsync<ChatResponse>(new HttpRequestMessage(HttpMethod.Post, "api/v1/chat")
        { Content = JsonContent.Create(request, options: SmartActionsJson.Options) }, ct);

    public Task<ChatResponse> SubmitInteractionAsync(InteractionRequest request, CancellationToken ct = default) =>
        SendAsync<ChatResponse>(new HttpRequestMessage(HttpMethod.Post, "api/v1/interactions")
        { Content = JsonContent.Create(request, options: SmartActionsJson.Options) }, ct);

    public Task<TranscriptionResponse> TranscribeAsync(Stream audio, string contentType, string requestId,
        string language = "en", CancellationToken ct = default)
    {
        var form = new MultipartFormDataContent();
        var file = new StreamContent(audio);
        file.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        form.Add(file, "audio", "recording");
        form.Add(new StringContent(requestId), "request_id");
        form.Add(new StringContent(language), "language");
        return SendAsync<TranscriptionResponse>(new HttpRequestMessage(HttpMethod.Post, "api/v1/transcribe")
        { Content = form }, ct);
    }

    private async Task<T> SendAsync<T>(HttpRequestMessage request, CancellationToken ct)
    {
        using (request)
        using (var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
                   .ConfigureAwait(false))
        {
            if (response.IsSuccessStatusCode)
                return (await response.Content.ReadFromJsonAsync<T>(SmartActionsJson.Options, ct).ConfigureAwait(false))!;
            ErrorResponse? error = null;
            try
            {
                error = await response.Content.ReadFromJsonAsync<ErrorResponse>(SmartActionsJson.Options, ct)
                    .ConfigureAwait(false);
            }
            catch (JsonException) { /* not the error contract (e.g. a proxy page): status code only */ }
            catch (NotSupportedException) { }
            throw new SmartActionsException(response.StatusCode, error);
        }
    }
}

public static class SmartActionsServiceCollectionExtensions
{
    /// <summary>services.AddSoleSmartActions(o => o.BaseAddress = new Uri(config["SmartActions:BaseAddress"]!));
    /// Also register your ISmartActionsTokenProvider implementation.</summary>
    public static IHttpClientBuilder AddSoleSmartActions(this IServiceCollection services,
        Action<SmartActionsOptions> configure)
    {
        services.Configure(configure);
        services.AddTransient<SmartActionsAuthHandler>();
        return services.AddHttpClient<ISmartActionsClient, SmartActionsClient>((sp, http) =>
            {
                var o = sp.GetRequiredService<IOptions<SmartActionsOptions>>().Value;
                http.BaseAddress = o.BaseAddress;
                http.Timeout = o.Timeout;
            })
            .AddHttpMessageHandler<SmartActionsAuthHandler>();
    }
}
