# Calling Sole Smart Actions from the Sole .NET application

The example client in [dotnet/SoleSmartActions.Client](dotnet/SoleSmartActions.Client) is compiled (net8.0, warnings
as errors) and was run end to end against a local service with
[dotnet/SoleSmartActions.Sample](dotnet/SoleSmartActions.Sample). It is an example to copy or adapt: the Sole .NET
repository was not changed.

**Compatibility.** Sole's target framework was not verified. The code uses .NET 8 APIs (`JsonNamingPolicy.SnakeCaseLower`,
primary constructors, `IHttpClientFactory`); it also builds on .NET 9 / 10. For .NET 6/7, replace the snake_case naming
policy with `[JsonPropertyName]` attributes and primary constructors with ordinary constructors.

## 1. Registration (dependency injection)

```csharp
// Program.cs (ASP.NET Core)
builder.Services.AddScoped<ISmartActionsTokenProvider, SoleCustomerTokenProvider>();
builder.Services.AddSoleSmartActions(o =>
{
    o.BaseAddress = new Uri(builder.Configuration["SmartActions:BaseAddress"]!);   // http://127.0.0.1:8000 locally
    o.Timeout = TimeSpan.FromSeconds(60);
});
// optional resilience (Microsoft.Extensions.Http.Resilience): retry only errors with "retryable": true and only
// idempotent calls; /chat and /interactions are safe to retry with the SAME request_id (deduplicated server-side).
```

`AddSoleSmartActions` registers a typed `HttpClient` (`ISmartActionsClient`) and `SmartActionsAuthHandler`, which adds
`Authorization: Bearer <token>` and `X-Correlation-ID` to every request.

## 2. Authentication propagation

```csharp
// The customer's identity must come from Sole's verified authentication. Never pass a customer id in a body.
public sealed class SoleCustomerTokenProvider(IHttpContextAccessor http, IDelegatedTokenService tokens)
    : ISmartActionsTokenProvider
{
    public async ValueTask<string> GetAccessTokenAsync(CancellationToken ct)
    {
        var user = http.HttpContext?.User ?? throw new InvalidOperationException("No signed-in customer");
        // Recommended: a short-lived token for audience "smart-actions" minted by Sole's identity service for this
        // customer (claims: sub, sole_customer_id, scope=smart_actions). Forwarding the PWA token also works if its
        // audience / scope are accepted. Exact claims: agree with the Smart Actions configuration (API guide, section 3).
        return await tokens.GetTokenForAsync(user, audience: "smart-actions", ct);
    }
}
```

(`IDelegatedTokenService` stands for Sole's own token service; it is not part of this project.)

## 3. Session, chat, structured response

```csharp
public sealed class AssistantService(ISmartActionsClient smartActions)
{
    public Task<SessionResponse> StartAsync(CancellationToken ct) =>
        smartActions.CreateSessionAsync(new CreateSessionRequest("auto", "sole-pwa"), ct);

    public async Task<AssistantView> SendAsync(string sessionId, string text, bool spoken, CancellationToken ct)
    {
        var request = new ChatRequest(sessionId, RequestId: Guid.NewGuid().ToString("N"), Message: text,
                                      Language: "auto", InputMethod: spoken ? "speech" : "text");
        try
        {
            ChatResponse r = await smartActions.SendMessageAsync(request, ct);
            return new AssistantView(ResponseRouting.ComponentFor(r), r);   // component from response_type
        }
        catch (SmartActionsException ex) when (ex.Code is "SESSION_EXPIRED" or "SESSION_NOT_FOUND")
        {
            return AssistantView.Restart(ex.Message);                       // start a new session
        }
        catch (SmartActionsException ex) when (ex.Retryable)
        {
            return AssistantView.TryAgain(ex.Message);                      // safe to resend with the same request_id
        }
        catch (TaskCanceledException) when (!ct.IsCancellationRequested)
        {
            return AssistantView.TryAgain("The assistant took too long. Please try again.");   // HttpClient timeout
        }
    }
}
public sealed record AssistantView(string Component, ChatResponse? Response, string? Notice = null)
{
    public static AssistantView Restart(string m) => new("RestartPrompt", null, m);
    public static AssistantView TryAgain(string m) => new("RetryPrompt", null, m);
}
```

## 4. Mapping response types to Sole UI components

`ResponseRouting.ComponentFor` (in the example client):

| response_type | Sole component | Next call |
|---|---|---|
| `recipient_selection` | contact picker (`data.options`) | `select_recipient` |
| `source_bucket_selection`, `funding_bucket_selection`, `destination_bucket_selection`, `recipient_bucket_selection` | bucket picker (`presentation` classes, balance / held / available) | `select_source_bucket` / `select_destination_bucket` |
| `biller_selection`, `bucket_category_selection`, `similar_buckets` | option chips | `select_biller` / `select_bucket_category` / `select_existing_bucket` / `create_new_bucket` |
| `available_balance`, `bucket_balances`, `savings_buckets`, `transaction_history`, `transaction_summary`, `insufficient_funds` | balance card, bucket list, savings progress, transaction list, facts card | none |
| `budget_plan` | budget card (`data.budget`) | budget actions |
| `*_draft` | **Sole's native confirmation screen** from `data.draft`; Sole collects the PIN and executes | none in Smart Actions |
| `support_answer`, `support_escalation` | support answer with sources / handover | none |
| `message`, `clarification`, `unsupported` | assistant bubble | next chat |

Never parse amounts from `message`. Money is a decimal string: `decimal.Parse(v, CultureInfo.InvariantCulture)`.

## 5. Structured interactions

```csharp
// The customer tapped "Jone Ratu" (option id CON-102) on a recipient_selection response r.
var choice = ResponseRouting.Choose(r, "select_recipient", "CON-102", Guid.NewGuid().ToString("N"));
if (choice is not null) r = await smartActions.SubmitInteractionAsync(choice, ct);

// Budget card edit: change line L2 to 150.00
var edit = r.Actions.First(a => a.Type == "update_budget_allocation");
r = await smartActions.SubmitInteractionAsync(new InteractionRequest(r.SessionId, Guid.NewGuid().ToString("N"),
        edit.InteractionId, edit.Type, new Dictionary<string, string> { ["line_id"] = "L2", ["amount"] = "150.00" }), ct);
```

Interactions are single-use, expire and are valid only for the latest response; on `INTERACTION_STALE` /
`INTERACTION_EXPIRED` render the latest response again.

## 6. Speech

```csharp
await using var audio = recordingFile.OpenReadStream();          // e.g. IFormFile from the PWA
var t = await smartActions.TranscribeAsync(audio, recordingFile.ContentType, Guid.NewGuid().ToString("N"), "en", ct);
// Show t.Text in the input box for the customer to review / edit; submit it with InputMethod = "speech" only when the
// customer presses Send. Audio is not stored by Smart Actions.
```

## 7. Ending a conversation

```csharp
await smartActions.EndSessionAsync(sessionId, ct);   // clears context and unconfirmed drafts; completed payments unaffected
```

## 8. Running the example

```powershell
# terminal 1: the service (mock auth, synthetic data)
$env:KERAS_BACKEND="torch"; .venv\Scripts\python demo\backend\main.py
# terminal 2
dotnet run --project docs\integration\dotnet\SoleSmartActions.Sample -- http://127.0.0.1:8000
```

Output observed on 2026-12-06: session created; `budget_plan` with 530.00 allocated / 270.00 unallocated / 66.25%;
after `update_budget_allocation` (L2 = 150.00) 580.00 / 220.00; session ended.
