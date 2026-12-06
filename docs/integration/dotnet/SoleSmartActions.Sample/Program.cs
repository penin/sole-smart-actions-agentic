// Demonstration: create a session, send a command, render the structured response, answer with an interaction, end.
//   dotnet run --project docs/integration/dotnet/SoleSmartActions.Sample -- http://127.0.0.1:8000
// Requires the service in MOCK auth mode (local development only). In Sole, ISmartActionsTokenProvider returns the
// signed-in customer's real token instead.
using System.Globalization;
using Microsoft.Extensions.DependencyInjection;
using Sole.SmartActions.Client;

var baseAddress = new Uri(args.Length > 0 ? args[0] : "http://127.0.0.1:8000");
var services = new ServiceCollection();
services.AddSingleton<ISmartActionsTokenProvider>(new MockTokenProvider("CUST-005"));
services.AddSoleSmartActions(o => o.BaseAddress = baseAddress);
await using var provider = services.BuildServiceProvider();
var client = provider.GetRequiredService<ISmartActionsClient>();
using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(90));

try
{
    var session = await client.CreateSessionAsync(new CreateSessionRequest(), cts.Token);
    Console.WriteLine($"session {session.SessionId} expires {session.ExpiresAt:u}");

    var reply = await client.SendMessageAsync(new ChatRequest(session.SessionId, NewId(),
        "I get paid $800 every fortnight. I want to set aside $200 for rent, $100 for groceries, $50 for electricity, " +
        "$80 for tithe and $100 for savings."), cts.Token);
    Render(reply);

    // The customer edits a line on the budget card: a structured interaction (validated by the backend).
    var edit = reply.Actions.First(a => a.Type == "update_budget_allocation");
    reply = await client.SubmitInteractionAsync(new InteractionRequest(session.SessionId, NewId(), edit.InteractionId,
        edit.Type, new Dictionary<string, string> { ["line_id"] = "L2", ["amount"] = "150.00" }), cts.Token);
    Render(reply);

    var ended = await client.EndSessionAsync(session.SessionId, cts.Token);
    Console.WriteLine($"session {ended.Status}; cancelled drafts: {ended.CancelledDrafts}");
}
catch (SmartActionsException ex)
{
    Console.WriteLine($"error {ex.Code} ({(int)ex.Status}, retryable={ex.Retryable}): {ex.Message}");
    return 1;
}
return 0;

static string NewId() => "req-" + Guid.NewGuid().ToString("N")[..12];

static void Render(ChatResponse r)
{
    Console.WriteLine($"[{r.Status}/{r.ResponseType}] -> {ResponseRouting.ComponentFor(r)}: {r.Message}");
    if (r.ResponseType == ResponseTypes.BudgetPlan && r.Data.Budget is { } b)
    {
        var allocated = decimal.Parse(b.GetProperty("total_allocated").GetString()!, CultureInfo.InvariantCulture);
        var left = b.GetProperty("unallocated").GetString();
        Console.WriteLine($"   allocated FJD {allocated:0.00}, unallocated FJD {left}, " +
                          $"{b.GetProperty("percent_allocated").GetString()}% of income");
        foreach (var line in b.GetProperty("lines").EnumerateArray())
        {
            var res = line.GetProperty("resolution");
            Console.WriteLine($"   - {line.GetProperty("purpose").GetString(),-12} " +
                              $"{line.GetProperty("plan_period_amount").GetString(),8}  {res.GetProperty("status").GetString()}");
        }
    }
    if (r.Data.Draft is { } d)
        Console.WriteLine($"   draft {d.Operation}: {d.Currency} {d.TotalDeduction}, expires {d.ExpiresAt:u}, " +
                          $"PIN in Sole: {r.Authorization?.PinRequired}");
    Console.WriteLine("   actions: " + string.Join(", ", r.Actions.Select(a => a.Type)));
}

sealed class MockTokenProvider(string customerId) : ISmartActionsTokenProvider
{
    public ValueTask<string> GetAccessTokenAsync(CancellationToken ct) => ValueTask.FromResult("mock:" + customerId);
}
