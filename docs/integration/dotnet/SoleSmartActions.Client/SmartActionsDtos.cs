using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sole.SmartActions.Client;

// DTOs for /api/v1 (JSON is snake_case; see SmartActionsJson.Options). Money is a decimal STRING ("50.00"): parse it
// with decimal.Parse(value, CultureInfo.InvariantCulture), never with double. Timestamps are ISO 8601 UTC.

public sealed record CreateSessionRequest(string PreferredLanguage = "auto", string Channel = "sole-pwa");

public sealed record SessionResponse(string SessionId, string Status, string PreferredLanguage, string Channel,
    DateTimeOffset CreatedAt, DateTimeOffset ExpiresAt);

public sealed record SessionEnded(string SessionId, string Status, int CancelledDrafts, string Note);

public sealed record ChatRequest(string SessionId, string RequestId, string Message, string Language = "auto",
    string InputMethod = "text");

public sealed record InteractionRequest(string SessionId, string RequestId, string InteractionId, string Action,
    IReadOnlyDictionary<string, string> Data);

public sealed record Presentation(string BackgroundClass, string IconClass, bool Fallback);

public sealed record ResponseOption(string Id, string Label, string? Description, Presentation? Presentation,
    JsonElement? Bucket);

public sealed record ResponseAction(string Type, string InteractionId, DateTimeOffset ExpiresAt,
    IReadOnlyList<string>? OptionIds, IReadOnlyDictionary<string, string>? Fields);

public sealed record AuthorizationRequirement(string Type, bool ConfirmationRequired, bool PinRequired, string Note);

/// <summary>Structured data. Which properties are present depends on ResponseType; unknown ones stay in Extra.</summary>
public sealed class ResponseData
{
    public IReadOnlyList<ResponseOption>? Options { get; init; }
    public DraftDto? Draft { get; init; }
    public JsonElement? Buckets { get; init; }
    public JsonElement? Balance { get; init; }
    public JsonElement? Transactions { get; init; }
    public JsonElement? Summary { get; init; }
    public JsonElement? Budget { get; init; }
    public JsonElement? Savings { get; init; }
    public JsonElement? Support { get; init; }

    [JsonExtensionData]
    public Dictionary<string, JsonElement>? Extra { get; init; }
}

public sealed record BucketRef(string? BucketId, string Name, string? CategoryId, string? SubcategoryId,
    Presentation? Presentation, string? BalanceBefore, string? BalanceAfter);

public sealed record RecipientDto(string? Type, string? Id, string Name, string? AccountRefLast4);

/// <summary>A validated draft for Sole's NATIVE confirmation, PIN and execution (Smart Actions never executes).</summary>
public sealed record DraftDto(
    string DraftId, string Operation, string? Status, int? Version, string? Amount, string Currency, string? Fee,
    string? TotalFees, string? TotalDeduction, RecipientDto? Recipient, BucketRef? SourceBucket,
    BucketRef? DestinationBucket, JsonElement? Movements, JsonElement? NewBuckets, JsonElement? Allocations,
    JsonElement? ExpectedBalanceChanges, string? WalletBalanceBefore, string? WalletBalanceAfter,
    DateTimeOffset ExpiresAt, string? IntegrityHash, string AuthoritativeSource);

public sealed record ChatResponse(
    string ApiVersion, string RequestId, string SessionId, string Status, string ResponseType, string Language,
    string Message, ResponseData Data, IReadOnlyList<ResponseAction> Actions, bool RequiresConfirmation,
    AuthorizationRequirement? Authorization, DateTimeOffset CreatedAt, JsonElement? Diagnostics);

public sealed record TranscriptionResponse(string RequestId, string Text, string? DetectedLanguage, int? DurationMs,
    double? Confidence, bool Empty);

public sealed record ErrorBody(string Code, string Message, bool Retryable);

public sealed record ErrorResponse(string? RequestId, ErrorBody Error);

public static class SmartActionsJson
{
    public static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web)
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };
}

/// <summary>Response types (the frontend chooses its component from these; never from the message text).</summary>
public static class ResponseTypes
{
    public const string Message = "message", Clarification = "clarification", Unsupported = "unsupported",
        AvailableBalance = "available_balance", BucketBalances = "bucket_balances", SavingsBuckets = "savings_buckets",
        TransactionHistory = "transaction_history", TransactionSummary = "transaction_summary",
        PaymentImpact = "payment_impact", InsufficientFunds = "insufficient_funds",
        RecipientSelection = "recipient_selection", SourceBucketSelection = "source_bucket_selection",
        DestinationBucketSelection = "destination_bucket_selection",
        RecipientBucketSelection = "recipient_bucket_selection", FundingBucketSelection = "funding_bucket_selection",
        BillerSelection = "biller_selection", BucketCategorySelection = "bucket_category_selection",
        SimilarBuckets = "similar_buckets", TransferDraft = "transfer_draft", BillPaymentDraft = "bill_payment_draft",
        BucketTransferDraft = "bucket_transfer_draft", ConsolidatedPaymentDraft = "consolidated_payment_draft",
        BucketCreationDraft = "bucket_creation_draft", BudgetAllocationDraft = "budget_allocation_draft",
        BudgetPlan = "budget_plan", SupportAnswer = "support_answer", SupportEscalation = "support_escalation",
        Navigation = "navigation", Error = "error";
}
