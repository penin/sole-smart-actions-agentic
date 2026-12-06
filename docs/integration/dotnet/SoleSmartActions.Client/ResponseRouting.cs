namespace Sole.SmartActions.Client;

/// <summary>Example: map a response to a Sole UI component. Rendering uses ResponseType and Data only, never the text
/// of Message (which is shown as the assistant's sentence).</summary>
public static class ResponseRouting
{
    public static string ComponentFor(ChatResponse r) => r.ResponseType switch
    {
        ResponseTypes.RecipientSelection => "ContactPicker",
        ResponseTypes.SourceBucketSelection or ResponseTypes.FundingBucketSelection
            or ResponseTypes.DestinationBucketSelection or ResponseTypes.RecipientBucketSelection => "BucketPicker",
        ResponseTypes.BillerSelection or ResponseTypes.BucketCategorySelection or ResponseTypes.SimilarBuckets
            => "OptionChips",
        ResponseTypes.AvailableBalance => "BalanceCard",
        ResponseTypes.BucketBalances => "BucketList",
        ResponseTypes.SavingsBuckets => "SavingsProgress",
        ResponseTypes.TransactionHistory => "TransactionList",
        ResponseTypes.TransactionSummary or ResponseTypes.PaymentImpact => "FactsCard",
        ResponseTypes.InsufficientFunds => "InsufficientFundsCard",
        ResponseTypes.BudgetPlan => "BudgetPlanCard",
        // Drafts open SOLE'S OWN confirmation screen; Sole confirms, asks for the PIN and executes.
        ResponseTypes.TransferDraft or ResponseTypes.BillPaymentDraft or ResponseTypes.BucketTransferDraft
            or ResponseTypes.ConsolidatedPaymentDraft or ResponseTypes.BucketCreationDraft
            or ResponseTypes.BudgetAllocationDraft => "NativeConfirmation",
        ResponseTypes.SupportAnswer => "SupportAnswer",
        ResponseTypes.SupportEscalation => "SupportHandover",
        _ => "AssistantMessage",
    };

    /// <summary>The interaction to send when the customer taps an option (null if the action was not offered).</summary>
    public static InteractionRequest? Choose(ChatResponse r, string action, string optionId, string requestId)
    {
        var a = r.Actions.FirstOrDefault(x => x.Type == action && (x.OptionIds?.Contains(optionId) ?? false));
        return a is null ? null : new InteractionRequest(r.SessionId, requestId, a.InteractionId, action,
            new Dictionary<string, string> { ["option_id"] = optionId });
    }
}
