// PII and CPNI guardrails with no models. Run: dotnet run --project examples/QuickStart
using Openlayer.Guardrails;
using Openlayer.Guardrails.Pii;

var pii = new PiiGuardrail();

Show(pii, "My card is 4111 1111 1111 1111");
Show(pii, "Email john@example.com or call (212) 555-0198 tomorrow at 3pm");
Show(pii, "Nothing sensitive here");

var cpni = new CpniGuardrail(new PresidioGuardrailOptions { PseudonymKey = "example-key-rotate-me" });
Show(cpni, "handset IMEI 352099001761481 is blacklisted; SIM ICCID 8944501012345678901 swapped");

static void Show(Guardrail guard, string text)
{
    var result = guard.CheckInput(new Dictionary<string, object?> { ["text"] = text });
    Console.WriteLine($"{guard.Name}: {text}");
    switch (result.Action)
    {
        case GuardrailAction.Block:
            Console.WriteLine($"  -> BLOCK ({result.Reason})");
            break;
        case GuardrailAction.Modify:
            var data = (IDictionary<object, object?>)result.ModifiedData!;
            Console.WriteLine($"  -> MODIFY: {data["text"]}");
            break;
        default:
            Console.WriteLine("  -> ALLOW");
            break;
    }
}
