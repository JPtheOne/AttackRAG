SYNTHETIC EXAMPLE for tests. Not real threat intelligence.

# Incident report: ExampleCorp

## Initial access

Users received emails with a link to a fake login page (T1566).
The attacker also exploited CVE-2026-0001 on the VPN appliance.

## Execution

The attacker ran an encoded PowerShell command:

```powershell
# This comment is not a heading
powershell.exe -enc SQBFAFgA
```

### Persistence

A scheduled task was created to keep access (T1053.005).
