# Security policy

AlgoTrade is competition research code. The simulator imports and runs the
strategy `.py` file you pass it, and the research scripts load pickles and
model checkpoints they produced themselves: only run strategies and data files
you trust. Nothing here listens on the network or handles credentials.

## Reporting a vulnerability

Please report privately through this repository's **Security → Report a
vulnerability** tab (GitHub private vulnerability reporting), not a public issue.
I aim to acknowledge within a few days and to fix or explain within 90 days.
