# Security

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (Security tab) rather than a public
issue. Expect an answer within a week.

This is a research repository: it holds code, small result files and a static page, and it never stores credentials.
Secrets scanning and dependency auditing run on every pull request (`guards.yml`). If you find a leaked token, report
it the same way and rotate it.
